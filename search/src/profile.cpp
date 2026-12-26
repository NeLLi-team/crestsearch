// Position-specific profile construction from confident alignments, and symmetric
// profile-profile rescoring of ranked hits.
#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace crestsearch {

namespace {

constexpr double LN2 = std::numbers::ln2;
constexpr double kLambda = B62_LAMBDA_UNGAPPED / PSSM_SCALE;  // nats per PSSM unit

// Alignment selection.
constexpr double kMaxEvalue = 1e-3;
constexpr double kStrictEvalue = 1e-4;   // used once more than kManyHits alignments exist
constexpr size_t kManyHits = 200;
constexpr double kMaxBiasFraction = 0.35;
constexpr double kMaxPairIdentity = 0.90;
constexpr double kMaxQueryIdentity = 0.98;
constexpr double kMinShared = 0.80;      // overlap needed before two rows count as redundant
constexpr size_t kMaxRows = 400;

// Profile estimation.
constexpr int kWeightWindow = 40;        // half-width of the window for sequence weights
constexpr int kNeffWindow = 10;
constexpr double kMaxNeff = 20.0;
constexpr double kPseudoWeight = 10.0;
constexpr int kMaxScore = 40;

using Column = std::array<double, AA_ALPHA>;

// BLOSUM62 conditional residue distributions, normalized per row.
const std::array<Column, AA_ALPHA>& blosum_conditional() {
    static const auto table = [] {
        std::array<Column, AA_ALPHA> t{};
        for (size_t a = 0; a < AA_ALPHA; ++a) {
            double total = 0.0;
            for (size_t b = 0; b < AA_ALPHA; ++b) {
                t[a][b] = BG_FREQ[b] * std::exp(B62_LAMBDA_UNGAPPED * BLOSUM62[a][b]);
                total += t[a][b];
            }
            for (double& v : t[a]) v /= total;
        }
        return t;
    }();
    return table;
}

// True when `row` repeats `ref`: they share most of row's residues at `max_identity` or more.
bool redundant(const std::vector<uint8_t>& row, const std::vector<uint8_t>& ref, double max_identity) {
    int own = 0, shared = 0, same = 0;
    for (size_t p = 0; p < row.size(); ++p) {
        const bool a = row[p] < AA_ALPHA, b = ref[p] < AA_ALPHA;
        own += a;
        shared += a & b;
        same += a & (row[p] == ref[p]);
    }
    return shared >= kMinShared * own && same >= max_identity * shared;
}

// Confident, unbiased, mutually diverse alignments in deterministic best-first order.
std::vector<const ProfileAlign*> select_alignments(const std::vector<uint8_t>& query,
                                                   const std::vector<ProfileAlign>& aligns) {
    std::vector<const ProfileAlign*> pool;
    for (const ProfileAlign& a : aligns) {
        if (a.evalue <= kMaxEvalue && a.cbs_adj <= kMaxBiasFraction * a.bitscore) pool.push_back(&a);
    }
    std::sort(pool.begin(), pool.end(), [](const ProfileAlign* a, const ProfileAlign* b) {
        if (a->evalue != b->evalue) return a->evalue < b->evalue;
        if (a->bitscore != b->bitscore) return a->bitscore > b->bitscore;
        return a->t_global_id < b->t_global_id;
    });
    if (pool.size() > kManyHits) {
        std::erase_if(pool, [](const ProfileAlign* a) { return a->evalue > kStrictEvalue; });
    }
    std::vector<const ProfileAlign*> kept;
    for (const ProfileAlign* a : pool) {
        if (kept.size() == kMaxRows) break;
        if (redundant(a->aligned_t, query, kMaxQueryIdentity)) continue;
        const bool repeat = std::any_of(kept.begin(), kept.end(), [&](const ProfileAlign* k) {
            return redundant(a->aligned_t, k->aligned_t, kMaxPairIdentity);
        });
        if (!repeat) kept.push_back(a);
    }
    return kept;
}

}  // namespace

QueryProfile build_next_profile(const QuerySeq& qseq,
                                const QueryProfile& prev_prof,
                                const std::vector<ProfileAlign>& aligns) {
    const size_t len = static_cast<size_t>(prev_prof.len);
    std::vector<uint8_t> query(len);
    for (size_t p = 0; p < len; ++p) {
        const uint8_t aa = qseq.seq[p] & AA_CODE_MASK;
        query[p] = aa < AA_ALPHA ? aa : AA_X;
    }
    const auto selected = select_alignments(query, aligns);
    if (selected.empty()) return prev_prof;

    const size_t n_rows = selected.size() + 1;
    const auto row_of = [&](size_t n) -> const std::vector<uint8_t>& {
        return n == 0 ? query : selected[n - 1]->aligned_t;
    };

    // Henikoff position-based weights, averaged over the columns each row covers in a window
    // around the query column. Rows compete only with rows covering the same region, so a
    // crowded domain cannot dilute a sparse one.
    std::vector<std::array<int, AA_ALPHA>> counts(len);
    std::vector<int> distinct(len, 0);
    for (size_t n = 0; n < n_rows; ++n) {
        const auto& row = row_of(n);
        for (size_t p = 0; p < len; ++p) {
            if (row[p] < AA_ALPHA && counts[p][row[p]]++ == 0) ++distinct[p];
        }
    }
    std::vector<Column> observed(len);           // weighted residue frequencies
    std::vector<double> w_total(len, 0.0), w_residue(len, 0.0), w_gap(len, 0.0), w_insert(len, 0.0);
    std::vector<int> depth(len, 0);
    std::vector<double> pre_w(len + 1, 0.0);
    std::vector<int> pre_n(len + 1, 0);
    for (size_t n = 0; n < n_rows; ++n) {
        const auto& row = row_of(n);
        for (size_t p = 0; p < len; ++p) {
            const bool residue = row[p] < AA_ALPHA;
            pre_n[p + 1] = pre_n[p] + residue;
            pre_w[p + 1] = pre_w[p] + (residue ? 1.0 / (distinct[p] * counts[p][row[p]]) : 0.0);
        }
        for (size_t p = 0; p < len; ++p) {
            if (row[p] == AA_OUTSIDE) continue;
            const size_t lo = p > static_cast<size_t>(kWeightWindow) ? p - kWeightWindow : 0;
            const size_t hi = std::min(len, p + kWeightWindow + 1);
            const int covered = pre_n[hi] - pre_n[lo];
            if (covered == 0) continue;
            const double w = (pre_w[hi] - pre_w[lo]) / covered;
            ++depth[p];
            w_total[p] += w;
            if (row[p] < AA_ALPHA) {
                observed[p][row[p]] += w;
                w_residue[p] += w;
            } else if (row[p] == AA_GAP) {
                w_gap[p] += w;
            }
            if (n > 0 && selected[n - 1]->ins_after[p] > 0) w_insert[p] += w;
        }
    }

    // Effective sequence number: exponential of the mean column entropy in a local window,
    // never above the number of rows that cover the column.
    std::vector<double> pre_entropy(len + 1, 0.0);
    for (size_t p = 0; p < len; ++p) {
        double h = 0.0;
        if (w_residue[p] > 0.0) {
            for (double& f : observed[p]) {
                f /= w_residue[p];
                if (f > 0.0) h -= f * std::log(f);
            }
        }
        pre_entropy[p + 1] = pre_entropy[p] + h;
    }

    QueryProfile prof = prev_prof;
    const auto& conditional = blosum_conditional();
    for (size_t p = 0; p < len; ++p) {
        const size_t lo = p > static_cast<size_t>(kNeffWindow) ? p - kNeffWindow : 0;
        const size_t hi = std::min(len, p + kNeffWindow + 1);
        const double diversity = std::exp((pre_entropy[hi] - pre_entropy[lo]) / static_cast<double>(hi - lo));
        const double neff = std::clamp(diversity, 1.0, std::min(kMaxNeff, std::max(1.0, static_cast<double>(depth[p]))));
        prof.neff[p] = static_cast<float>(neff);

        Column post = BG_FREQ;
        if (w_residue[p] > 0.0) {
            const double alpha = neff - 1.0;
            for (size_t b = 0; b < AA_ALPHA; ++b) {
                double pseudo = 0.0;
                for (size_t a = 0; a < AA_ALPHA; ++a) pseudo += observed[p][a] * conditional[a][b];
                post[b] = (alpha * observed[p][b] + kPseudoWeight * pseudo) / (alpha + kPseudoWeight);
            }
        }

        const bool masked = (qseq.seq[p] & MASK_BIT) != 0;
        double expected = 0.0;
        for (size_t b = 0; b < AA_ALPHA; ++b) {
            double s = std::log(post[b] / BG_FREQ[b]) / kLambda;
            if (masked && s > 0.0) s *= 0.5;
            const long q = std::clamp(std::lround(s), -static_cast<long>(kMaxScore), static_cast<long>(kMaxScore));
            prof.pssm[p * 21 + b] = static_cast<int8_t>(q);
            prof.freq[p * AA_ALPHA + b] = static_cast<float>(post[b]);
            expected += BG_FREQ[b] * static_cast<double>(q);
        }
        prof.pssm[p * 21 + AA_X] = static_cast<int8_t>(std::clamp(std::lround(expected), -4L, 0L));

        // Gap opening follows the observed gap use of the column.
        const double gap_use = w_total[p] > 0.0 ? std::max(w_gap[p], w_insert[p]) / w_total[p] : 0.0;
        double open = DEFAULT_GAP_OPEN;
        if (gap_use < 0.02 && neff > 3.0) {
            open += 2.0 * PSSM_SCALE * std::min(1.0, (neff - 3.0) / 3.0);
        } else if (gap_use > 0.15) {
            open -= 3.0 * PSSM_SCALE * std::min(1.0, (gap_use - 0.15) / 0.35);
        }
        prof.gap_open[p] = static_cast<int8_t>(std::lround(open));
        prof.gap_ext[p] = static_cast<int8_t>(DEFAULT_GAP_EXT);
    }
    prof.has_profile = true;
    calibrate_profile_stats(prof);
    return prof;
}

namespace {
constexpr double kPpGapped = B62_LAMBDA_GAPPED / B62_LAMBDA_UNGAPPED;
constexpr double kPpK = 0.041;
constexpr double kPpLocal = 1.0;
constexpr double kPpMode = 0.0;
constexpr double kPpWeight = 0.5;
constexpr double kPpShift = 0.0;
constexpr int kPpTop = 400;

double lambda_cells(const std::vector<float>& m, int nt, int qb, int qe, int tb, int te) {
    double lam = kLambda;
    double mean = 0; for (int i = qb; i <= qe; ++i) for (int j = tb; j <= te; ++j) mean += m[i * nt + j];
    if (mean >= 0) return 0.0;
    double n = double(qe - qb + 1) * (te - tb + 1);
    for (int it = 0; it < 12; ++it) {
        double f = -n, d = 0;
        for (int i = qb; i <= qe; ++i) for (int j = tb; j <= te; ++j) { float s = m[i * nt + j]; float e = std::exp(float(lam) * s); f += e; d += e * s; }
        if (it == 0 && f < 0) { lam *= 1.3; it = -1; if (lam > 3) return lam; continue; }
        double nx = lam - f / d; if (!(nx > 0)) return 0.0; if (std::abs(nx - lam) < 1e-4 * lam) return nx; lam = nx;
    }
    return lam;
}
}  // namespace

void rescore_profile_profile(const std::vector<QueryProfile>& q_profiles,
                             const std::vector<QueryProfile>& t_profiles,
                             const std::vector<int>& global_to_tprof,
                             const DbStats& db_stats,
                             int threads,
                             std::vector<std::vector<Hit>>& all_hits) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t q = 0; q < all_hits.size(); ++q) {
        const QueryProfile& P = q_profiles[q];
        if (!P.has_profile) continue;
        const double space = std::max(1.0, double(P.eff_len)) * std::max(1.0, double(db_stats.total_res));
        const int nq = P.len;
        for (size_t k = 0; k < std::min<size_t>(all_hits[q].size(), kPpTop); ++k) {
            Hit& h = all_hits[q][k];
            const int ti = global_to_tprof[h.t_global_id];
            if (ti < 0 || !t_profiles[ti].has_profile) continue;
            const QueryProfile& T = t_profiles[ti];
            const int nt = T.len;
            std::vector<float> m(size_t(nq) * nt);
            for (int i = 0; i < nq; ++i) for (int j = 0; j < nt; ++j) {
                float s = 0; const float* fq = P.freq_row(i); const float* ft = T.freq_row(j); const int8_t* pq = P.pssm_row(i); const int8_t* pt = T.pssm_row(j);
                for (int a = 0; a < 20; ++a) s += fq[a] * pt[a] + ft[a] * pq[a];
                s = 0.5f * s - float(kPpShift);
                if (((P.seq[i] | T.seq[j]) & MASK_BIT) && s > 0) s = 0;
                m[size_t(i) * nt + j] = s;
            }
            const double lam = lambda_cells(m, nt, 0, nq - 1, 0, nt - 1);
            if (lam <= 0) continue;
            struct C { float s = 0; int q = 0, t = 0; };
            std::vector<C> H(nt), E(nt); C best; int bq = 0, bt = 0;
            for (int i = 0; i < nq; ++i) { C diag, F, prev;
                for (int j = 0; j < nt; ++j) {
                    float go = 0.5f * (P.gap_open[i] + T.gap_open[j]), ge = 0.5f * (P.gap_ext[i] + T.gap_ext[j]);
                    if (prev.s - go > F.s) F = {prev.s - go, prev.q, prev.t};
                    F.s = std::max(0.f, F.s - ge);
                    C c = diag.s > 0 ? diag : C{0, i, j}; c.s = std::max(0.f, c.s + m[size_t(i) * nt + j]);
                    if (E[j].s > c.s) c = E[j];
                    if (F.s > c.s) c = F;
                    if (c.s - go > E[j].s) E[j] = {c.s - go, c.q, c.t};
                    E[j].s = std::max(0.f, E[j].s - ge);
                    diag = H[j]; H[j] = c; prev = c;
                    if (c.s > best.s) { best = c; bq = i; bt = j; }
                } }
            if (best.s <= 0) continue;
            double ratio = 1;
            if (kPpLocal > 0) ratio = std::min(1.0, lambda_cells(m, nt, best.q, bq, best.t, bt) / lam);
            const double bits = std::max(0.0, (kPpGapped * lam * ratio * best.s - std::log(kPpK)) / LN2);
            if (kPpMode == 0) h.bitscore = bits;
            else if (kPpMode == 1) h.bitscore = std::max(h.bitscore, bits);
            else h.bitscore = kPpWeight * bits + (1 - kPpWeight) * h.bitscore;
            h.evalue = std::clamp(space * std::exp(-LN2 * h.bitscore), 1e-300, 1e30);
        }
        std::sort(all_hits[q].begin(), all_hits[q].end(), [](const Hit& a, const Hit& b) {
            if (a.evalue != b.evalue) return a.evalue < b.evalue;
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return a.t_global_id < b.t_global_id;
        });
    }
}

}  // namespace crestsearch
