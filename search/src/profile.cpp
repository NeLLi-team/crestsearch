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
#include <utility>
#include <vector>

namespace crestsearch {

namespace {

constexpr double LN2 = std::numbers::ln2;
constexpr double kLambda = B62_LAMBDA_UNGAPPED / PSSM_SCALE;  // nats per PSSM unit

// Alignment selection.
constexpr double kMaxEvalue = 1e-2;
constexpr double kMaxBiasFraction = 0.25;
constexpr double kMaxPairIdentity = 0.90;
constexpr double kMaxQueryIdentity = 0.98;
constexpr double kMinShared = 0.80;      // overlap needed before two rows count as redundant
constexpr size_t kMaxRows = 600;

// Profile estimation.
constexpr int kWeightWindow = 40;        // half-width of the window for sequence weights
constexpr int kNeffWindow = 10;
constexpr double kClusterIdentity = 0.62;
constexpr int kClusterMinShared = 15;    // shared residues needed before two rows can cluster
constexpr double kMaxNeff = 200.0;
constexpr double kPseudoWeight = 6.0;
constexpr double kHalfConfidence = 5e-4; // E-value at which a row counts half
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


struct Overlap {
    int own = 0;     // residues in the row
    int shared = 0;  // columns where both rows have a residue
    int same = 0;    // shared columns with the same residue
};

Overlap compare_rows(const std::vector<uint8_t>& row, const std::vector<uint8_t>& ref) {
    int own = 0, shared = 0, same = 0;
    for (size_t p = 0; p < row.size(); ++p) {
        const bool a = row[p] < AA_ALPHA, b = ref[p] < AA_ALPHA;
        own += a;
        shared += a & b;
        same += a & (row[p] == ref[p]);
    }
    return {own, shared, same};
}

// True when `row` repeats `ref`: they share most of row's residues at `max_identity` or more.
bool redundant(const std::vector<uint8_t>& row, const std::vector<uint8_t>& ref, double max_identity) {
    const Overlap o = compare_rows(row, ref);
    return o.shared >= kMinShared * o.own && o.same >= max_identity * o.shared;
}

// Accepted rows per column beyond which a hit of this E-value adds nothing.
int coverage_limit(double evalue) {
    if (evalue > 2e-3) return 25;
    if (evalue > 1e-4) return 120;
    return 250;
}

// Confident, unbiased, mutually diverse alignments in deterministic best-first order. A hit is
// skipped when all of its columns are already well covered, so a crowded domain cannot use up
// the row budget of a sparse one.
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
    std::vector<int> col_cov(query.size(), 0);
    std::vector<const ProfileAlign*> kept;
    for (const ProfileAlign* a : pool) {
        if (kept.size() == kMaxRows) break;
        const auto& row = a->aligned_t;
        const int limit = coverage_limit(a->evalue);
        bool needed = false;
        for (size_t p = 0; p < row.size() && !needed; ++p) needed = row[p] < AA_ALPHA && col_cov[p] < limit;
        if (!needed || redundant(row, query, kMaxQueryIdentity)) continue;
        const bool repeat = std::any_of(kept.begin(), kept.end(), [&](const ProfileAlign* k) {
            return redundant(row, k->aligned_t, kMaxPairIdentity);
        });
        if (repeat) continue;
        kept.push_back(a);
        for (size_t p = 0; p < row.size(); ++p) col_cov[p] += row[p] < AA_ALPHA;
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

    // Independent sequences: each row counts 1 / (rows within 62% identity, itself included).
    std::vector<int> neighbors(n_rows, 1);
    for (size_t a = 1; a < n_rows; ++a) {
        for (size_t b = 0; b < a; ++b) {
            const Overlap o = compare_rows(row_of(a), row_of(b));
            if (o.shared < kClusterMinShared || o.same < kClusterIdentity * o.shared) continue;
            ++neighbors[a];
            ++neighbors[b];
        }
    }

    // Henikoff position-based weights, averaged over the columns each row covers in a window
    // around the query column, times the confidence in the row. Rows compete only with rows
    // covering the same region, so a crowded domain cannot dilute a sparse one.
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
    std::vector<double> independent(len, 0.0);   // cluster-weighted residues per column
    std::vector<double> pre_w(len + 1, 0.0);
    std::vector<int> pre_n(len + 1, 0);
    for (size_t n = 0; n < n_rows; ++n) {
        const auto& row = row_of(n);
        const double confidence = n == 0 ? 1.0 : 1.0 / (1.0 + selected[n - 1]->evalue / kHalfConfidence);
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
            const double w = confidence * (pre_w[hi] - pre_w[lo]) / covered;
            ++depth[p];
            w_total[p] += w;
            if (row[p] < AA_ALPHA) {
                observed[p][row[p]] += w;
                w_residue[p] += w;
                independent[p] += 1.0 / neighbors[n];
            } else if (row[p] == AA_GAP) {
                w_gap[p] += w;
            }
            if (n > 0 && selected[n - 1]->ins_after[p] > 0) w_insert[p] += w;
        }
    }

    // Effective sequence number M_eff: independent sequences averaged over a local window,
    // never above the number of rows that cover the column.
    std::vector<double> pre_independent(len + 1, 0.0);
    for (size_t p = 0; p < len; ++p) {
        if (w_residue[p] > 0.0) {
            for (double& f : observed[p]) f /= w_residue[p];
        }
        pre_independent[p + 1] = pre_independent[p] + independent[p];
    }

    QueryProfile prof = prev_prof;
    const auto& conditional = blosum_conditional();
    for (size_t p = 0; p < len; ++p) {
        const size_t lo = p > static_cast<size_t>(kNeffWindow) ? p - kNeffWindow : 0;
        const size_t hi = std::min(len, p + kNeffWindow + 1);
        const double smoothed = (pre_independent[hi] - pre_independent[lo]) / static_cast<double>(hi - lo);
        const double neff = std::clamp(smoothed, 1.0, std::clamp(static_cast<double>(depth[p]), 1.0, kMaxNeff));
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
constexpr size_t kPpTop = 250;           // rescored hits per query
constexpr double kPpMinNeff = 1.05;      // below this on both sides a profile adds nothing
constexpr double kPpBaseWeight = 0.25;   // weight of the profile-profile score at low richness
constexpr double kPpRichWeight = 0.50;   // additional weight when both profiles are rich
constexpr double kPpRichNeff = 3.0;      // effective sequences beyond the query for full weight

// GCC/Clang vector extension: compiles to AVX2/FMA when available.
constexpr int kPackLanes = 8;
constexpr int kPackVecs = 3;
typedef float FloatVec __attribute__((vector_size(32)));
typedef int32_t IntVec __attribute__((vector_size(32)));

// Frequencies and scores of one profile column, zero-padded from 20 to 24 floats.
struct PackedColumn {
    std::array<FloatVec, kPackVecs> freq{};
    std::array<FloatVec, kPackVecs> score{};
};
using PackedProfile = std::vector<PackedColumn>;

std::vector<PackedProfile> pack_profiles(const std::vector<QueryProfile>& profiles, int threads) {
    std::vector<PackedProfile> packed(profiles.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (size_t n = 0; n < profiles.size(); ++n) {
        const QueryProfile& prof = profiles[n];
        if (!prof.has_profile) continue;
        packed[n].resize(static_cast<size_t>(prof.len));
        for (int p = 0; p < prof.len; ++p) {
            PackedColumn& col = packed[n][static_cast<size_t>(p)];
            for (int a = 0; a < AA_ALPHA; ++a) {
                const size_t v = static_cast<size_t>(a / kPackLanes);
                col.freq[v][a % kPackLanes] = prof.freq_row(p)[a];
                col.score[v][a % kPackLanes] = prof.pssm_row(p)[a];
            }
        }
    }
    return packed;
}

// Mean of the two expected scores of one column under the other column's frequencies.
inline float column_score(const PackedColumn& a, const PackedColumn& b) {
    FloatVec sum = a.freq[0] * b.score[0];
    sum += b.freq[0] * a.score[0];
    for (size_t v = 1; v < kPackVecs; ++v) {
        sum += a.freq[v] * b.score[v];
        sum += b.freq[v] * a.score[v];
    }
    sum += __builtin_shuffle(sum, IntVec{4, 5, 6, 7, 0, 1, 2, 3});
    sum += __builtin_shuffle(sum, IntVec{2, 3, 0, 1, 6, 7, 4, 5});
    return 0.5f * (sum[0] + sum[1]);
}

struct ScoreStats {
    double lambda = 0.0;  // 0 when the mean is not negative or no positive score exists
    double mean = 0.0;
};

// Lambda and mean of the scores m[qb..qe][tb..te], from a histogram with 0.25-unit bins.
ScoreStats solve_lambda_hist(const std::vector<float>& m, int nt, int qb, int qe, int tb, int te) {
    constexpr int kBins = 512, kZero = kBins / 2;
    constexpr float kBinWidth = 0.25f;
    std::array<uint32_t, kBins> hist{};
    for (int i = qb; i <= qe; ++i) {
        const float* row = m.data() + static_cast<size_t>(i) * static_cast<size_t>(nt);
        for (int j = tb; j <= te; ++j) {
            const int bin = static_cast<int>(row[j] / kBinWidth + (kZero + 0.5f));
            ++hist[static_cast<size_t>(std::clamp(bin, 0, kBins - 1))];
        }
    }
    const auto value = [](int bin) { return static_cast<double>(kBinWidth) * (bin - kZero); };
    int lo = 0, hi = kBins - 1;
    while (lo < hi && hist[static_cast<size_t>(lo)] == 0) ++lo;
    while (hi > lo && hist[static_cast<size_t>(hi)] == 0) --hi;
    double total = 0.0;
    ScoreStats stats;
    for (int b = lo; b <= hi; ++b) {
        total += hist[static_cast<size_t>(b)];
        stats.mean += hist[static_cast<size_t>(b)] * value(b);
    }
    stats.mean /= total;
    if (stats.mean >= 0.0 || hi <= kZero) return stats;

    const auto eval = [&](double lambda) {
        const double step = std::exp(lambda * static_cast<double>(kBinWidth));
        double term = std::exp(lambda * value(lo));
        double f = -total, df = 0.0;
        for (int b = lo; b <= hi; ++b, term *= step) {
            const double v = hist[static_cast<size_t>(b)] * term;
            f += v;
            df += v * value(b);
        }
        return std::pair{f, df};
    };
    // The function is convex, so Newton descends monotonically from right of the root.
    double lambda = kLambda;
    while (eval(lambda).first < 0.0 && lambda < 8.0) lambda *= 1.5;
    for (int it = 0; it < 30; ++it) {
        const auto [f, df] = eval(lambda);
        const double next = lambda - f / df;
        if (!(next > 0.0)) return stats;
        const bool done = std::abs(next - lambda) < 1e-6 * lambda;
        lambda = next;
        if (done) break;
    }
    stats.lambda = lambda;
    return stats;
}

double mean_neff(const QueryProfile& prof, int beg, int end) {
    double sum = 0.0;
    for (int p = beg; p <= end; ++p) sum += prof.neff[static_cast<size_t>(p)];
    return sum / (end - beg + 1);
}
}  // namespace

void rescore_profile_profile(const std::vector<QueryProfile>& q_profiles,
                             const std::vector<QueryProfile>& t_profiles,
                             const std::vector<int>& global_to_tprof,
                             const DbStats& db_stats,
                             int threads,
                             std::vector<std::vector<Hit>>& all_hits) {
    const std::vector<PackedProfile> q_packed = pack_profiles(q_profiles, threads);
    const bool same_set = &q_profiles == &t_profiles;
    const std::vector<PackedProfile> t_own =
        same_set ? std::vector<PackedProfile>{} : pack_profiles(t_profiles, threads);
    const std::vector<PackedProfile>& t_packed = same_set ? q_packed : t_own;

    // Path score with the cell where the path starts.
    struct Cell { float s = 0; int q = 0, t = 0; };
#pragma omp parallel num_threads(threads)
    {
    std::vector<float> m;
    std::vector<Cell> H, E;
#pragma omp for schedule(dynamic, 1)
    for (size_t q = 0; q < all_hits.size(); ++q) {
        const QueryProfile& P = q_profiles[q];
        if (!P.has_profile) continue;
        const double space = std::max(1.0, double(P.eff_len)) * std::max(1.0, double(db_stats.total_res));
        const int nq = P.len;
        for (size_t k = 0; k < std::min(all_hits[q].size(), kPpTop); ++k) {
            Hit& h = all_hits[q][k];
            const int ti = global_to_tprof[h.t_global_id];
            if (ti < 0 || !t_profiles[ti].has_profile) continue;
            const QueryProfile& T = t_profiles[ti];
            const int nt = T.len;
            m.resize(size_t(nq) * nt);
            for (int i = 0; i < nq; ++i) {
                float* row = m.data() + size_t(i) * nt;
                const PackedColumn& col = q_packed[q][i];
                for (int j = 0; j < nt; ++j) {
                    const float s = column_score(col, t_packed[ti][j]);
                    row[j] = ((P.seq[i] | T.seq[j]) & MASK_BIT) ? std::min(s, 0.0f) : s;
                }
            }
            const ScoreStats global = solve_lambda_hist(m, nt, 0, nq - 1, 0, nt - 1);
            if (global.lambda <= 0.0) continue;

            // Averaged columns score on a narrower scale than PSSM units. Rescaling the gap
            // costs keeps them constant in nats.
            const float gscale = static_cast<float>(kLambda / global.lambda);
            H.assign(nt, Cell{});
            E.assign(nt, Cell{});
            Cell best;
            int bq = 0, bt = 0;
            for (int i = 0; i < nq; ++i) {
                const float* row = m.data() + size_t(i) * nt;
                Cell diag, F, prev;
                for (int j = 0; j < nt; ++j) {
                    const float go = 0.5f * (P.gap_open[i] + T.gap_open[j]) * gscale;
                    const float ge = 0.5f * (P.gap_ext[i] + T.gap_ext[j]) * gscale;
                    if (prev.s - go > F.s) F = {prev.s - go, prev.q, prev.t};
                    F.s = std::max(0.f, F.s - ge);
                    Cell c = diag.s > 0 ? diag : Cell{0, i, j};
                    c.s = std::max(0.f, c.s + row[j]);
                    if (E[j].s > c.s) c = E[j];
                    if (F.s > c.s) c = F;
                    if (c.s - go > E[j].s) E[j] = {c.s - go, c.q, c.t};
                    E[j].s = std::max(0.f, E[j].s - ge);
                    diag = H[j];
                    H[j] = prev = c;
                    if (c.s > best.s) { best = c; bq = i; bt = j; }
                }
            }
            if (best.s <= 0) continue;

            const double q_neff = mean_neff(P, best.q, bq), t_neff = mean_neff(T, best.t, bt);
            if (q_neff <= kPpMinNeff && t_neff <= kPpMinNeff) continue;

            // Composition correction inside the aligned box: lambda ratio, or removal of the
            // excess mean score when the box has no lambda.
            const ScoreStats local = solve_lambda_hist(m, nt, best.q, bq, best.t, bt);
            double adjusted = best.s;
            if (local.lambda > 0.0) {
                adjusted *= std::min(1.0, local.lambda / global.lambda);
            } else {
                const int box_len = std::min(bq - best.q, bt - best.t) + 1;
                adjusted = std::max(0.0, adjusted - std::max(0.0, local.mean - global.mean) * box_len);
            }
            const double pp_bits = std::max(0.0, (kPpGapped * global.lambda * adjusted - std::log(kPpK)) / LN2);

            const double w_q = std::min(1.0, (q_neff - 1.0) / kPpRichNeff);
            const double w_t = std::min(1.0, (t_neff - 1.0) / kPpRichNeff);
            const double w_pp = kPpBaseWeight + kPpRichWeight * std::sqrt(w_q * w_t);
            h.bitscore = w_pp * pp_bits + (1.0 - w_pp) * h.bitscore;
            h.evalue = std::clamp(space * std::exp(-LN2 * h.bitscore), 1e-300, 1e6);
        }
        std::sort(all_hits[q].begin(), all_hits[q].end(), [](const Hit& a, const Hit& b) {
            if (a.evalue != b.evalue) return a.evalue < b.evalue;
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return a.t_global_id < b.t_global_id;
        });
    }
    }
}

}  // namespace crestsearch
