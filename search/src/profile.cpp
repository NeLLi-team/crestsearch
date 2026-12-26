// Position-specific profile construction from confident alignments, symmetric profile-profile
// rescoring of ranked hits, and score propagation over an all-vs-all hit graph.
#include "common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <string>
#include <vector>

namespace crestsearch {

namespace {

constexpr double LN2 = std::numbers::ln2;
constexpr double kLambda = B62_LAMBDA_UNGAPPED / PSSM_SCALE;  // nats per PSSM unit

// Alignment selection.
constexpr double kMaxEvalue = 0.05;     // outer bound; the caller sets the inclusion threshold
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
constexpr double kPseudoWeight = 12.0;
constexpr double kLinearAlpha = 8.0;     // data weight grows linearly up to here, then as a log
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
    if (evalue > 5e-3) return 15;
    if (evalue > 1e-3) return 40;
    if (evalue > 1e-4) return 120;
    return 250;
}

// Weight of the observed frequencies. Small families get the full M_eff - 1; large ones saturate,
// so the profile keeps its pseudocounts and does not drift towards the family it recruited.
double data_weight(double neff) {
    const double raw = std::max(0.0, neff - 1.0);
    return raw <= kLinearAlpha ? raw : kLinearAlpha + 3.0 * std::log1p(raw - kLinearAlpha);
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
            const double alpha = data_weight(neff);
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

namespace detail {

// Natural logarithm of a positive normal float, absolute error below 1e-4: exponent plus a
// degree-4 minimax polynomial on the mantissa. A lower degree misses that error.
inline float fast_logf_impl(float x) {
    const int32_t bits = std::bit_cast<int32_t>(x);
    const float e = static_cast<float>((bits >> 23) - 127);
    const float m = std::bit_cast<float>((bits & 0x007FFFFF) | 0x3F800000);
    const float p = -1.74177804f + m * (2.82117178f + m * (-1.4699398f + m * (0.447178527f - 0.0565717535f * m)));
    return p + e * std::numbers::ln2_v<float>;
}

float fast_logf(float x) { return fast_logf_impl(x); }

}  // namespace detail

namespace {

using detail::fast_logf_impl;

// Profile-profile score.
constexpr double kPpGapped = B62_LAMBDA_GAPPED / B62_LAMBDA_UNGAPPED;
constexpr double kPpK = 0.041;
constexpr size_t kPpTopSame = 250;       // rescored hits per query, all-vs-all
constexpr size_t kPpTopOther = 300;      // rescored hits per query against a separate database
constexpr float kPpMinNeff = 1.05f;      // a profile with a column above this is enriched
constexpr double kPpBaseWeight = 0.35;   // weight of the profile-profile score at low richness
constexpr double kPpRichWeight = 0.55;   // additional weight when both profiles are rich
constexpr double kPpRichNeff = 3.0;      // effective sequences beyond the query for full weight
constexpr float kPpGapOpen = 3.5f;       // nats at the default gap costs
constexpr float kPpGapExt = 0.32f;
constexpr float kMinOdds = 1e-4f;
constexpr double kBoxBiasFree = 0.15;    // nats per column of box bias attributed to chance

// Propagation over the all-vs-all hit graph.
constexpr double kMutualBonus = 0.12;    // share of the weaker direction added to the stronger
constexpr double kReverseBits = 20.0;    // a one-way hit this strong is added to the other query
constexpr double kReverseFactor = 0.95;
constexpr double kEdgeEvalue = 2e-2;     // confident edges of the graph
constexpr double kStartEvalue = 1.0;     // direct hits that start the propagation
constexpr size_t kMaxEdges = 60;         // edges per node
constexpr size_t kMaxActive = 160;       // nodes that propagate per hop
constexpr int kHops = 3;
constexpr double kHopDecay = 0.70;
constexpr double kMinDiffusion = 0.005;
constexpr double kInsertBits = 24.0;     // propagated score needed to add a new hit

// GCC/Clang vector extension: compiles to AVX2/FMA when available.
constexpr int kPackLanes = 8;
constexpr int kPackVecs = 3;
typedef float FloatVec __attribute__((vector_size(32)));
typedef int32_t IntVec __attribute__((vector_size(32)));
using PackedColumn = std::array<FloatVec, kPackVecs>;  // 20 residues, zero-padded to 24

// A profile prepared for co-emission scoring, with gap costs in nats.
struct CoemitProf {
    std::vector<PackedColumn> f;       // residue frequencies
    std::vector<PackedColumn> f_div;   // frequencies over background
    PackedColumn mean_f{};             // mean frequencies of the unmasked columns
    PackedColumn mean_f_div{};
    std::vector<float> go, ge;
    bool enriched = false;             // carries information beyond its own sequence
};

inline float dot(const PackedColumn& a, const PackedColumn& b) {
    FloatVec sum = a[0] * b[0];
    for (size_t v = 1; v < kPackVecs; ++v) sum += a[v] * b[v];
    sum += __builtin_shuffle(sum, IntVec{4, 5, 6, 7, 0, 1, 2, 3});
    sum += __builtin_shuffle(sum, IntVec{2, 3, 0, 1, 6, 7, 4, 5});
    return sum[0] + sum[1];
}

inline float log_odds(float odds) { return fast_logf_impl(std::max(odds, kMinOdds)); }

// Mean of the unmasked columns beg..end; false when all of them are masked.
bool mean_column(const std::vector<PackedColumn>& cols, const std::vector<uint8_t>& seq,
                 int beg, int end, PackedColumn& mean) {
    mean = {};
    int n = 0;
    for (int p = beg; p <= end; ++p) {
        if (seq[static_cast<size_t>(p)] & MASK_BIT) continue;
        for (size_t v = 0; v < kPackVecs; ++v) mean[v] += cols[static_cast<size_t>(p)][v];
        ++n;
    }
    if (n == 0) return false;
    for (FloatVec& v : mean) v /= static_cast<float>(n);
    return true;
}

std::vector<CoemitProf> pack_profiles(const std::vector<QueryProfile>& profiles, int threads) {
    PackedColumn background{}, inverse{};
    for (int a = 0; a < AA_ALPHA; ++a) {
        const size_t v = static_cast<size_t>(a / kPackLanes);
        background[v][a % kPackLanes] = static_cast<float>(BG_FREQ[static_cast<size_t>(a)]);
        inverse[v][a % kPackLanes] = static_cast<float>(1.0 / BG_FREQ[static_cast<size_t>(a)]);
    }
    std::vector<CoemitProf> packed(profiles.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (size_t n = 0; n < profiles.size(); ++n) {
        const QueryProfile& prof = profiles[n];
        CoemitProf& out = packed[n];
        const size_t len = static_cast<size_t>(prof.len);
        out.f.resize(len);
        out.f_div.resize(len);
        out.go.resize(len);
        out.ge.resize(len);
        for (size_t p = 0; p < len; ++p) {
            for (int a = 0; a < AA_ALPHA; ++a) {
                out.f[p][static_cast<size_t>(a / kPackLanes)][a % kPackLanes] = prof.freq_row(static_cast<int>(p))[a];
            }
            for (size_t v = 0; v < kPackVecs; ++v) out.f_div[p][v] = out.f[p][v] * inverse[v];
            out.go[p] = kPpGapOpen * static_cast<float>(prof.gap_open[p]) / DEFAULT_GAP_OPEN;
            out.ge[p] = kPpGapExt * static_cast<float>(prof.gap_ext[p]) / DEFAULT_GAP_EXT;
        }
        if (!mean_column(out.f, prof.seq, 0, prof.len - 1, out.mean_f)) out.mean_f = background;
        for (size_t v = 0; v < kPackVecs; ++v) out.mean_f_div[v] = out.mean_f[v] * inverse[v];
        out.enriched = prof.has_profile ||
                       std::any_of(prof.neff.begin(), prof.neff.end(), [](float x) { return x > kPpMinNeff; });
    }
    return packed;
}

double mean_neff(const QueryProfile& prof, int beg, int end) {
    double sum = 0.0;
    for (int p = beg; p <= end; ++p) sum += prof.neff[static_cast<size_t>(p)];
    return sum / (end - beg + 1);
}

struct PpAlignment {
    double score = 0.0;  // nats after the box correction
    int q_beg = 0, q_end = 0, t_beg = 0, t_end = 0;
};

struct PpWorkspace {
    // Path score with the cell where the path starts.
    struct Cell { float s = 0; int q = 0, t = 0; };
    std::vector<Cell> H, E;
    std::vector<float> row, bias_q, bias_t;
};

// Local alignment of two profiles by the log-odds that both columns emit the same residue
// (Soding 2005), minus the odds expected from the mean composition of the other protein. The
// score is in nats by construction, so no scale is estimated from the score matrix.
PpAlignment align_profiles(const QueryProfile& P, const CoemitProf& QP, const QueryProfile& T,
                           const CoemitProf& TP, PpWorkspace& ws) {
    using Cell = PpWorkspace::Cell;
    const size_t nq = static_cast<size_t>(P.len), nt = static_cast<size_t>(T.len);
    ws.bias_q.resize(nq);
    ws.bias_t.resize(nt);
    ws.row.resize(nt);
    for (size_t i = 0; i < nq; ++i) ws.bias_q[i] = log_odds(dot(QP.f[i], TP.mean_f_div));
    for (size_t j = 0; j < nt; ++j) ws.bias_t[j] = log_odds(dot(TP.f[j], QP.mean_f_div));
    ws.H.assign(nt, Cell{});
    ws.E.assign(nt, Cell{});
    Cell* const H = ws.H.data();
    Cell* const E = ws.E.data();
    float* const row = ws.row.data();
    const float* const bias_t = ws.bias_t.data();
    const float* const tgo = TP.go.data();
    const float* const tge = TP.ge.data();

    Cell best;
    int bq = 0, bt = 0;
    for (size_t i = 0; i < nq; ++i) {
        const PackedColumn& col = QP.f[i];
        const float bias = ws.bias_q[i];
        for (size_t j = 0; j < nt; ++j) row[j] = dot(col, TP.f_div[j]);
        for (size_t j = 0; j < nt; ++j) row[j] = log_odds(row[j]) - 0.5f * (bias + bias_t[j]);
        for (size_t j = 0; j < nt; ++j) {
            if ((P.seq[i] | T.seq[j]) & MASK_BIT) row[j] = std::min(row[j], 0.0f);
        }
        const float qgo = QP.go[i], qge = QP.ge[i];
        Cell diag, F, prev;
        for (size_t j = 0; j < nt; ++j) {
            const float go = 0.5f * (qgo + tgo[j]);
            const float ge = 0.5f * (qge + tge[j]);
            if (prev.s - go > F.s) F = {prev.s - go, prev.q, prev.t};
            F.s = std::max(0.f, F.s - ge);
            Cell c = diag.s > 0 ? diag : Cell{0, static_cast<int>(i), static_cast<int>(j)};
            c.s = std::max(0.f, c.s + row[j]);
            if (E[j].s > c.s) c = E[j];
            if (F.s > c.s) c = F;
            if (c.s - go > E[j].s) E[j] = {c.s - go, c.q, c.t};
            E[j].s = std::max(0.f, E[j].s - ge);
            diag = H[j];
            H[j] = prev = c;
            if (c.s > best.s) { best = c; bq = static_cast<int>(i); bt = static_cast<int>(j); }
        }
    }
    PpAlignment out{best.s, best.q, bq, best.t, bt};
    if (best.s <= 0) return out;

    // The means of a whole protein miss a biased sub-domain. Charge the composition shared by
    // the two sides of the aligned box, beyond what the column scores already removed.
    PackedColumn box_q, box_t_div;
    if (mean_column(QP.f, P.seq, best.q, bq, box_q) && mean_column(TP.f_div, T.seq, best.t, bt, box_t_div)) {
        double removed_q = 0.0, removed_t = 0.0;
        for (int i = best.q; i <= bq; ++i) removed_q += ws.bias_q[static_cast<size_t>(i)];
        for (int j = best.t; j <= bt; ++j) removed_t += ws.bias_t[static_cast<size_t>(j)];
        const double removed = 0.5 * (removed_q / (bq - best.q + 1) + removed_t / (bt - best.t + 1));
        const double excess = log_odds(dot(box_q, box_t_div)) - std::max(kBoxBiasFree, removed);
        out.score = std::max(0.0, out.score - std::max(0.0, excess) * (bq - best.q + 1));
    }
    return out;
}

double search_space(const QueryProfile& prof, const DbStats& stats) {
    return std::max(1.0, double(prof.eff_len)) * std::max(1.0, double(stats.total_res));
}

// Bits charged to a target for its length relative to the database mean, as in score_chunk_candidates.
double length_bits(int len, const DbStats& stats) {
    const double mean = std::max(1.0, double(stats.total_res) / std::max(1.0, double(stats.n_seqs)));
    return std::log2(std::max(1.0, double(len)) / mean);
}

double bits_to_evalue(double space, double bits) {
    return std::clamp(space * std::exp(-LN2 * bits), 1e-300, 1e6);
}

void sort_hits(std::vector<Hit>& hits) {
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        if (a.evalue != b.evalue) return a.evalue < b.evalue;
        if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
        return a.t_global_id < b.t_global_id;
    });
    if (hits.size() > MAX_HITS_PER_QUERY) hits.resize(MAX_HITS_PER_QUERY);
}

// Queries of an all-vs-all search as targets: database ID and name. The name comes from the hits,
// so it stays empty for a protein that no query found.
struct Node {
    uint64_t global_id = 0;
    std::string name;
};

// A hit of another query, or of this one, found by its position in the hit lists.
struct HitRef {
    int node = 0;       // the protein at the other end
    uint32_t rank = 0;
};

// Both directions of a pair describe the same alignment. The stronger score wins, with a bonus
// when the other direction confirms it. A clear hit found in one direction only is copied. The
// reverse score was charged for the length of this query, so it is first charged for the target.
std::vector<Node> symmetrize_hits(const std::vector<QueryProfile>& profiles, const std::vector<int>& mapping,
                                  const DbStats& stats, int threads, std::vector<std::vector<Hit>>& all_hits) {
    const size_t n = all_hits.size();
    std::vector<Node> nodes(n);
    std::vector<uint8_t> seen(n, 0);
    for (size_t g = 0; g < mapping.size(); ++g) {
        if (mapping[g] < 0 || seen[static_cast<size_t>(mapping[g])]) continue;
        seen[static_cast<size_t>(mapping[g])] = 1;
        nodes[static_cast<size_t>(mapping[g])].global_id = g;
    }
    // incoming[v]: hits of other queries on v, ordered by query.
    std::vector<std::vector<HitRef>> incoming(n);
    for (size_t u = 0; u < n; ++u) {
        for (size_t k = 0; k < all_hits[u].size(); ++k) {
            const int v = mapping[all_hits[u][k].t_global_id];
            if (v < 0 || v == static_cast<int>(u)) continue;
            Node& node = nodes[static_cast<size_t>(v)];
            if (node.name.empty()) node.name = all_hits[u][k].target_name;
            incoming[static_cast<size_t>(v)].push_back({static_cast<int>(u), static_cast<uint32_t>(k)});
        }
    }

    // Read all original scores before any list changes.
    std::vector<std::vector<double>> new_bits(n);
    std::vector<std::vector<Hit>> added(n);
#pragma omp parallel num_threads(threads)
    {
    std::vector<int> rank_of(n, -1);  // best hit of the current query on each node
#pragma omp for schedule(dynamic, 16)
    for (size_t u = 0; u < n; ++u) {
        const auto& hits = all_hits[u];
        new_bits[u].resize(hits.size());
        for (size_t k = hits.size(); k-- > 0;) {
            new_bits[u][k] = hits[k].bitscore;
            const int v = mapping[hits[k].t_global_id];
            if (v >= 0) rank_of[static_cast<size_t>(v)] = static_cast<int>(k);
        }
        for (const HitRef& in : incoming[u]) {
            const Hit& back = all_hits[static_cast<size_t>(in.node)][in.rank];
            const double reverse = std::max(0.0, back.bitscore + length_bits(profiles[u].len, stats) -
                                                     length_bits(profiles[static_cast<size_t>(in.node)].len, stats));
            const int k = rank_of[static_cast<size_t>(in.node)];
            if (k >= 0) {
                const double forward = hits[static_cast<size_t>(k)].bitscore;
                new_bits[u][static_cast<size_t>(k)] =
                    std::max(forward, reverse) + kMutualBonus * std::min(forward, reverse);
                continue;
            }
            const Node& node = nodes[static_cast<size_t>(in.node)];
            if (reverse < kReverseBits || node.name.empty()) continue;
            Hit h = back;
            h.t_global_id = node.global_id;
            h.target_name = node.name;
            h.bitscore = kReverseFactor * reverse;
            std::swap(h.q_beg, h.t_beg);
            std::swap(h.q_end, h.t_end);
            added[u].push_back(std::move(h));
        }
        for (const Hit& h : hits) {
            const int v = mapping[h.t_global_id];
            if (v >= 0) rank_of[static_cast<size_t>(v)] = -1;
        }
    }
#pragma omp for schedule(dynamic, 16)
    for (size_t u = 0; u < n; ++u) {
        const double space = search_space(profiles[u], stats);
        auto& hits = all_hits[u];
        for (size_t k = 0; k < hits.size(); ++k) hits[k].bitscore = new_bits[u][k];
        std::move(added[u].begin(), added[u].end(), std::back_inserter(hits));
        for (Hit& h : hits) h.evalue = bits_to_evalue(space, h.bitscore);
        sort_hits(hits);
    }
    }
    return nodes;
}

struct Edge {
    int v = 0;
    double w = 0.0;
    int u_beg = 0, u_end = 0, v_beg = 0, v_end = 0;  // aligned intervals on both nodes
};

double edge_affinity(double bits) { return 1.0 / (1.0 + std::exp(-(bits - 32.0) / 4.5)); }

// Ranking by diffusion over the hit graph (Weston et al. 2004): a protein scores when confident
// neighbors of the query's hits point to it. A path continues through a protein only where the
// incoming and outgoing alignments overlap, and only the overlap moves on. Two proteins that
// match different domains of a third one therefore stay unconnected.
void diffuse_hits(const std::vector<QueryProfile>& profiles, const std::vector<int>& mapping,
                  const DbStats& stats, const std::vector<Node>& nodes, int threads,
                  std::vector<std::vector<Hit>>& all_hits) {
    const size_t n = all_hits.size();
    std::vector<std::vector<Edge>> graph(n);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (size_t u = 0; u < n; ++u) {
        double total = 1.0;  // damps nodes with few neighbors
        for (const Hit& h : all_hits[u]) {
            if (h.evalue > kEdgeEvalue || graph[u].size() == kMaxEdges) break;
            const int v = mapping[h.t_global_id];
            if (v < 0 || v == static_cast<int>(u)) continue;
            graph[u].push_back({v, edge_affinity(h.bitscore), h.q_beg, h.q_end, h.t_beg, h.t_end});
            total += graph[u].back().w;
        }
        for (Edge& e : graph[u]) e.w /= total;
    }

    struct State {
        double direct = 0.0;     // affinity of the query's own hit
        double inflow = 0.0;     // received in the current hop
        double strongest = 0.0;  // largest single contribution, which sets the interval
        int beg = 0, end = -1;   // part of the node that the query reaches
    };
    struct Source { int node; double activity; int beg, end; };
#pragma omp parallel num_threads(threads)
    {
    std::vector<State> state(n);
    std::vector<uint8_t> touched_flag(n, 0);
    std::vector<int> touched;
    std::vector<Source> sources;
#pragma omp for schedule(dynamic, 16)
    for (size_t q = 0; q < n; ++q) {
        auto& hits = all_hits[q];
        touched.clear();
        const auto touch = [&](int v) {
            if (touched_flag[static_cast<size_t>(v)]) return;
            touched_flag[static_cast<size_t>(v)] = 1;
            state[static_cast<size_t>(v)] = State{};
            touched.push_back(v);
        };
        for (const Hit& h : hits) {
            if (h.evalue > kStartEvalue) break;
            const int v = mapping[h.t_global_id];
            if (v < 0 || v == static_cast<int>(q) || touched_flag[static_cast<size_t>(v)]) continue;
            touch(v);
            State& s = state[static_cast<size_t>(v)];
            s.direct = edge_affinity(h.bitscore);
            s.beg = h.t_beg;
            s.end = h.t_end;
        }
        for (int hop = 0; hop < kHops; ++hop) {
            sources.clear();
            for (const int v : touched) {
                State& s = state[static_cast<size_t>(v)];
                sources.push_back({v, s.direct + s.inflow, s.beg, s.end});
                s.inflow = s.strongest = 0.0;
            }
            std::sort(sources.begin(), sources.end(), [](const Source& a, const Source& b) {
                return a.activity != b.activity ? a.activity > b.activity : a.node < b.node;
            });
            if (sources.size() > kMaxActive) sources.resize(kMaxActive);
            for (const Source& k : sources) {
                for (const Edge& e : graph[static_cast<size_t>(k.node)]) {
                    if (e.v == static_cast<int>(q)) continue;
                    const int beg = std::max(k.beg, e.u_beg), end = std::min(k.end, e.u_end);
                    const int shorter = std::min(k.end - k.beg, e.u_end - e.u_beg) + 1;
                    if (100 * (end - beg + 1) < 35 * shorter) continue;
                    const double flow = kHopDecay * k.activity * e.w;
                    touch(e.v);
                    State& s = state[static_cast<size_t>(e.v)];
                    s.inflow += flow;
                    if (s.direct == 0.0 && flow > s.strongest) {
                        s.strongest = flow;
                        // Project the overlap onto the next node, ignoring gaps.
                        s.beg = std::min(e.v_beg + (beg - e.u_beg), e.v_end);
                        s.end = std::max(e.v_end - (e.u_end - end), s.beg);
                    }
                }
            }
        }

        const double space = search_space(profiles[q], stats);
        const auto propagated_bits = [](double inflow) {
            return inflow > kMinDiffusion ? 20.0 + 20.0 * std::log1p(25.0 * inflow) : 0.0;
        };
        for (Hit& h : hits) {
            const int v = mapping[h.t_global_id];
            if (v < 0 || !touched_flag[static_cast<size_t>(v)]) continue;
            State& s = state[static_cast<size_t>(v)];
            const double bits = propagated_bits(s.inflow);
            touched_flag[static_cast<size_t>(v)] = 2;  // already in the list
            if (bits <= h.bitscore) continue;
            h.bitscore = bits;
            h.evalue = bits_to_evalue(space, bits);
        }
        for (const int v : touched) {
            const State& s = state[static_cast<size_t>(v)];
            const Node& node = nodes[static_cast<size_t>(v)];
            const double bits = propagated_bits(s.inflow);
            if (touched_flag[static_cast<size_t>(v)] == 1 && bits >= kInsertBits && !node.name.empty()) {
                Hit h;
                h.t_global_id = node.global_id;
                h.target_name = node.name;
                h.bitscore = bits;
                h.evalue = bits_to_evalue(space, bits);
                h.q_end = static_cast<uint16_t>(profiles[q].len - 1);  // no alignment of its own
                h.t_beg = static_cast<uint16_t>(s.beg);
                h.t_end = static_cast<uint16_t>(s.end);
                hits.push_back(std::move(h));
            }
            touched_flag[static_cast<size_t>(v)] = 0;
        }
        sort_hits(hits);
    }
    }
}

}  // namespace

void rescore_profile_profile(const std::vector<QueryProfile>& q_profiles,
                             const std::vector<QueryProfile>& t_profiles,
                             const std::vector<int>& global_to_tprof,
                             const DbStats& db_stats,
                             int threads,
                             std::vector<std::vector<Hit>>& all_hits) {
    const bool same_set = &q_profiles == &t_profiles;
    const size_t top = same_set ? kPpTopSame : kPpTopOther;
    const std::vector<CoemitProf> q_packed = pack_profiles(q_profiles, threads);
    const std::vector<CoemitProf> t_own = same_set ? std::vector<CoemitProf>{} : pack_profiles(t_profiles, threads);
    const std::vector<CoemitProf>& t_packed = same_set ? q_packed : t_own;

#pragma omp parallel num_threads(threads)
    {
    PpWorkspace ws;
#pragma omp for schedule(dynamic, 1)
    for (size_t q = 0; q < all_hits.size(); ++q) {
        const QueryProfile& P = q_profiles[q];
        const double space = search_space(P, db_stats);
        for (size_t k = 0; k < std::min(all_hits[q].size(), top); ++k) {
            Hit& h = all_hits[q][k];
            const int ti = global_to_tprof[h.t_global_id];
            if (ti < 0) continue;
            const QueryProfile& T = t_profiles[static_cast<size_t>(ti)];
            const CoemitProf& TP = t_packed[static_cast<size_t>(ti)];
            if (!q_packed[q].enriched && !TP.enriched) continue;
            const PpAlignment aln = align_profiles(P, q_packed[q], T, TP, ws);
            if (aln.score <= 0.0) continue;

            const double pp_bits = std::max(0.0, std::max(0.0, (kPpGapped * aln.score - std::log(kPpK)) / LN2) -
                                                     length_bits(T.len, db_stats));
            const double w_q = std::min(1.0, (mean_neff(P, aln.q_beg, aln.q_end) - 1.0) / kPpRichNeff);
            const double w_t = std::min(1.0, (mean_neff(T, aln.t_beg, aln.t_end) - 1.0) / kPpRichNeff);
            const double w_pp = kPpBaseWeight +
                                kPpRichWeight * std::max(w_q, w_t) * (0.5 + 0.5 * std::min(w_q, w_t));
            if (pp_bits <= h.bitscore) continue;  // rescoring only raises a score
            h.bitscore = w_pp * pp_bits + (1.0 - w_pp) * h.bitscore;
            h.evalue = bits_to_evalue(space, h.bitscore);
            h.q_beg = static_cast<uint16_t>(aln.q_beg);
            h.q_end = static_cast<uint16_t>(aln.q_end);
            h.t_beg = static_cast<uint16_t>(aln.t_beg);
            h.t_end = static_cast<uint16_t>(aln.t_end);
        }
        sort_hits(all_hits[q]);
    }
    }

    if (!same_set) return;
    const std::vector<Node> nodes = symmetrize_hits(q_profiles, global_to_tprof, db_stats, threads, all_hits);
    diffuse_hits(q_profiles, global_to_tprof, db_stats, nodes, threads, all_hits);
}

}  // namespace crestsearch
