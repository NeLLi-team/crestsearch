// Profile-versus-sequence alignment: striped Smith-Waterman, local composition
// statistics, local Forward rescoring, and traceback for profile construction.
//
// Gap model (all costs positive, PSSM_SCALE units, p = query column):
//   deleting query column p      costs gap_ext[p], plus gap_open[p] when it opens the gap
//   inserting a residue after p  costs gap_ext[p], plus gap_open[p] when it opens the gap
#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numbers>
#include <vector>

#ifdef __SSE2__
#include <xmmintrin.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace crestsearch {

namespace detail {

// Local alignment with inclusive 0-based coordinates; score 0 means "no alignment".
struct LocalAlignment {
    int score = 0;
    int q_beg = -1;
    int q_end = -1;
    int t_beg = -1;
    int t_end = -1;
};

}  // namespace detail

namespace {

using detail::LocalAlignment;

constexpr double LN2 = std::numbers::ln2;

// Composition statistics: background pseudocounts added to the aligned target composition.
constexpr double kCompPseudo = 100.0;
// Null-2 bias below this many nats is normal for a globular domain and costs nothing.
constexpr double kNull2Threshold = 9.5;
// Forward pair model: gap-open and gap-extend probabilities at the default gap costs, and the
// per-column probability of leaving the aligned region.
constexpr double kFwdOpen = 0.02;
constexpr double kFwdExtend = 0.6;
constexpr double kFwdExit = 0.002;
// Cost (nats, beyond log(m * n)) of adding a further domain to a Forward score.
constexpr double kFwdRelocate = 7.0;
// Below this local/profile lambda ratio, repeated copies add nothing to a Forward score.
constexpr double kFwdMultiRatio = 0.75;
constexpr double kFwdBlend = 0.60;
constexpr double kFwdK = 2.0;
// Alignment trimming: per-column cost that a flank must out-score to stay in the profile. Small
// databases keep the weak flanks of remote domains; in large ones over-extension is the larger risk.
constexpr double kTrimTaxSmall = 0.7;
constexpr double kTrimTaxLarge = 1.1;
constexpr uint64_t kSmallDbSeqs = 300'000;

constexpr size_t kMaxForward = 1200;        // Forward-rescored hits per query and chunk
constexpr size_t kSmallCandidates = 1000;   // up to this many candidates, Forward takes only the
constexpr size_t kMinForward = 220;         // best third of them, and at least this many hits
constexpr size_t kMaxAdjusted = 4500;       // hits per query and chunk aligned with start cells
constexpr double kForwardSlack = 16.0;      // Forward can rescue E-values this far above e_report
constexpr size_t kMaxTraceCells = 1u << 26; // larger alignment boxes never enter a profile
constexpr int kMaxSeqLen = 65535;           // Hit coordinates are 16-bit

// Rows 0..20 score plain residues, rows 21..41 the same residues when soft-masked.
constexpr int kRows = 42;

constexpr std::array<uint8_t, 256> kRowOf = [] {
    std::array<uint8_t, 256> t{};
    for (int b = 0; b < 256; ++b) {
        const int aa = std::min<int>(b & AA_CODE_MASK, AA_X);
        t[static_cast<size_t>(b)] = static_cast<uint8_t>((b & MASK_BIT) ? aa + 21 : aa);
    }
    return t;
}();

// A soft-masked target residue may bridge an alignment but never earns score.
inline int cell_score(const int8_t* pssm_row, int row) {
    return row < 21 ? pssm_row[row] : std::min<int>(0, pssm_row[row - 21]);
}

template <class T>
struct SimdAllocator {
    using value_type = T;
    SimdAllocator() = default;
    template <class U>
    SimdAllocator(const SimdAllocator<U>&) noexcept {}
    T* allocate(size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{32}));
    }
    void deallocate(T* p, size_t) noexcept { ::operator delete(p, std::align_val_t{32}); }
    template <class U>
    bool operator==(const SimdAllocator<U>&) const noexcept { return true; }
};

template <class T>
using SimdVec = std::vector<T, SimdAllocator<T>>;

// Positive root of sum_s mass[s] * exp(lambda * s) = 1 for scores s = index - 128.
// Returns 0 when the expected score is not negative or no positive score exists.
double solve_lambda(const std::array<double, 256>& mass) {
    int lo = 0, hi = 255;
    while (lo < 256 && mass[static_cast<size_t>(lo)] <= 0.0) ++lo;
    while (hi >= 0 && mass[static_cast<size_t>(hi)] <= 0.0) --hi;
    double total = 0.0, mean = 0.0;
    for (int i = lo; i <= hi; ++i) {
        total += mass[static_cast<size_t>(i)];
        mean += mass[static_cast<size_t>(i)] * (i - 128);
    }
    if (hi <= 128 || total <= 0.0 || mean >= 0.0) return 0.0;

    const auto eval = [&](double lambda) {
        const double step = std::exp(lambda);
        double term = std::exp(lambda * (lo - 128));
        double f = -total, df = 0.0;
        for (int i = lo; i <= hi; ++i, term *= step) {
            const double v = mass[static_cast<size_t>(i)] * term;
            f += v;
            df += v * (i - 128);
        }
        return std::pair{f, df};
    };
    // The function is convex, so Newton descends monotonically from right of the root.
    double lambda = B62_LAMBDA_UNGAPPED / PSSM_SCALE;
    while (eval(lambda).first < 0.0 && lambda < 8.0) lambda *= 1.5;
    for (int it = 0; it < 30; ++it) {
        const auto [f, df] = eval(lambda);
        const double next = lambda - f / df;
        if (!(next > 0.0)) return 0.0;
        const bool done = std::abs(next - lambda) < 1e-9 * lambda;
        lambda = next;
        if (done) break;
    }
    return lambda;
}

// ---------------------------------------------------------------- Smith-Waterman

#ifdef __AVX2__

constexpr int kLanes = 16;

struct StripedProfile {
    int len = 0;
    int seg = 0;
    SimdVec<int16_t> score;          // [kRows][seg][lanes]
    SimdVec<int16_t> gap_open;       // [seg][lanes]
    SimdVec<int16_t> gap_ext;        // [seg][lanes]
    SimdVec<int16_t> gap_open_next;  // gap_open of query column p + 1, stored at p (0 past the end)

    void build(const QueryProfile& prof) {
        len = std::min(prof.len, kMaxSeqLen);
        seg = (len + kLanes - 1) / kLanes;
        const size_t cells = static_cast<size_t>(seg) * kLanes;
        score.resize(cells * kRows);
        gap_open.resize(cells);
        gap_ext.resize(cells);
        gap_open_next.resize(cells);
        for (int s = 0; s < seg; ++s) {
            for (int l = 0; l < kLanes; ++l) {
                const int p = l * seg + s;
                const size_t at = static_cast<size_t>(s) * kLanes + static_cast<size_t>(l);
                const bool real = p < len;
                gap_open[at] = real ? prof.gap_open[static_cast<size_t>(p)] : int16_t{0};
                gap_ext[at] = real ? prof.gap_ext[static_cast<size_t>(p)] : int16_t{0};
                gap_open_next[at] = p + 1 < len ? prof.gap_open[static_cast<size_t>(p) + 1] : int16_t{0};
                const int8_t* row = real ? prof.pssm_row(p) : nullptr;
                for (int r = 0; r < kRows; ++r) {
                    score[static_cast<size_t>(r) * cells + at] =
                        real ? static_cast<int16_t>(cell_score(row, r))
                             : std::numeric_limits<int16_t>::min();
                }
            }
        }
    }
};

// Wrapper that keeps the vector alignment when used as a container element.
struct ShortVec {
    __m256i v;
};

struct SwWorkspace {
    SimdVec<ShortVec> h_load, h_store, e;
    SimdVec<ShortVec> hq_load, hq_store, eq;  // query start of the path ending in H / E
    SimdVec<ShortVec> ht_load, ht_store, et;  // target start of the path ending in H / E
};

// Shift lanes up by one (lane l -> l + 1); lane 0 becomes zero.
inline __m256i shift_lane(__m256i v) {
    return _mm256_alignr_epi8(v, _mm256_permute2x128_si256(v, v, 0x08), 14);
}

inline int max_lane(__m256i v) {
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    // minpos works on unsigned values: flip so that the signed maximum becomes the minimum.
    m = _mm_xor_si128(m, _mm_set1_epi16(0x7FFF));
    return static_cast<int16_t>(_mm_extract_epi16(_mm_minpos_epu16(m), 0) ^ 0x7FFF);
}

// Farrar (2007) striped Smith-Waterman. Scores are stored with zero at -32768, so saturating
// arithmetic supplies the local-alignment floor and the usable range is 0..65535.
// With kStarts, the start cell of every path is carried along with its score.
// Ties resolve to the smallest target end, then the smallest query end.
template <bool kStarts>
LocalAlignment sw_striped(const StripedProfile& sp, const uint8_t* target, int tlen,
                          SwWorkspace& ws) {
    LocalAlignment best;
    const int seg = sp.seg;
    if (seg == 0) return best;
    tlen = std::min(tlen, kMaxSeqLen);

    const __m256i floor = _mm256_set1_epi16(std::numeric_limits<int16_t>::min());
    const __m256i floor_lane0 = _mm256_setr_epi16(std::numeric_limits<int16_t>::min(),
                                                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const auto shift_score = [&](__m256i v) { return _mm256_or_si256(shift_lane(v), floor_lane0); };

    const size_t n = static_cast<size_t>(seg);
    ws.h_load.assign(n, {floor});
    ws.h_store.assign(n, {floor});
    ws.e.assign(n, {floor});
    __m256i q_base = _mm256_setzero_si256();
    if constexpr (kStarts) {
        for (auto* v : {&ws.hq_load, &ws.hq_store, &ws.eq, &ws.ht_load, &ws.ht_store, &ws.et}) {
            v->assign(n, {_mm256_setzero_si256()});
        }
        alignas(32) std::array<int16_t, kLanes> base{};
        for (int l = 0; l < kLanes; ++l) {
            base[static_cast<size_t>(l)] = static_cast<int16_t>(static_cast<uint16_t>(l * seg));
        }
        q_base = _mm256_load_si256(reinterpret_cast<const __m256i*>(base.data()));
    }

    const auto* gap_open = reinterpret_cast<const __m256i*>(sp.gap_open.data());
    const auto* gap_ext = reinterpret_cast<const __m256i*>(sp.gap_ext.data());
    const auto* gap_open_next = reinterpret_cast<const __m256i*>(sp.gap_open_next.data());
    const auto* score = reinterpret_cast<const __m256i*>(sp.score.data());
    ShortVec* e_col = ws.e.data();

    int best_biased = std::numeric_limits<int16_t>::min();
    __m256i best_vec = floor;

    for (int j = 0; j < tlen; ++j) {
        const __m256i* row = score + static_cast<size_t>(kRowOf[target[j]]) * n;
        const ShortVec* h_load = ws.h_load.data();
        ShortVec* h_store = ws.h_store.data();
        const __m256i vj = _mm256_set1_epi16(static_cast<int16_t>(static_cast<uint16_t>(j)));

        __m256i diag = shift_score(h_load[n - 1].v);
        __m256i diag_q{}, diag_t{};
        if constexpr (kStarts) {
            diag_q = shift_lane(ws.hq_load[n - 1].v);
            diag_t = shift_lane(ws.ht_load[n - 1].v);
        }
        __m256i h_prev = floor, f = floor, col_max = floor;
        __m256i h_prev_q{}, h_prev_t{}, fq{}, ft{};

        for (size_t s = 0; s < n; ++s) {
            const __m256i go = _mm256_load_si256(gap_open + s);
            const __m256i ge = _mm256_load_si256(gap_ext + s);
            const __m256i e = e_col[s].v;

            const __m256i f_open = _mm256_subs_epi16(h_prev, go);
            if constexpr (kStarts) {
                const __m256i ext_wins = _mm256_cmpgt_epi16(f, f_open);
                fq = _mm256_blendv_epi8(h_prev_q, fq, ext_wins);
                ft = _mm256_blendv_epi8(h_prev_t, ft, ext_wins);
            }
            f = _mm256_subs_epi16(_mm256_max_epi16(f_open, f), ge);

            const __m256i match = _mm256_adds_epi16(diag, _mm256_load_si256(row + s));
            const __m256i h_me = _mm256_max_epi16(match, e);
            const __m256i h = _mm256_max_epi16(h_me, f);
            col_max = _mm256_max_epi16(col_max, h);
            h_store[s].v = h;

            const __m256i e_open = _mm256_subs_epi16(h, go);
            e_col[s].v = _mm256_subs_epi16(_mm256_max_epi16(e_open, e), ge);

            if constexpr (kStarts) {
                const __m256i fresh = _mm256_cmpeq_epi16(diag, floor);
                const __m256i vp = _mm256_add_epi16(q_base, _mm256_set1_epi16(static_cast<int16_t>(s)));
                __m256i hq = _mm256_blendv_epi8(diag_q, vp, fresh);
                __m256i ht = _mm256_blendv_epi8(diag_t, vj, fresh);
                const __m256i e_wins = _mm256_cmpgt_epi16(e, match);
                hq = _mm256_blendv_epi8(hq, ws.eq[s].v, e_wins);
                ht = _mm256_blendv_epi8(ht, ws.et[s].v, e_wins);
                const __m256i f_wins = _mm256_cmpgt_epi16(f, h_me);
                hq = _mm256_blendv_epi8(hq, fq, f_wins);
                ht = _mm256_blendv_epi8(ht, ft, f_wins);
                const __m256i e_ext_wins = _mm256_cmpgt_epi16(e, e_open);
                ws.eq[s].v = _mm256_blendv_epi8(hq, ws.eq[s].v, e_ext_wins);
                ws.et[s].v = _mm256_blendv_epi8(ht, ws.et[s].v, e_ext_wins);
                ws.hq_store[s].v = hq;
                ws.ht_store[s].v = ht;
                diag_q = ws.hq_load[s].v;
                diag_t = ws.ht_load[s].v;
                h_prev_q = hq;
                h_prev_t = ht;
            }
            diag = h_load[s].v;
            h_prev = h;
        }

        // Lazy F: carry deletions across lane boundaries until they cannot change any cell.
        {
            const __m256i h_wrap = _mm256_subs_epi16(shift_score(h_prev), gap_open[0]);
            const __m256i f_wrap = shift_score(f);
            if constexpr (kStarts) {
                const __m256i ext_wins = _mm256_cmpgt_epi16(f_wrap, h_wrap);
                fq = _mm256_blendv_epi8(shift_lane(h_prev_q), shift_lane(fq), ext_wins);
                ft = _mm256_blendv_epi8(shift_lane(h_prev_t), shift_lane(ft), ext_wins);
            }
            f = _mm256_subs_epi16(_mm256_max_epi16(h_wrap, f_wrap), gap_ext[0]);
        }
        for (size_t s = 0;;) {
            const __m256i h = h_store[s].v;
            const __m256i live = _mm256_cmpgt_epi16(f, _mm256_subs_epi16(h, gap_open_next[s]));
            if (_mm256_testz_si256(live, live)) break;
            const __m256i e_from_f =
                _mm256_subs_epi16(_mm256_subs_epi16(f, gap_open[s]), gap_ext[s]);
            if constexpr (kStarts) {
                const __m256i f_wins = _mm256_cmpgt_epi16(f, h);
                ws.hq_store[s].v = _mm256_blendv_epi8(ws.hq_store[s].v, fq, f_wins);
                ws.ht_store[s].v = _mm256_blendv_epi8(ws.ht_store[s].v, ft, f_wins);
                const __m256i e_wins = _mm256_cmpgt_epi16(e_from_f, e_col[s].v);
                ws.eq[s].v = _mm256_blendv_epi8(ws.eq[s].v, fq, e_wins);
                ws.et[s].v = _mm256_blendv_epi8(ws.et[s].v, ft, e_wins);
            }
            h_store[s].v = _mm256_max_epi16(h, f);
            e_col[s].v = _mm256_max_epi16(e_col[s].v, e_from_f);
            if (++s == n) {
                s = 0;
                f = shift_score(f);
                if constexpr (kStarts) {
                    fq = shift_lane(fq);
                    ft = shift_lane(ft);
                }
            }
            f = _mm256_subs_epi16(f, gap_ext[s]);
        }

        const __m256i better = _mm256_cmpgt_epi16(col_max, best_vec);
        if (!_mm256_testz_si256(better, better)) {
            best_biased = max_lane(col_max);
            best_vec = _mm256_set1_epi16(static_cast<int16_t>(best_biased));
            best.t_end = j;
            best.q_end = std::numeric_limits<int>::max();
            for (size_t s = 0; s < n; ++s) {
                const auto mask = static_cast<uint32_t>(
                    _mm256_movemask_epi8(_mm256_cmpeq_epi16(h_store[s].v, best_vec)));
                if (mask == 0) continue;
                const int lane = __builtin_ctz(mask) / 2;
                const int p = lane * seg + static_cast<int>(s);
                if (p >= best.q_end) continue;
                best.q_end = p;
                if constexpr (kStarts) {
                    const auto lane_at = [lane](const __m256i& v) {
                        alignas(32) std::array<uint16_t, kLanes> tmp;
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp.data()), v);
                        return static_cast<int>(tmp[static_cast<size_t>(lane)]);
                    };
                    best.q_beg = lane_at(ws.hq_store[s].v);
                    best.t_beg = lane_at(ws.ht_store[s].v);
                }
            }
        }
        std::swap(ws.h_load, ws.h_store);
        if constexpr (kStarts) {
            std::swap(ws.hq_load, ws.hq_store);
            std::swap(ws.ht_load, ws.ht_store);
        }
    }
    best.score = best_biased - std::numeric_limits<int16_t>::min();
    return best;
}

#else  // scalar fallback with the same recurrence and tie rules

struct StripedProfile {
    const QueryProfile* prof = nullptr;
    void build(const QueryProfile& p) { prof = &p; }
};

struct SwWorkspace {
    struct Cell { int score = 0, q = 0, t = 0; };
    std::vector<Cell> h, e;
};

template <bool kStarts>
LocalAlignment sw_striped(const StripedProfile& sp, const uint8_t* target, int tlen,
                          SwWorkspace& ws) {
    using Cell = SwWorkspace::Cell;
    LocalAlignment best;
    const QueryProfile& prof = *sp.prof;
    const int len = std::min(prof.len, kMaxSeqLen);
    ws.h.assign(static_cast<size_t>(len), Cell{});
    ws.e.assign(static_cast<size_t>(len), Cell{});
    const auto gap = [](const Cell& open, int go, const Cell& ext, int ge) {
        Cell c = ext.score > std::max(0, open.score - go) ? ext : Cell{open.score - go, open.q, open.t};
        c.score = std::max(0, c.score - ge);
        return c;
    };
    for (int j = 0; j < std::min(tlen, kMaxSeqLen); ++j) {
        const int row = kRowOf[target[j]];
        Cell diag, h_prev, f;
        for (int p = 0; p < len; ++p) {
            const size_t at = static_cast<size_t>(p);
            const int go = prof.gap_open[at], ge = prof.gap_ext[at];
            f = p == 0 ? Cell{} : gap(h_prev, go, f, ge);
            Cell h = diag.score == 0 ? Cell{0, p, j} : diag;
            h.score = std::max(0, h.score + cell_score(prof.pssm_row(p), row));
            if (ws.e[at].score > h.score) h = ws.e[at];
            if (f.score > h.score) h = f;
            ws.e[at] = gap(h, go, ws.e[at], ge);
            diag = ws.h[at];
            ws.h[at] = h_prev = h;
            if (h.score > best.score) best = {h.score, h.q, p, h.t, j};
        }
    }
    return best;
}

#endif

// ---------------------------------------------------------------- Forward

// GCC/Clang vector extension: compiles to AVX2 when available and to narrower code otherwise.
constexpr int kFloatLanes = 8;
typedef float FloatVec __attribute__((vector_size(32)));
typedef int32_t IntVec __attribute__((vector_size(32)));

// Flush subnormals to zero inside Forward; restore the caller's mode on exit.
class FlushSubnormals {
public:
#ifdef __SSE2__
    FlushSubnormals() : saved_(_mm_getcsr()) { _mm_setcsr(saved_ | 0x8040u); }
    ~FlushSubnormals() { _mm_setcsr(saved_); }
#else
    FlushSubnormals() = default;
#endif
    FlushSubnormals(const FlushSubnormals&) = delete;
    FlushSubnormals& operator=(const FlushSubnormals&) = delete;

private:
#ifdef __SSE2__
    unsigned saved_;
#endif
};

// Local Forward over a normalized match/insert/delete model. Emission odds are
// exp(lambda_u * score), which average to 1 under the background, and the transitions out of a
// state sum to at most 1. Both are needed for a null score that grows with log(m * n) only:
// exponentiated Smith-Waterman gap costs give a total path weight above 1 per column, and the
// score of unrelated sequences then grows linearly with their length.
struct ForwardProfile {
    size_t blocks = 0;
    int len = 0;
    SimdVec<FloatVec> odds;       // [kRows][blocks]
    SimdVec<FloatVec> stay;       // match -> match
    SimdVec<FloatVec> open, ext;  // match -> gap (including the later return), gap -> gap
    // Products of 2 and 4 consecutive extension factors, and from the block start.
    SimdVec<FloatVec> ext2, ext4, ext_cum;
    SimdVec<FloatVec> match, insert, sum_old, sum_new;

    void build(const QueryProfile& prof) {
        const double lambda = prof.lambda_u;
        len = std::min(prof.len, kMaxSeqLen);
        blocks = static_cast<size_t>((len + kFloatLanes - 1) / kFloatLanes);
        std::array<float, 256> exp_of;
        for (int s = -128; s < 128; ++s) {
            exp_of[static_cast<size_t>(s + 128)] = static_cast<float>(std::exp(lambda * s));
        }
        odds.assign(blocks * kRows, FloatVec{});
        for (auto* v : {&stay, &open, &ext, &ext2, &ext4, &ext_cum}) v->assign(blocks, FloatVec{});
        for (int p = 0; p < len; ++p) {
            const size_t b = static_cast<size_t>(p / kFloatLanes);
            const int l = p % kFloatLanes;
            const size_t at = static_cast<size_t>(p);
            for (int r = 0; r < kRows; ++r) {
                odds[static_cast<size_t>(r) * blocks + b][l] =
                    exp_of[static_cast<size_t>(cell_score(prof.pssm_row(p), r) + 128)];
            }
            const double open_p = std::min(
                0.25, kFwdOpen * std::exp(-lambda * (prof.gap_open[at] - DEFAULT_GAP_OPEN)));
            const double extend_p =
                std::pow(kFwdExtend, static_cast<double>(prof.gap_ext[at]) / DEFAULT_GAP_EXT);
            stay[b][l] = static_cast<float>((1.0 - 2.0 * open_p) * (1.0 - kFwdExit));
            open[b][l] = static_cast<float>(open_p * (1.0 - extend_p));
            ext[b][l] = static_cast<float>(extend_p);
        }
        for (size_t b = 0; b < blocks; ++b) {
            float cum = 1.0f;
            for (int l = 0; l < kFloatLanes; ++l) {
                cum *= ext[b][l];
                ext_cum[b][l] = cum;
                if (l >= 1) ext2[b][l] = ext[b][l] * ext[b][l - 1];
            }
            for (int l = 3; l < kFloatLanes; ++l) ext4[b][l] = ext2[b][l] * ext2[b][l - 2];
        }
    }

    // log of the summed odds of all local alignments. A target may hold several domains:
    // each further domain costs `relocate`, the odds of one specific new start cell.
    double score(const uint8_t* target, int tlen, float relocate) {
        tlen = std::min(tlen, kMaxSeqLen);
        constexpr float kBig = 1e15f, kShrink = 1e-15f;
        const FlushSubnormals mode;
        const FloatVec zero{};
        match.assign(blocks, zero);
        insert.assign(blocks, zero);
        sum_old.assign(blocks + 1, zero);  // index 0 is a zero guard block
        sum_new.assign(blocks + 1, zero);

        float unit = 1.0f, done = 0.0f;
        double log_scale = 0.0;
        for (int j = 0; j < tlen; ++j) {
            const FloatVec* emit = odds.data() + static_cast<size_t>(kRowOf[target[j]]) * blocks;
            const FloatVec begin = zero + (unit + relocate * done);
            const FloatVec* old_sum = sum_old.data() + 1;
            FloatVec* new_sum = sum_new.data() + 1;
            FloatVec m_prev = zero, col = zero, carry = zero;
            for (size_t b = 0; b < blocks; ++b) {
                const FloatVec diag =
                    __builtin_shuffle(old_sum[static_cast<ptrdiff_t>(b) - 1], old_sum[b],
                                      IntVec{7, 8, 9, 10, 11, 12, 13, 14});
                const FloatVec m = emit[b] * (begin + diag);
                const FloatVec ins = open[b] * match[b] + ext[b] * insert[b];
                // Deletions: linear recurrence d[p] = open[p] * m[p-1] + ext[p] * d[p-1].
                FloatVec d = open[b] * __builtin_shuffle(m_prev, m, IntVec{7, 8, 9, 10, 11, 12, 13, 14});
                d += ext[b] * __builtin_shuffle(zero, d, IntVec{0, 8, 9, 10, 11, 12, 13, 14});
                d += ext2[b] * __builtin_shuffle(zero, d, IntVec{0, 0, 8, 9, 10, 11, 12, 13});
                d += ext4[b] * __builtin_shuffle(zero, d, IntVec{0, 0, 0, 0, 8, 9, 10, 11});
                d += ext_cum[b] * carry;
                carry = __builtin_shuffle(d, IntVec{7, 7, 7, 7, 7, 7, 7, 7});
                match[b] = m;
                insert[b] = ins;
                new_sum[b] = stay[b] * m + ins + d;
                col += m;
                m_prev = m;
            }
            float col_sum = 0.0f;
            for (int l = 0; l < kFloatLanes; ++l) col_sum += col[l];
            done += col_sum;
            if (done > kBig) {
                for (size_t b = 0; b < blocks; ++b) {
                    match[b] *= kShrink;
                    insert[b] *= kShrink;
                    new_sum[b] *= kShrink;
                }
                done *= kShrink;
                unit *= kShrink;
                log_scale -= std::log(static_cast<double>(kShrink));
            }
            std::swap(sum_old, sum_new);
        }
        return done > 0.0f ? std::log(static_cast<double>(done)) + log_scale
                           : -std::numeric_limits<double>::infinity();
    }
};

// ---------------------------------------------------------------- composition statistics

struct CbsResult {
    double adjusted = 0.0;      // Smith-Waterman score after correction
    double lambda_ratio = 1.0;  // local over profile lambda, at most 1; 0 when no local lambda exists
    double null2_nats = 0.0;    // null-2 bias of the aligned region
};

// Score after removing the part explained by amino-acid composition shared between the aligned
// query columns and the aligned target residues. The adjusted score uses the smaller of two estimates:
//   1. lambda rescaling: solve for lambda under the aligned target composition (Yu & Altschul);
//   2. null-2 odds: log-odds of the target residues under the mean query-column distribution.
CbsResult composition_adjusted_score(const QueryProfile& prof, const uint8_t* target,
                                     const LocalAlignment& aln) {
    const double raw = aln.score;
    std::array<double, AA_ALPHA> counts{};
    double n_res = 0.0;
    for (int j = aln.t_beg; j <= aln.t_end; ++j) {
        const uint8_t b = target[j];
        if (b >= AA_ALPHA) continue;  // masked or unknown
        counts[b] += 1.0;
        n_res += 1.0;
    }
    std::array<double, AA_ALPHA> comp{};
    for (size_t a = 0; a < AA_ALPHA; ++a) {
        comp[a] = (counts[a] + kCompPseudo * BG_FREQ[a]) / (n_res + kCompPseudo);
    }

    std::array<double, 256> mass{};
    std::array<double, AA_ALPHA> q_comp{};
    double mean_target = 0.0, mean_bg = 0.0;
    int n_cols = 0;
    for (int p = aln.q_beg; p <= aln.q_end; ++p) {
        if (prof.seq[static_cast<size_t>(p)] & MASK_BIT) continue;
        ++n_cols;
        const int8_t* row = prof.pssm_row(p);
        const float* freq = prof.freq_row(p);
        for (size_t a = 0; a < AA_ALPHA; ++a) {
            mass[static_cast<size_t>(row[a] + 128)] += comp[a];
            mean_target += comp[a] * row[a];
            mean_bg += BG_FREQ[a] * row[a];
            q_comp[a] += freq[a];
        }
    }
    if (n_cols == 0) return {raw, 1.0, 0.0};
    for (double& m : mass) m /= n_cols;

    const double ratio = std::min(1.0, solve_lambda(mass) / prof.lambda_u);
    const double by_lambda = ratio > 0.0 ? raw * ratio : raw - std::max(0.0, mean_target - mean_bg);

    double null2 = 0.0;
    for (size_t a = 0; a < AA_ALPHA; ++a) {
        if (counts[a] > 0.0) null2 += counts[a] * std::log(std::max(q_comp[a] / n_cols, 1e-6) / BG_FREQ[a]);
    }
    null2 = std::max(0.0, null2 - kNull2Threshold);
    const double by_null2 = raw - null2 / prof.lambda_u;
    return {std::clamp(std::min(by_lambda, by_null2), 0.0, raw), ratio, null2};
}

// Forward log-odds after the same correction: scaled by the lambda ratio and charged the full
// Smith-Waterman bias. Forward sums over the copies of a repeat, but both corrections describe one
// copy. When bias explains much of the score, further copies are no evidence, so Forward may not
// exceed the corrected Smith-Waterman score.
double composition_adjusted_forward(double z, double lambda_u, double raw, const CbsResult& cbs) {
    const double by_sub = z - std::max(lambda_u * (raw - cbs.adjusted), cbs.null2_nats);
    const double by_ratio = cbs.lambda_ratio > 0.0 ? z * cbs.lambda_ratio : by_sub;
    const double cap = cbs.lambda_ratio < kFwdMultiRatio ? lambda_u * cbs.adjusted : z;
    return std::max(0.0, std::min({by_sub, by_ratio, cap}));
}

// ---------------------------------------------------------------- traceback

// Exact global alignment inside the box of a local alignment, projected onto query columns.
// Ends that do not out-score trim_tax per column are trimmed, so that weak extensions into
// unrelated flanking domains never reach the profile. Returns false for oversized boxes.
bool trace_alignment(const QueryProfile& prof, const uint8_t* target, const LocalAlignment& aln,
                     double trim_tax, ProfileAlign& out) {
    constexpr int kNegInf = std::numeric_limits<int>::min() / 2;
    enum : uint8_t { FROM_DIAG = 0, FROM_INS = 1, FROM_DEL = 2, SRC = 3, INS_EXT = 4, DEL_EXT = 8 };
    const int nq = aln.q_end - aln.q_beg + 1;
    const int nt = aln.t_end - aln.t_beg + 1;
    const size_t cols = static_cast<size_t>(nq);
    if (cols * static_cast<size_t>(nt) > kMaxTraceCells) return false;

    static thread_local std::vector<uint8_t> flags;
    static thread_local std::vector<int> h, e;
    flags.resize(cols * static_cast<size_t>(nt));
    h.assign(cols, kNegInf);
    e.assign(cols, kNegInf);
    for (int j = 0; j < nt; ++j) {
        const int row = kRowOf[target[aln.t_beg + j]];
        uint8_t* flag = flags.data() + static_cast<size_t>(j) * cols;
        int diag = j == 0 ? 0 : kNegInf, h_prev = kNegInf, f = kNegInf;
        for (int i = 0; i < nq; ++i) {
            const size_t at = static_cast<size_t>(i);
            const size_t p = static_cast<size_t>(aln.q_beg + i);
            const int go = prof.gap_open[p], ge = prof.gap_ext[p];
            uint8_t fl = 0;
            // f was opened or extended into this column by the previous iteration's values.
            const int f_open = h_prev - go;
            if (f > f_open) fl |= DEL_EXT;
            f = std::max(std::max(f, f_open) - ge, kNegInf);
            int best = diag + cell_score(prof.pssm_row(static_cast<int>(p)), row);
            if (e[at] > best) { best = e[at]; fl |= FROM_INS; }
            if (f > best) { best = f; fl = static_cast<uint8_t>((fl & ~SRC) | FROM_DEL); }
            diag = h[at];
            h[at] = h_prev = std::max(best, kNegInf);
            // Insertion state consumed by the next target residue.
            const int e_open = best - go;
            if (e[at] > e_open) fl |= INS_EXT;
            e[at] = std::max(std::max(e[at], e_open) - ge, kNegInf);
            flag[at] = fl;
        }
    }

    const size_t len = static_cast<size_t>(prof.len);
    out.aligned_t.assign(len, AA_OUTSIDE);
    out.ins_after.assign(len, 0);
    static thread_local std::vector<int> gain;  // score contributed per query column
    gain.assign(cols, 0);
    const auto flag_at = [&](int i, int j) {
        return flags[static_cast<size_t>(j) * cols + static_cast<size_t>(i)];
    };
    int i = nq - 1, j = nt - 1;
    while (i >= 0 && j >= 0) {
        const uint8_t src = flag_at(i, j) & SRC;
        if (src == FROM_DIAG) {
            const size_t p = static_cast<size_t>(aln.q_beg + i);
            const uint8_t b = target[aln.t_beg + j];
            out.aligned_t[p] = b < AA_ALPHA ? b : AA_X;
            gain[static_cast<size_t>(i)] += cell_score(prof.pssm_row(static_cast<int>(p)), kRowOf[b]);
            --i;
            --j;
        } else if (src == FROM_INS) {
            const size_t p = static_cast<size_t>(aln.q_beg + i);
            bool extend = true;
            while (extend) {
                --j;
                extend = (flag_at(i, j) & INS_EXT) != 0;
                out.ins_after[p] = static_cast<uint8_t>(std::min(255, out.ins_after[p] + 1));
                gain[static_cast<size_t>(i)] -= prof.gap_ext[p];
            }
            gain[static_cast<size_t>(i)] -= prof.gap_open[p];
        } else {
            bool extend = true;
            while (extend) {
                const size_t p = static_cast<size_t>(aln.q_beg + i);
                extend = (flag_at(i, j) & DEL_EXT) != 0;
                out.aligned_t[p] = AA_GAP;
                gain[static_cast<size_t>(i)] -= prof.gap_ext[p] + (extend ? 0 : prof.gap_open[p]);
                --i;
            }
        }
    }

    // Best-scoring sub-interval after charging every column trim_tax.
    double run = 0.0, best = 0.0;
    int run_beg = 0, beg = 0, end = -1;
    for (int k = 0; k < nq; ++k) {
        if (run <= 0.0) { run = 0.0; run_beg = k; }
        run += gain[static_cast<size_t>(k)] - trim_tax;
        if (run > best) { best = run; beg = run_beg; end = k; }
    }
    if (end < beg) return false;
    for (int k = 0; k < nq; ++k) {
        if (k >= beg && k <= end) continue;
        out.aligned_t[static_cast<size_t>(aln.q_beg + k)] = AA_OUTSIDE;
        out.ins_after[static_cast<size_t>(aln.q_beg + k)] = 0;
    }
    out.ins_after[static_cast<size_t>(aln.q_beg + end)] = 0;
    out.q_beg = static_cast<uint16_t>(aln.q_beg + beg);
    out.q_end = static_cast<uint16_t>(aln.q_beg + end);
    return true;
}

}  // namespace

// ---------------------------------------------------------------- kernels exposed to the tests

namespace detail {

LocalAlignment sw_profile_avx2(const QueryProfile& prof, const uint8_t* target, int tlen,
                               bool with_starts) {
    StripedProfile sp;
    SwWorkspace ws;
    sp.build(prof);
    return with_starts ? sw_striped<true>(sp, target, tlen, ws)
                       : sw_striped<false>(sp, target, tlen, ws);
}

double forward_log_odds(const QueryProfile& prof, const uint8_t* target, int tlen,
                        float relocate) {
    ForwardProfile fp;
    fp.build(prof);
    return fp.score(target, tlen, relocate);
}

}  // namespace detail

// ---------------------------------------------------------------- public interface

void calibrate_profile_stats(QueryProfile& prof) {
    std::array<double, 256> mass{};
    int n_cols = 0;
    for (int p = 0; p < prof.len; ++p) {
        if (prof.seq[static_cast<size_t>(p)] & MASK_BIT) continue;
        ++n_cols;
        const int8_t* row = prof.pssm_row(p);
        for (size_t a = 0; a < AA_ALPHA; ++a) mass[static_cast<size_t>(row[a] + 128)] += BG_FREQ[a];
    }
    constexpr double kRatio = B62_LAMBDA_GAPPED / B62_LAMBDA_UNGAPPED;
    double lambda = B62_LAMBDA_UNGAPPED / PSSM_SCALE;
    if (n_cols > 0) {
        for (double& m : mass) m /= n_cols;
        lambda = solve_lambda(mass);
    }
    prof.lambda_g = std::clamp(lambda * kRatio, 0.05, 0.35);
    prof.lambda_u = prof.lambda_g / kRatio;
    prof.k_g = B62_K_GAPPED;
}

QueryProfile init_blosum_profile(const QuerySeq& q) {
    // Conditional residue distributions implied by BLOSUM62; the X row is the background.
    static const auto kConditional = [] {
        std::array<std::array<float, AA_ALPHA>, 21> cond{};
        for (size_t a = 0; a <= AA_X; ++a) {
            double total = 0.0;
            std::array<double, AA_ALPHA> v{};
            for (size_t b = 0; b < AA_ALPHA; ++b) {
                v[b] = BG_FREQ[b] * (a == AA_X ? 1.0 : std::exp(B62_LAMBDA_UNGAPPED * BLOSUM62[a][b]));
                total += v[b];
            }
            for (size_t b = 0; b < AA_ALPHA; ++b) cond[a][b] = static_cast<float>(v[b] / total);
        }
        return cond;
    }();

    QueryProfile prof;
    const size_t len = q.seq.size();
    prof.q_id = q.id;
    prof.len = static_cast<int>(len);
    prof.seq = q.seq;
    prof.pssm.resize(len * 21);
    prof.freq.resize(len * AA_ALPHA);
    prof.gap_open.assign(len, static_cast<int8_t>(DEFAULT_GAP_OPEN));
    prof.gap_ext.assign(len, static_cast<int8_t>(DEFAULT_GAP_EXT));
    prof.neff.assign(len, 1.0f);
    int unmasked = 0;
    for (size_t p = 0; p < len; ++p) {
        const size_t aa = std::min<size_t>(q.seq[p] & AA_CODE_MASK, AA_X);
        const bool masked = (q.seq[p] & MASK_BIT) != 0;
        unmasked += !masked;
        for (size_t a = 0; a <= AA_X; ++a) {
            const int s = BLOSUM62[aa][a] * PSSM_SCALE;
            // Masked query columns keep half of their positive score.
            prof.pssm[p * 21 + a] = static_cast<int8_t>(masked && s > 0 ? s / 2 : s);
        }
        std::copy(kConditional[aa].begin(), kConditional[aa].end(),
                  prof.freq.begin() + static_cast<ptrdiff_t>(p * AA_ALPHA));
    }
    prof.eff_len = q.eff_len > 0 ? q.eff_len : unmasked;
    calibrate_profile_stats(prof);
    return prof;
}

void score_chunk_candidates(const QueryProfile& prof,
                            [[maybe_unused]] const QuerySeq& qseq,
                            const TargetChunk& chunk,
                            const std::vector<Candidate>& cands,
                            const DbStats& db_stats,
                            bool use_forward_rescore,
                            bool collect_alignments,
                            double e_include,
                            double e_report,
                            std::vector<Hit>& hits_out,
                            std::vector<ProfileAlign>& aligns_out) {
    hits_out.clear();
    aligns_out.clear();
    if (cands.empty() || prof.len == 0) return;

    static thread_local StripedProfile striped;
    static thread_local SwWorkspace ws;
    static thread_local ForwardProfile forward;
    striped.build(prof);

    const double space = std::max(1.0, static_cast<double>(prof.eff_len)) *
                         std::max(1.0, static_cast<double>(db_stats.total_res));
    const auto to_bits = [](double nats, double k) { return std::max(0.0, (nats - std::log(k)) / LN2); };
    const auto to_evalue = [space](double bits) {
        return std::clamp(space * std::exp(-LN2 * bits), 1e-300, 1e30);
    };
    // Every bit score is relative to a target of average length: a long target offers more places
    // for a chance alignment. E-values then follow n_seqs * K * m * tlen * exp(-lambda * S).
    const double avg_tlen = std::max(1.0, static_cast<double>(db_stats.total_res) /
                                              std::max(1.0, static_cast<double>(db_stats.n_seqs)));
    const auto length_adjusted = [avg_tlen](double bits, int tlen) {
        return std::max(0.0, bits - std::log2(std::max(1.0, static_cast<double>(tlen)) / avg_tlen));
    };
    const double trim_tax = db_stats.n_seqs <= kSmallDbSeqs ? kTrimTaxSmall : kTrimTaxLarge;

    struct Scored {
        uint32_t local_id = 0;
        LocalAlignment aln;
        CbsResult cbs;
        double bits = 0.0;
        double evalue = 0.0;
    };
    const auto ranks_before = [](const Scored& a, const Scored& b) {
        if (a.evalue != b.evalue) return a.evalue < b.evalue;
        if (a.bits != b.bits) return a.bits > b.bits;
        return a.local_id < b.local_id;
    };

    // Composition adjustment only lowers a score, so the raw E-value is a safe filter as long as
    // it uses the same length adjustment, which raises the score of a short target. Start cells
    // and composition statistics are computed for the best raw scores only.
    const double e_pass = use_forward_rescore ? e_report * kForwardSlack : e_report;
    struct RawScore { int score; uint32_t local_id; };
    std::vector<RawScore> passed;
    for (const Candidate& c : cands) {
        const int tlen = chunk.seq_len(c.local_t_id);
        const int raw = sw_striped<false>(striped, chunk.seq_ptr(c.local_t_id), tlen, ws).score;
        if (raw == 0 || to_evalue(length_adjusted(to_bits(prof.lambda_g * raw, prof.k_g), tlen)) > e_pass) continue;
        passed.push_back({raw, c.local_t_id});
    }
    if (passed.size() > kMaxAdjusted) {
        std::nth_element(passed.begin(), passed.begin() + kMaxAdjusted, passed.end(),
                         [](const RawScore& a, const RawScore& b) {
                             return a.score != b.score ? a.score > b.score : a.local_id < b.local_id;
                         });
        passed.resize(kMaxAdjusted);
    }
    std::vector<Scored> scored;
    for (const RawScore& r : passed) {
        const uint8_t* target = chunk.seq_ptr(r.local_id);
        const int tlen = chunk.seq_len(r.local_id);
        Scored s;
        s.local_id = r.local_id;
        s.aln = sw_striped<true>(striped, target, tlen, ws);
        s.cbs = composition_adjusted_score(prof, target, s.aln);
        s.bits = length_adjusted(to_bits(prof.lambda_g * s.cbs.adjusted, prof.k_g), tlen);
        s.evalue = to_evalue(s.bits);
        if (s.evalue <= e_pass) scored.push_back(s);
    }
    std::sort(scored.begin(), scored.end(), ranks_before);

    if (use_forward_rescore && !scored.empty()) {
        forward.build(prof);
        const size_t budget = cands.size() <= kSmallCandidates ? std::max(kMinForward, cands.size() / 3) : kMaxForward;
        const size_t n = std::min(scored.size(), budget);
        for (size_t i = 0; i < n; ++i) {
            Scored& s = scored[i];
            const int tlen = chunk.seq_len(s.local_id);
            const auto relocate = static_cast<float>(std::exp(-kFwdRelocate) / (static_cast<double>(prof.len) * tlen));
            const double z = forward.score(chunk.seq_ptr(s.local_id), tlen, relocate);
            const double z_adj = composition_adjusted_forward(z, prof.lambda_u, s.aln.score, s.cbs);
            // Both terms carry the length adjustment, so hits with and without a Forward score compare.
            s.bits = kFwdBlend * length_adjusted(to_bits(z_adj, kFwdK), tlen) + (1.0 - kFwdBlend) * s.bits;
            s.evalue = to_evalue(s.bits);
        }
        std::sort(scored.begin(), scored.end(), ranks_before);
    }

    for (const Scored& s : scored) {
        if (s.evalue > e_report) break;
        Hit hit;
        hit.t_global_id = chunk.start_global_id + s.local_id;
        hit.target_name = chunk.names[s.local_id];
        hit.evalue = s.evalue;
        hit.bitscore = s.bits;
        hit.raw_score = static_cast<float>(s.aln.score);
        hit.cbs_adj = static_cast<float>(prof.lambda_g * (s.aln.score - s.cbs.adjusted) / LN2);
        hit.q_beg = static_cast<uint16_t>(s.aln.q_beg);
        hit.q_end = static_cast<uint16_t>(s.aln.q_end);
        hit.t_beg = static_cast<uint16_t>(s.aln.t_beg);
        hit.t_end = static_cast<uint16_t>(s.aln.t_end);
        if (collect_alignments && s.evalue <= e_include) {
            ProfileAlign align;
            if (trace_alignment(prof, chunk.seq_ptr(s.local_id), s.aln, trim_tax, align)) {
                align.t_global_id = hit.t_global_id;
                align.evalue = hit.evalue;
                align.bitscore = hit.bitscore;
                align.cbs_adj = hit.cbs_adj;
                aligns_out.push_back(std::move(align));
            }
        }
        hits_out.push_back(std::move(hit));
    }
}

}  // namespace crestsearch
