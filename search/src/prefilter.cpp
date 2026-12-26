#include "common.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <omp.h>
#include <stdexcept>
#include <utility>

namespace crestsearch {
namespace {

constexpr unsigned distance_limit = 56;
constexpr int padding = 32;
constexpr uint32_t strong = 1u << 31;
// A, RK, N, D, C, QE, G, H, IV, LM, FY, P, ST, W.
constexpr uint8_t group[AA_ALPHA] = {0,1,2,3,4,5,5,6,7,8,9,1,9,10,11,12,12,13,10,8};

struct Choice {
    int score;
    unsigned letter;
};

template<int Span>
constexpr int alphabet = Span == 3 ? AA_ALPHA : 14;

// Use a contiguous seed when a query cannot fit the spaced pattern.
template<int Span>
constexpr auto pattern = std::array{0, 1, 2};
template<>
constexpr auto pattern<5> = std::array{0, 1, 2, 3, 4};
template<>
constexpr auto pattern<7> = std::array{0, 1, 2, 4, 6};

template<int Span>
uint32_t seed_code(const uint8_t* seq) {
    uint32_t code = 0;
    for (int pos : pattern<Span>)
        code = code * alphabet<Span> + (Span == 3 ? seq[pos] : group[seq[pos]]);
    return code;
}

template<int Span>
constexpr int weight = pattern<Span>.size();

template<int Span>
using Column = std::array<Choice, alphabet<Span>>;

template<int Span>
Column<Span> column(const int8_t* scores) {
    Column<Span> result;
    for (int a = 0; a < alphabet<Span>; ++a) result[a] = {INT8_MIN, unsigned(a)};
    for (int a = 0; a < AA_ALPHA; ++a) {
        int symbol = Span == 3 ? a : group[a];
        result[symbol].score = std::max(result[symbol].score, int(scores[a]));
    }
    std::sort(result.begin(), result.end(), [](Choice a, Choice b) {
        return a.score != b.score ? a.score > b.score : a.letter < b.letter;
    });
    return result;
}

struct Word {
    int score;
    uint32_t code;
    bool operator<(const Word& other) const {
        return score != other.score ? score > other.score : code < other.code;
    }
};

// Search columns in descending order. Once the heap is full, its weakest
// score tightens the suffix bound. Equal-score ties follow traversal order.
template<int Span>
struct Neighborhood {
    Word words[Span == 3 ? 80 : 50];
    int suffix[weight<Span> + 1]{};
    int capacity, floor, count;

    template<int I = 0>
    void enumerate(const Column<Span>* cols, unsigned prefix = 0, int sum = 0) {
        for (auto [score, letter] : cols[pattern<Span>[I]]) {
            int s = sum + score;
            if (s + suffix[I + 1] < floor) break;
            unsigned code = prefix * alphabet<Span> + letter;
            if constexpr (I + 1 < weight<Span>) {
                enumerate<I + 1>(cols, code, s);
            } else {
                if (count < capacity) {
                    words[count++] = {s, code};
                    if (count < capacity) continue;
                    std::make_heap(words, words + capacity);
                } else {
                    std::pop_heap(words, words + capacity);
                    words[capacity - 1] = {s, code};
                    std::push_heap(words, words + capacity);
                }
                floor = words[0].score + 1;
            }
        }
    }
};

struct Seed {
    uint32_t key;
    uint32_t position;
};

template<int Span>
void make_seeds(const QueryProfile& prof, uint32_t base, const PrefilterOptions& opts,
                std::vector<Seed>& dest) {
    const int iteration = opts.iteration;
    const int single = (Span == 3 ? 19 : 30) * PSSM_SCALE;
    Neighborhood<Span> neighbors;
    int floor;
    if constexpr (Span == 3) {
        floor = iteration || prof.len < 90 ? 10 : 11;
        neighbors.capacity = 80;
    } else if (opts.compact_index) {
        floor = iteration == 0 ? 17 : (iteration == 1 ? 16 : 15);
        neighbors.capacity = iteration == 0 ? 32 : 40;
    } else {
        floor = iteration ? 14 : 15;
        neighbors.capacity = iteration ? 50 : 42;
    }
    dest.reserve(size_t(prof.len) * (Span == 3 ? 24 : neighbors.capacity));
    std::vector<Column<Span>> columns(prof.len);
    int valid = 0;
    for (int i = 0; i < prof.len; ++i) {
        if (prof.seq[i] >= AA_X) {
            valid = 0;
            continue;
        }
        columns[i] = column<Span>(prof.pssm_row(i));
        if (++valid < Span) continue;
        int pos = i + 1 - Span;
        auto cols = columns.data() + pos;
        for (int n = weight<Span> - 1; n >= 0; --n)
            neighbors.suffix[n] = neighbors.suffix[n + 1] + cols[pattern<Span>[n]][0].score;
        neighbors.floor = floor * PSSM_SCALE;
        neighbors.count = 0;
        neighbors.enumerate(cols);
        for (int j = 0; j < neighbors.count; ++j) {
            auto [score, code] = neighbors.words[j];
            uint32_t tag = score >= single || prof.len < 60 ? strong : 0;
            dest.push_back({code, (base + pos) | tag});
        }
    }
}

struct Site {
    uint32_t q;
    int pos;
};

// Leave distance_limit unused slots between queries. For a seed at (i,j),
// (base + i - j) indexes the diagonal. Within the double-hit window no
// two queries can collide, even when the circular table wraps.
struct Block {
    int span;
    std::vector<uint32_t> queries;
    std::vector<Site> sites;
    std::vector<uint8_t> letters;
    std::vector<uint32_t> offsets, entries;

    template<int Span>
    void build(const std::vector<QueryProfile>& profiles, const PrefilterOptions& opts) {
        span = Span;
        const uint32_t count = queries.size();
        std::vector<uint32_t> base(count);
        size_t size = 0;
        for (uint32_t q = 0; q < count; ++q) {
            base[q] = size;
            size += profiles[queries[q]].len + distance_limit;
        }
        if (size >= strong) throw std::length_error("Query block too large");
        sites.resize(size);
        letters.assign(size + 2 * padding, AA_OUTSIDE);
        std::vector<std::vector<Seed>> seeds(count);
        #pragma omp parallel for num_threads(opts.threads) schedule(dynamic, 4)
        for (uint32_t q = 0; q < count; ++q) {
            const auto& prof = profiles[queries[q]];
            for (int i = 0; i < prof.len; ++i) {
                sites[base[q] + i] = {q, i};
                if (prof.seq[i] < AA_X) letters[base[q] + padding + i] = prof.seq[i];
            }
            make_seeds<Span>(prof, base[q], opts, seeds[q]);
        }
        constexpr unsigned buckets = Span == 3 ? 8000 : 537824;
        offsets.resize(buckets + 1);
        uint64_t total = 0;
        for (const auto& list : seeds) total += list.size();
        if (total > UINT32_MAX) throw std::length_error("Too many index entries");
        for (const auto& list : seeds)
            for (auto seed : list) ++offsets[seed.key + 1];
        for (unsigned i = 1; i <= buckets; ++i) offsets[i] += offsets[i - 1];
        auto cursor = offsets;
        entries.resize(total);
        for (const auto& list : seeds)
            for (auto seed : list) entries[cursor[seed.key]++] = seed.position;
    }
};

uint32_t match_mask(const uint8_t* query, const uint8_t* target) {
#ifdef __AVX2__
    auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query));
    auto t = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(target));
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, t));
#else
    unsigned matches = 0;
    for (int i = 0; i < 32; ++i) matches |= unsigned(query[i] == target[i]) << i;
    return matches;
#endif
}

// Distinct query and target padding prevents matches beyond either end.
// A 64-residue window gives distant matches more chances to support a
// spaced word. Count exact matches, including those within the reduced word.
template<int Span>
bool supported(const uint8_t* query, const uint8_t* target) {
    if constexpr (Span == 7) {
        uint64_t lo = match_mask(query - 28, target - 28);
        uint64_t hi = match_mask(query + 4, target + 4);
        return std::popcount(lo | (hi << 32)) >= 13;
    }
    constexpr unsigned word = [] {
        unsigned bits = 0;
        for (int pos : pattern<Span>) bits |= 1u << (pos + 14);
        return bits;
    }();
    unsigned matches = match_mask(query - 14, target - 14);
    return std::popcount(matches & ~word) >= (Span == 3 ? 7 : 6);
}

}  // namespace

namespace detail {

// Anchor the HSP on the complete seed (including the skipped positions).
// Return the score and the last seed start covered by the right extension.
std::pair<int, int> ungapped(const QueryProfile& prof, const uint8_t* target, int len,
                             int pos, int j, int span) {
    constexpr int xdrop = 16 * PSSM_SCALE;
    const int limit = std::min(prof.len - pos, len - j);
    const auto* seed = prof.pssm_row(pos);
    auto* row = seed;
    const auto* t = target + j;
    int cur = 0;
    for (int i = 0; i < span; ++i, row += 21)
        cur += row[t[i]];
    int right = cur, end = span;
    while (end < limit) {
        cur += row[t[end++]];
        row += 21;
        if (cur < right - xdrop) break;
        right = std::max(right, cur);
    }
    cur = 0;
    int left = 0;
    row = seed;
    for (int i = 1, n = std::min(pos, j); i <= n; ++i) {
        row -= 21;
        cur += row[t[-i]];
        if (cur < left - xdrop) break;
        left = std::max(left, cur);
    }
    return {left + right, j + end - span};
}

// A long match can be split by a short trough. Reconcile those segments
// once per strong pair, never on the path for ordinary word hits.
int refine_strong(const QueryProfile& p, const uint8_t* target, int len, int diag, int score) {
    if (score < 48 * PSSM_SCALE) return score;
    int q = std::max(0, -diag), t = std::max(0, diag);
    int run = 0, best = 0;
    for (int n = std::min(p.len - q, len - t); n > 0; --n, ++q, ++t) {
        run = std::max(0, run + p.pssm_row(q)[target[t]]);
        best = std::max(best, run);
    }
    return best;
}

}  // namespace detail
namespace {

bool better(const Candidate& a, const Candidate& b) {
    if (a.ungapped_score != b.ungapped_score) return a.ungapped_score > b.ungapped_score;
    return a.local_t_id < b.local_t_id;
}

using Lists = std::vector<std::vector<Candidate>>;

constexpr int msv_bias = 8;

int length_penalty(int len) {
    return std::lround(2.0 * std::log2(std::max(16, len)));
}

#ifdef __AVX2__
struct Stripe { __m256i v; };

int byte_max(__m256i v) {
    auto x = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 8));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 4));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 2));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 1));
    return _mm_extract_epi8(x, 0);
}
#else
struct Stripe { uint8_t v; };
#endif

struct MsvProfile {
    static constexpr int rows = AA_X + 1;
    static constexpr int lanes = sizeof(Stripe);
    int seg;
    std::vector<Stripe> table, dp;
    const Stripe* row[256]{};

    explicit MsvProfile(const QueryProfile& p)
        : seg(std::max(1, (p.len + lanes - 1) / lanes)), table(2 * rows * seg), dp(seg) {
        for (int a = 0; a < rows; ++a) {
            auto* plain = table.data() + a * seg;
            auto* masked = plain + rows * seg;
            row[a] = plain;
            row[a | MASK_BIT] = masked;
            for (int i = 0; i < p.len; ++i) {
                int s = p.pssm_row(i)[a];
                s = std::clamp((s + (s < 0 ? -1 : 1)) / PSSM_SCALE, -msv_bias, 20);
                const int stripe = i % seg, lane = i / seg;
                reinterpret_cast<uint8_t*>(&plain[stripe].v)[lane] = s + msv_bias;
                reinterpret_cast<uint8_t*>(&masked[stripe].v)[lane] = std::min(0, s) + msv_bias;
            }
        }
    }

    int score(const uint8_t* seq, int len, int jump_cost) {
        std::fill(dp.begin(), dp.end(), Stripe{});
        int best = 0;
#ifdef __AVX2__
        const auto bias = _mm256_set1_epi8(msv_bias);
        auto subtract = bias, vmax = bias;
        for (int j = 0; j < len; ++j) {
            const auto* scores = row[seq[j]];
            auto last = dp[seg - 1].v;
            auto diag = _mm256_alignr_epi8(last, _mm256_permute2x128_si256(last, last, 0x08), 15);
            auto cmax = _mm256_setzero_si256();
            // Store D - jump_base + bias, where jump_base = max(0, best - cost).
            // Subtracting bias plus the change in base with saturation computes
            // max(diagonal, new_base) - new_base. Even a +20 emission fits, so
            // bias never steals the last eight scores from the 0..255 range.
            #pragma GCC unroll 4
            for (int i = 0; i < seg; ++i) {
                auto value = _mm256_add_epi8(_mm256_subs_epu8(diag, subtract), scores[i].v);
                diag = dp[i].v;
                dp[i].v = value;
                cmax = _mm256_max_epu8(cmax, value);
            }
            subtract = bias;
            auto gain = _mm256_subs_epu8(cmax, vmax);
            if (_mm256_testz_si256(gain, gain)) continue;
            int old = best;
            best += byte_max(gain);
            if (best >= 255) return 255;
            if (best > jump_cost)
                subtract = _mm256_set1_epi8(msv_bias + best - std::max(jump_cost, old));
            vmax = _mm256_set1_epi8(msv_bias + std::min(jump_cost, best));
        }
#else
        for (int j = 0; j < len; ++j) {
            const auto* scores = row[seq[j]];
            int jump = std::max(0, best - jump_cost);
            for (int i = seg - 1; i >= 0; --i) {
                int diag = i ? dp[i - 1].v : 0;
                int value = std::max(diag, jump) + scores[i].v - msv_bias;
                if (value >= 255) return 255;
                dp[i].v = std::max(0, value);
                best = std::max(best, value);
            }
        }
#endif
        return best;
    }
};

void search_msv(const TargetChunk& chunk, const std::vector<QueryProfile>& profiles,
                const PrefilterOptions& opts, Lists& out) {
    std::vector<int> penalty(chunk.count);
    for (uint32_t t = 0; t < chunk.count; ++t)
        penalty[t] = length_penalty(chunk.seq_len(t));
    const size_t cap = std::min<uint32_t>(chunk.count, opts.max_cands_per_query);
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic, 1)
    for (uint32_t q = 0; q < profiles.size(); ++q) {
        MsvProfile msv(profiles[q]);
        const int query_penalty = length_penalty(profiles[q].len);
        std::vector<Candidate> candidates(chunk.count);
        for (uint32_t t = 0; t < chunk.count; ++t) {
            // Use 22 half-bits at 128 x 128 cells. Charge an extra bit
            // per doubling of the search space to avoid chaining noise.
            const int jump = 22 + std::max(0, query_penalty + penalty[t] - 28);
            int score = msv.score(chunk.seq_ptr(t), chunk.seq_len(t), jump);
            int rank = score == 255 ? 510 : 2 * score - penalty[t];
            candidates[t] = {q, t, int16_t(rank), 0};
        }
        if (cap < chunk.count)
            std::nth_element(candidates.begin(), candidates.begin() + cap, candidates.end(), better);
        out[q].assign(candidates.begin(), candidates.begin() + cap);
        std::sort(out[q].begin(), out[q].end(), better);
    }
}

struct Best {
    uint32_t visit = UINT32_MAX;
    int score = 0, diag = 0;
};

struct Scanner {
    const Block& block;
    const QueryProfile* profiles;
    const PrefilterOptions& opts;
    Lists& lists;
    std::vector<uint32_t> last;
    uint32_t clock = distance_limit + 1;
    std::vector<Best> best;
    std::vector<uint32_t> touched;
    std::vector<uint8_t> clean;

    Scanner(const Block& b, const QueryProfile* p, const PrefilterOptions& options, Lists& output)
        : block(b), profiles(p), opts(options), lists(output),
          last(std::bit_ceil(b.sites.size())), best(b.queries.size()) {}

    int extend(uint32_t site, int j, uint32_t tid, int len) {
        auto [q, pos] = block.sites[site];
        int diag = j - pos;
        const auto& prof = profiles[block.queries[q]];
        auto [score, covered] = detail::ungapped(prof, clean.data() + padding, len, pos, j, block.span);
        int length_term = std::min(prof.len, len) / 28;
        int minimum = opts.high_sensitivity ? std::min(22, 13 + length_term)
                    : opts.compact_index ? std::min(opts.iteration == 0 ? 24 : 22, 14 + length_term)
                                         : std::min(opts.iteration == 0 ? 22 : 20, 13 + length_term);
        if (score < minimum * PSSM_SCALE) return covered;
        auto& b = best[q];
        if (b.visit != tid) {
            touched.push_back(q);
            b = {tid, score, diag};
        } else if (score > b.score || (score == b.score && diag < b.diag)) {
            b = {tid, score, diag};
        }
        return covered;
    }

    void emit(uint32_t tid, int len) {
        const size_t cap = opts.max_cands_per_query;
        for (auto q : touched) {
            auto& list = lists[q];
            auto b = best[q];
            b.score = detail::refine_strong(profiles[block.queries[q]], clean.data() + padding,
                                            len, b.diag, b.score);
            Candidate cand{block.queries[q], tid, int16_t(std::min(b.score, INT16_MAX)),
                           int16_t(std::clamp(b.diag, INT16_MIN, INT16_MAX))};
            if (list.size() < cap) {
                list.push_back(cand);
                if (list.size() == cap) std::make_heap(list.begin(), list.end(), better);
            } else if (better(cand, list.front())) {
                std::pop_heap(list.begin(), list.end(), better);
                list.back() = cand;
                std::push_heap(list.begin(), list.end(), better);
            }
        }
        touched.clear();
    }

    template<int Span>
    void scan(const uint8_t* seq, int len, uint32_t tid) {
        if (len < Span) return;
        if (clock + uint64_t(len) + distance_limit >= strong) {
            std::fill(last.begin(), last.end(), 0);
            clock = distance_limit + 1;
        }
        clean.resize(size_t(len) + 2 * padding);
        std::fill_n(clean.data(), padding, AA_X);
        std::fill_n(clean.data() + padding + len, padding, AA_X);
        auto target = clean.data() + padding;
        for (int i = 0; i < len; ++i) target[i] = std::min(AA_X, seq[i]);
        const uint32_t mask = last.size() - 1;
        auto* stamps = last.data();
        const auto* offsets = block.offsets.data();
        const auto* entries = block.entries.data();
        const auto* letters = block.letters.data() + padding;
        int valid = 0;
        for (int i = 0; i < len; ++i) {
            if (target[i] == AA_X) {
                valid = 0;
                continue;
            }
            if (++valid < Span) continue;
            int j = i + 1 - Span;
            uint32_t code = seed_code<Span>(target + j);
            // Fetch the next compact postings while processing this word.
            // The current span is valid and the padded tail is AA_X.
            if constexpr (Span == 7) {
                if (opts.compact_index && target[i + 1] < AA_X && target[i + 2] < AA_X) {
                    const auto next = seed_code<Span>(target + j + 2);
                    for (size_t k = offsets[next]; k < offsets[next + 1]; k += 64 / sizeof(*entries))
                        __builtin_prefetch(entries + k, 0, 1);
                }
            }
            uint32_t now = clock + j;
            const auto* end = entries + offsets[code + 1];
            for (auto* hit = entries + offsets[code]; hit != end; ++hit) {
                uint32_t entry = *hit;
                auto& stamp = stamps[(entry - j) & mask];
                uint32_t prev = stamp;
                // A completed extension covers only this interval. A seed
                // beyond an X-drop can start another HSP on the same diagonal.
                if (prev & strong) {
                    if (now <= (prev & ~strong)) continue;
                    prev = 0;
                }
                uint32_t delta = now - prev;
                if (delta > distance_limit) [[likely]] {
                    if (!(entry & strong) && !supported<Span>(letters + entry, target + j)) [[likely]] {
                        stamp = now;
                        continue;
                    }
                } else {
                    // Keep the earlier hit until the next independent word.
                    if (delta < Span && !(entry & strong)) continue;
                }
                stamp = (clock + extend(entry & ~strong, j, tid, len)) | strong;
            }
        }
        clock += len + distance_limit;
        emit(tid, len);
    }
};

template<int Span>
void search_block(const Block& block, const TargetChunk& chunk, const QueryProfile* profiles,
                  const PrefilterOptions& opts, Lists& out) {
    std::vector<Lists> partial(opts.threads, Lists(block.queries.size()));
    #pragma omp parallel num_threads(opts.threads)
    {
        Scanner scanner(block, profiles, opts, partial[omp_get_thread_num()]);
        #pragma omp for schedule(dynamic, 8)
        for (uint32_t t = 0; t < chunk.count; ++t)
            scanner.scan<Span>(chunk.seq_ptr(t), chunk.seq_len(t), t);
        #pragma omp for schedule(dynamic, 4)
        for (uint32_t q = 0; q < block.queries.size(); ++q) {
            auto& dst = out[block.queries[q]];
            size_t total = 0;
            for (auto& part : partial) total += part[q].size();
            dst.reserve(total);
            for (auto& part : partial) dst.insert(dst.end(), part[q].begin(), part[q].end());
            if (dst.size() > size_t(opts.max_cands_per_query)) {
                std::nth_element(dst.begin(), dst.begin() + opts.max_cands_per_query, dst.end(), better);
                dst.resize(opts.max_cands_per_query);
                dst.shrink_to_fit();
            }
            std::sort(dst.begin(), dst.end(), better);
        }
    }
}

}  // namespace

struct QueryIndex::Impl {
    std::vector<Block> blocks;

    // Group each seed shape once, even when short queries alternate with
    // long ones. Bound the active diagonal table and seed array per block.
    template<int Span>
    void add_blocks(const std::vector<QueryProfile>& profiles, const PrefilterOptions& opts) {
        constexpr size_t limit = Span == 3 ? 65536 : 1048576;
        size_t first = blocks.size();
        size_t slots = 0;
        for (uint32_t q = 0; q < profiles.size(); ++q) {
            int len = profiles[q].len;
            if (len < Span || (Span == 5 && len >= 7)) continue;
            if (!slots || slots + len + distance_limit > limit) {
                blocks.emplace_back();
                slots = 0;
            }
            blocks.back().queries.push_back(q);
            slots += len + distance_limit;
        }
        for (size_t i = first; i < blocks.size(); ++i) blocks[i].build<Span>(profiles, opts);
    }
};

QueryIndex::QueryIndex() = default;
QueryIndex::~QueryIndex() { delete impl_; }
QueryIndex::QueryIndex(QueryIndex&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}
QueryIndex& QueryIndex::operator=(QueryIndex&& other) noexcept {
    std::swap(impl_, other.impl_);
    return *this;
}

void QueryIndex::build(const std::vector<QueryProfile>& profiles, const PrefilterOptions& opts) {
    if (opts.use_msv) {
        delete std::exchange(impl_, nullptr);
        return;
    }
    if (!impl_) impl_ = new Impl;
    impl_->blocks.clear();
    if (opts.high_sensitivity) {
        impl_->add_blocks<3>(profiles, opts);
    } else {
        impl_->add_blocks<5>(profiles, opts);
        impl_->add_blocks<7>(profiles, opts);
    }
}

void QueryIndex::search_chunk(const TargetChunk& chunk, const std::vector<QueryProfile>& profiles,
                              const PrefilterOptions& opts, Lists& out) const {
    out.clear();
    out.resize(profiles.size());
    if (opts.max_cands_per_query <= 0 || !chunk.count) return;
    if (opts.use_msv) return search_msv(chunk, profiles, opts, out);
    for (const auto& block : impl_->blocks) {
        if (block.entries.empty()) continue;
        if (block.span == 3) search_block<3>(block, chunk, profiles.data(), opts, out);
        else if (block.span == 5) search_block<5>(block, chunk, profiles.data(), opts, out);
        else search_block<7>(block, chunk, profiles.data(), opts, out);
    }
}

}  // namespace crestsearch
