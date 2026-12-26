#include "common.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <immintrin.h>
#include <omp.h>
#include <stdexcept>
#include <utility>

namespace crestsearch {
namespace {

constexpr unsigned distance_limit = 45;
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
constexpr auto pattern<9> = std::array{0, 1, 3, 6, 8};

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
    static constexpr int capacity = Span == 3 ? 80 : 30;
    Word words[capacity];
    int suffix[weight<Span> + 1]{};
    int floor, count;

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
void make_seeds(const QueryProfile& prof, uint32_t base, int iteration, size_t query_count,
                std::vector<Seed>& dest) {
    // Broad neighborhoods on short queries and small batches. Raise the
    // floor on long queries when many unrelated words share each bucket.
    int floor = Span == 3 ? (query_count < 256 || prof.len < 90 ? 10 : 13) : 19;
    if (iteration && prof.has_profile) --floor;
    int single = (Span == 3 ? 19 : 30) * PSSM_SCALE;
    dest.reserve(size_t(prof.len) * (Span == 3 ? 24 : 30));
    std::vector<Column<Span>> columns(prof.len);
    Neighborhood<Span> neighbors;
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

// Leave 45 unused slots between adjacent queries. For a seed at (i,j),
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
        letters.assign(size + 32, AA_OUTSIDE);
        std::vector<std::vector<Seed>> seeds(count);
        #pragma omp parallel for num_threads(opts.threads) schedule(dynamic, 4)
        for (uint32_t q = 0; q < count; ++q) {
            const auto& prof = profiles[queries[q]];
            for (int i = 0; i < prof.len; ++i) {
                sites[base[q] + i] = {q, i};
                if (prof.seq[i] < AA_X) letters[base[q] + 16 + i] = prof.seq[i];
            }
            make_seeds<Span>(prof, base[q], opts.iteration, profiles.size(), seeds[q]);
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

// A seed with strong flanking identity can trigger on its own. Exclude the
// word itself and the padding at sequence ends from the supporting matches.
template<int Span>
bool supported(const uint8_t* query, const uint8_t* target) {
    constexpr unsigned word = [] {
        unsigned bits = 0;
        for (int pos : pattern<Span>) bits |= 1u << (pos + 14);
        return bits;
    }();
#ifdef __AVX2__
    auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query));
    auto t = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(target));
    unsigned matches = _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, t));
#else
    unsigned matches = 0;
    for (int i = 0; i < 32; ++i) matches |= unsigned(query[i] == target[i]) << i;
#endif
    return std::popcount(matches & ~word) >= (Span == 3 ? 7 : 6);
}

int ungapped(const QueryProfile& prof, const uint8_t* target, int len, int diag) {
    int q = std::max(0, -diag);
    int t = std::max(0, diag);
    int n = std::min(prof.len - q, len - t);
    auto row = prof.pssm_row(q);
    int run = 0, best = 0;
    for (int i = 0; i < n; ++i, row += 21) {
        run = std::max(0, run + row[target[t + i]]);
        best = std::max(best, run);
    }
    return best;
}

bool better(const Candidate& a, const Candidate& b) {
    if (a.ungapped_score != b.ungapped_score) return a.ungapped_score > b.ungapped_score;
    return a.local_t_id < b.local_t_id;
}

using Lists = std::vector<std::vector<Candidate>>;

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

    void extend(uint32_t site, int j, uint32_t tid, int len) {
        auto [q, pos] = block.sites[site];
        int diag = j - pos;
        const auto& prof = profiles[block.queries[q]];
        int score = ungapped(prof, clean.data() + 16, len, diag);
        int minimum = std::min(opts.high_sensitivity ? 33 : 38, 18 + std::min(prof.len, len) / 12);
        if (score < minimum * PSSM_SCALE) return;
        auto& b = best[q];
        if (b.visit != tid) {
            touched.push_back(q);
            b = {tid, score, diag};
        } else if (score > b.score || (score == b.score && diag < b.diag)) {
            b = {tid, score, diag};
        }
    }

    void emit(uint32_t tid) {
        const size_t cap = opts.max_cands_per_query;
        for (auto q : touched) {
            auto& list = lists[q];
            auto b = best[q];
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
        clean.resize(size_t(len) + 32);
        std::fill_n(clean.data(), 16, AA_X);
        std::fill_n(clean.data() + 16 + len, 16, AA_X);
        auto target = clean.data() + 16;
        for (int i = 0; i < len; ++i) target[i] = std::min(AA_X, seq[i]);
        const uint32_t mask = last.size() - 1;
        int valid = 0;
        for (int i = 0; i < len; ++i) {
            if (target[i] == AA_X) {
                valid = 0;
                continue;
            }
            if (++valid < Span) continue;
            int j = i + 1 - Span;
            uint32_t code = 0;
            for (auto pos : pattern<Span>) {
                auto aa = target[j + pos];
                code = code * alphabet<Span> + (Span == 3 ? aa : group[aa]);
            }
            uint32_t now = clock + j;
            for (uint32_t h = block.offsets[code]; h < block.offsets[code + 1]; ++h) {
                uint32_t entry = block.entries[h];
                auto& stamp = last[(entry - j) & mask];
                uint32_t prev = stamp;
                uint32_t delta = now - (prev & ~strong);
                // Keep the earlier hit until the next independent word.
                if (!(entry & strong)) {
                    if (delta < Span) continue;
                    if (delta > distance_limit &&
                        !supported<Span>(block.letters.data() + entry + 2, clean.data() + j + 2)) {
                        stamp = now;
                        continue;
                    }
                }
                if (delta <= distance_limit && (prev & strong)) {
                    stamp = now | strong;
                    continue;
                }
                stamp = now | strong;
                extend(entry & ~strong, j, tid, len);
            }
        }
        clock += len + distance_limit;
        emit(tid);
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
            if (len < Span || (Span == 5 && len >= 9)) continue;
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
    if (!impl_) impl_ = new Impl;
    impl_->blocks.clear();
    if (opts.high_sensitivity) {
        impl_->add_blocks<3>(profiles, opts);
    } else {
        impl_->add_blocks<5>(profiles, opts);
        impl_->add_blocks<9>(profiles, opts);
    }
}

void QueryIndex::search_chunk(const TargetChunk& chunk, const std::vector<QueryProfile>& profiles,
                              const PrefilterOptions& opts, Lists& out) const {
    out.clear();
    out.resize(profiles.size());
    if (opts.max_cands_per_query <= 0 || !chunk.count) return;
    for (const auto& block : impl_->blocks) {
        if (block.entries.empty()) continue;
        if (block.span == 3) search_block<3>(block, chunk, profiles.data(), opts, out);
        else if (block.span == 5) search_block<5>(block, chunk, profiles.data(), opts, out);
        else search_block<9>(block, chunk, profiles.data(), opts, out);
    }
}

}  // namespace crestsearch
