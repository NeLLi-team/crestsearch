#include "common.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace crestsearch {
namespace detail {
void spaced_words(const uint8_t*, int, std::vector<uint32_t>&);
}
namespace {

constexpr size_t max_alignments = 2500;
using Hits = std::vector<std::vector<Hit>>;
using Alignments = std::vector<std::vector<ProfileAlign>>;

void sanitize(Hit& h) {
    if (!std::isfinite(h.evalue) || h.evalue < 0) h.evalue = 1e30;
    if (!std::isfinite(h.bitscore)) h.bitscore = 0;
}

bool hit_order(const Hit& a, const Hit& b) {
    if (a.evalue != b.evalue) return a.evalue < b.evalue;
    if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
    if (a.target_name != b.target_name) return a.target_name < b.target_name;
    return a.t_global_id < b.t_global_id;
}

bool alignment_order(const ProfileAlign& a, const ProfileAlign& b) {
    if (a.evalue != b.evalue) return a.evalue < b.evalue;
    if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
    return a.t_global_id < b.t_global_id;
}

// Global IDs belong to disjoint chunks. Resolve repeated IDs within the
// incoming chunk before merging with the already sorted prefix.
template<class T, class Compare>
void merge_top(std::vector<T>& kept, std::vector<T>& incoming, size_t cap, Compare better) {
    if (incoming.empty()) return;
    std::sort(incoming.begin(), incoming.end(), [&](const T& a, const T& b) {
        if (a.t_global_id != b.t_global_id) return a.t_global_id < b.t_global_id;
        return better(a, b);
    });
    auto unique = std::unique(incoming.begin(), incoming.end(), [](const T& a, const T& b) {
        return a.t_global_id == b.t_global_id;
    });
    incoming.erase(unique, incoming.end());
    std::sort(incoming.begin(), incoming.end(), better);
    std::vector<T> merged;
    merged.reserve(std::min(cap, kept.size() + incoming.size()));
    auto a = kept.begin(), b = incoming.begin();
    while (merged.size() < cap && (a != kept.end() || b != incoming.end())) {
        if (b == incoming.end() || (a != kept.end() && better(*a, *b)))
            merged.push_back(std::move(*a++));
        else
            merged.push_back(std::move(*b++));
    }
    kept.swap(merged);
}

void remove_self_alignments(std::vector<ProfileAlign>& aligns, const TargetChunk& chunk,
                            const std::string& name) {
    std::erase_if(aligns, [&](const ProfileAlign& a) {
        auto local = a.t_global_id - chunk.start_global_id;
        return local >= chunk.count || chunk.names[local] == name ||
               !std::isfinite(a.evalue) || a.evalue < 0 || !std::isfinite(a.bitscore);
    });
}

std::vector<QueryProfile> initial_profiles(const std::vector<QuerySeq>& queries, int threads) {
    std::vector<QueryProfile> profiles(queries.size());
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
    for (size_t q = 0; q < queries.size(); ++q)
        profiles[q] = init_blosum_profile(queries[q]);
    return profiles;
}

std::vector<int> all_vs_all_mapping(const std::vector<QuerySeq>& queries, const TargetChunk& db) {
    std::unordered_map<std::string_view, int> query_ids;
    for (size_t q = 0; q < queries.size(); ++q) query_ids.emplace(queries[q].name, q);
    std::vector<int> mapping(db.count, -1);
    unsigned overlap = 0;
    for (uint32_t t = 0; t < db.count; ++t) {
        auto it = query_ids.find(db.names[t]);
        if (it != query_ids.end()) {
            mapping[t] = it->second;
            ++overlap;
        }
    }
    if (overlap * 2 < db.count) return {};
    return mapping;
}

QuerySeq db_query(const TargetChunk& db, uint32_t t) {
    QuerySeq q;
    q.id = t;
    q.name = db.names[t];
    q.seq.assign(db.seq_ptr(t), db.seq_ptr(t) + db.seq_len(t));
    q.eff_len = std::max<int>(1, std::count_if(q.seq.begin(), q.seq.end(),
                                               [](uint8_t aa) { return aa < AA_X; }));
    return q;
}

uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x21f0aaadu;
    x = (x ^ (x >> 15)) * 0x735a2d97u;
    return x ^ (x >> 15);
}

// Each selected center owns ranges of shorter members in the flat word buckets.
struct DbBuckets {
    std::vector<uint32_t> members;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> ranges;
};

DbBuckets sketch_buckets(const TargetChunk& db, int threads) {
    constexpr uint32_t codes = 537824;
    constexpr size_t keep = 48;
    std::vector<std::vector<uint32_t>> sketches(db.count);
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint32_t> seen(codes, UINT32_MAX), words;
        std::vector<uint64_t> keys;
        #pragma omp for schedule(dynamic, 64)
        for (uint32_t t = 0; t < db.count; ++t) {
            if (db.seq_len(t) < 7) continue;
            detail::spaced_words(db.seq_ptr(t), db.seq_len(t), words);
            keys.clear();
            for (auto code : words) {
                if (seen[code] == t) continue;
                seen[code] = t;
                keys.push_back((uint64_t(splitmix32(code)) << 32) | code);
            }
            if (keys.size() > keep) {
                std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
                keys.resize(keep);
            }
            auto& sketch = sketches[t];
            sketch.reserve(keys.size());
            for (auto key : keys) sketch.push_back(uint32_t(key));
        }
    }
    std::vector<uint32_t> offsets(codes + 1);
    for (const auto& sketch : sketches)
        for (auto code : sketch) ++offsets[code + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    DbBuckets buckets;
    buckets.members.resize(offsets.back());
    buckets.ranges.resize(db.count);
    auto cursor = offsets;
    for (uint32_t t = 0; t < db.count; ++t)
        for (auto code : sketches[t]) buckets.members[cursor[code]++] = t;

    auto longer = [&](uint32_t a, uint32_t b) {
        int la = db.seq_len(a), lb = db.seq_len(b);
        return la != lb ? la > lb : a < b;
    };
    for (uint32_t code = 0; code < codes; ++code) {
        uint32_t first = offsets[code], end = offsets[code + 1], size = end - first;
        if (size < 2 || size > 160) continue;
        const uint32_t n_centers = size > 2 && size <= 16 ? 2 : 1;
        for (uint32_t i = first; i < first + n_centers; ++i) {
            auto begin = buckets.members.begin() + i;
            std::iter_swap(begin, std::min_element(begin, buckets.members.begin() + end, longer));
            buckets.ranges[*begin].emplace_back(i + 1, end);
        }
    }
    return buckets;
}

struct DbEdge {
    uint32_t member;
    float bitscore;
    double evalue;
    uint16_t c_beg, c_end, m_beg, m_end;
};

struct DbCluster {
    std::vector<ProfileAlign> aligns;
    std::vector<DbEdge> members;
};

std::vector<DbCluster> verify_clusters(const TargetChunk& db, DbStats stats, int threads) {
    constexpr size_t max_candidates = 600;
    constexpr double cutoff = 1e-4;
    auto buckets = sketch_buckets(db, threads);
    std::vector<DbCluster> clusters(db.count);
    #pragma omp parallel num_threads(threads)
    {
        // A member can share at most 48 distinct words with a center.
        std::vector<uint8_t> shared(db.count);
        std::vector<Candidate> candidates;
        std::vector<Hit> hits;
        #pragma omp for schedule(dynamic, 8)
        for (uint32_t c = 0; c < db.count; ++c) {
            if (buckets.ranges[c].empty()) continue;
            candidates.clear();
            for (auto [first, end] : buckets.ranges[c]) {
                for (auto i = first; i < end; ++i) {
                    auto m = buckets.members[i];
                    if (!shared[m]++) candidates.push_back({c, m});
                }
            }
            if (candidates.size() > max_candidates) {
                std::nth_element(candidates.begin(), candidates.begin() + max_candidates, candidates.end(),
                    [&](const Candidate& a, const Candidate& b) {
                        auto x = shared[a.local_t_id], y = shared[b.local_t_id];
                        return x != y ? x > y : a.local_t_id < b.local_t_id;
                    });
            }
            for (auto& cand : candidates) shared[cand.local_t_id] = 0;
            if (candidates.size() > max_candidates) candidates.resize(max_candidates);
            auto seq = db_query(db, c);
            auto& cluster = clusters[c];
            score_chunk_candidates(init_blosum_profile(seq), seq, db, candidates, stats,
                                   false, true, cutoff, cutoff, hits, cluster.aligns);
            auto confident = [&](const auto& a) {
                return a.evalue <= cutoff && a.cbs_adj <= 0.25 * a.bitscore &&
                       db.names[a.t_global_id] != seq.name;
            };
            std::erase_if(cluster.aligns, [&](const ProfileAlign& a) { return !confident(a); });
            for (const auto& h : hits) {
                if (confident(h))
                    cluster.members.push_back({uint32_t(h.t_global_id), float(h.bitscore), h.evalue,
                                               h.q_beg, h.q_end, h.t_beg, h.t_end});
            }
        }
    }
    return clusters;
}

std::vector<uint32_t> select_centers(const TargetChunk& db, const std::vector<DbCluster>& clusters) {
    std::vector<uint32_t> order;
    for (uint32_t c = 0; c < db.count; ++c)
        if (!clusters[c].aligns.empty()) order.push_back(c);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        auto na = clusters[a].aligns.size(), nb = clusters[b].aligns.size();
        if (na != nb) return na > nb;
        int la = db.seq_len(a), lb = db.seq_len(b);
        return la != lb ? la > lb : a < b;
    });
    std::vector<uint8_t> absorbed(db.count);
    std::vector<uint32_t> centers;
    for (auto c : order) {
        if (absorbed[c]) continue;
        centers.push_back(c);
        if (centers.size() == 16'000) break;
        for (const auto& e : clusters[c].members) {
            if (e.evalue <= 1e-6 && 5 * (e.m_end - e.m_beg + 1) >= 3 * db.seq_len(e.member))
                absorbed[e.member] = 1;
        }
    }
    return centers;
}

struct ClusterSearch {
    std::vector<QueryProfile> profiles;
    std::vector<int> mapping;
    Hits hits;
    std::vector<std::vector<uint32_t>> seeds;
};

double domain_overlap(const Hit& rev, const DbEdge& e) {
    int ov = std::min(rev.q_end, e.c_end) - std::max(rev.q_beg, e.c_beg) + 1;
    int shorter = std::min(rev.q_end - rev.q_beg + 1, e.c_end - e.c_beg + 1);
    return shorter > 0 && ov * 10 >= shorter * 4 ? double(ov) / shorter : 0.0;
}

void append_query(TargetChunk& chunk, const QuerySeq& q) {
    if (!chunk.count) chunk.offsets.push_back(0);
    chunk.names.push_back(q.name);
    chunk.seq_data.insert(chunk.seq_data.end(), q.seq.begin(), q.seq.end());
    chunk.offsets.push_back(chunk.seq_data.size());
    ++chunk.count;
}

Hits reverse_search(const std::vector<QuerySeq>& queries, const std::vector<QuerySeq>& centers,
                    const std::vector<QueryProfile>& profiles, DbStats stats, const SearchOptions& opts) {
    constexpr size_t batch = 2000, keep = 40;
    PrefilterOptions pre{opts.threads, 1, keep, true, true};
    QueryIndex index;
    index.build(profiles, pre);
    TargetChunk chunk;
    std::vector<std::vector<Candidate>> best;
    for (size_t first = 0; first < queries.size(); first += batch) {
        chunk = {};
        for (size_t q = first; q < std::min(queries.size(), first + batch); ++q)
            append_query(chunk, queries[q]);
        if (first == 0) {
            index.search_chunk(chunk, profiles, pre, best);
            continue;
        }
        // Use original query IDs for tie-breaking across batches.
        std::vector<std::vector<Candidate>> next;
        index.search_chunk(chunk, profiles, pre, next);
        for (size_t i = 0; i < centers.size(); ++i) {
            auto& row = best[i];
            for (auto cand : next[i]) {
                cand.local_t_id += first;
                row.push_back(cand);
            }
            std::partial_sort(row.begin(), row.begin() + keep, row.end(),
                              [](const Candidate& a, const Candidate& b) {
                if (a.ungapped_score != b.ungapped_score) return a.ungapped_score > b.ungapped_score;
                return a.local_t_id < b.local_t_id;
            });
            row.resize(keep);
        }
    }
    Hits reverse(centers.size());
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t i = 0; i < centers.size(); ++i) {
        // The usual single batch scores directly. Otherwise pack the 40
        // winners together so Forward sees the same global score budget.
        TargetChunk packed;
        std::vector<Candidate> local;
        if (queries.size() > batch) {
            for (auto cand : best[i]) {
                append_query(packed, queries[cand.local_t_id]);
                cand.local_t_id = local.size();
                local.push_back(cand);
            }
        }
        std::vector<ProfileAlign> ignored;
        score_chunk_candidates(profiles[i], centers[i], packed.count ? packed : chunk,
                               packed.count ? local : best[i], stats, true, false, 1e-3,
                               opts.evalue_report, reverse[i], ignored);
        if (packed.count)
            for (auto& h : reverse[i]) h.t_global_id = best[i][h.t_global_id].local_t_id;
    }
    return reverse;
}

ClusterSearch cluster_and_enrich_small(const std::vector<QuerySeq>& queries, const TargetChunk& db,
                                       DbStats stats, const SearchOptions& opts,
                                       const std::vector<uint8_t>& weak) {
    auto clusters = verify_clusters(db, stats, opts.threads);
    auto ids = select_centers(db, clusters);
    ClusterSearch result;
    result.mapping.assign(db.count, -1);
    result.hits.resize(queries.size());
    result.seeds.resize(queries.size());
    if (ids.empty()) return result;
    for (size_t i = 0; i < ids.size(); ++i) result.mapping[ids[i]] = i;
    for (uint32_t c = 0; c < db.count; ++c)
        if (result.mapping[c] < 0) clusters[c] = {};
    std::vector<QuerySeq> centers(ids.size());
    result.profiles.resize(ids.size());
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t i = 0; i < ids.size(); ++i) {
        auto c = ids[i];
        auto aligns = std::move(clusters[c].aligns);
        auto& seq = centers[i];
        seq = db_query(db, c);
        seq.id = i;
        result.profiles[i] = build_next_profile(seq, init_blosum_profile(seq), aligns);
    }

    auto reverse = reverse_search(queries, centers, result.profiles, stats, opts);
    // Traverse centers in a fixed order. Keep only the strongest route
    // to each target, with both intervals in the forward orientation.
    std::vector<std::unordered_map<uint32_t, size_t>> slots(queries.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        uint32_t c = ids[i];
        for (const auto& rev : reverse[i]) {
            auto q = rev.t_global_id;
            const double space = double(std::max(1, queries[q].eff_len)) * stats.total_res;
            bool seed = weak[q] && rev.evalue <= 1e-2;
            auto update = [&](uint32_t t, double bits, uint16_t beg, uint16_t end) {
                if (db.names[t] == queries[q].name) return;
                auto& hits = result.hits[q];
                auto [it, fresh] = slots[q].emplace(t, hits.size());
                if (fresh) hits.emplace_back();
                auto& h = hits[it->second];
                if (!fresh && bits <= h.bitscore) return;
                h.t_global_id = t;
                h.target_name = db.names[t];
                h.bitscore = bits;
                h.evalue = std::clamp(space * std::exp2(-bits), 1e-300, 1e30);
                h.q_beg = rev.t_beg;
                h.q_end = rev.t_end;
                h.t_beg = beg;
                h.t_end = end;
            };
            // The center itself is a direct hit, with no damping.
            update(c, rev.bitscore, rev.q_beg, rev.q_end);
            if (seed) result.seeds[q].push_back(c);
            if (rev.evalue > 0.1) continue;
            for (const auto& e : clusters[c].members) {
                double overlap = domain_overlap(rev, e);
                if (overlap == 0) continue;
                if (seed) result.seeds[q].push_back(e.member);
                double bits = 0.88 * std::min(rev.bitscore, double(e.bitscore)) * overlap;
                if (bits >= 20.0) update(e.member, bits, e.m_beg, e.m_end);
            }
        }
    }
    return result;
}

void write_hits(const char* path, const std::vector<QuerySeq>& queries, Hits& hits) {
    auto file = std::fopen(path, "w");
    if (!file) throw std::runtime_error("Cannot open output file");
    bool ok = true;
    for (size_t q = 0; q < queries.size() && ok; ++q) {
        auto& list = hits[q];
        for (auto& h : list) sanitize(h);
        std::sort(list.begin(), list.end(), hit_order);
        std::unordered_set<std::string_view> seen;
        seen.reserve(list.size());
        const auto& name = queries[q].name;
        for (const auto& h : list) {
            if (h.target_name == name || !seen.insert(h.target_name).second) continue;
            if (std::fprintf(file, "%s\t%s\t%.4e\t%.4f\n", name.c_str(), h.target_name.c_str(),
                             h.evalue, h.bitscore) < 0) {
                ok = false;
                break;
            }
            if (seen.size() == MAX_HITS_PER_QUERY) break;
        }
    }
    if (std::fclose(file) != 0 || !ok) throw std::runtime_error("Cannot write output file");
}

void run(const char* query_path, const char* db_path, const char* out_path, int threads) {
    SearchOptions opts;
    opts.threads = threads;
    auto queries = load_queries(query_path, threads);
    TargetStream stream(db_path, opts.chunk_bytes, threads);
    auto stats = stream.scan_stats();
    uint64_t total_q_aa = 0;
    for (const auto& q : queries) total_q_aa += q.seq.size();
    const bool use_msv = stats.n_seqs <= 300'000 &&
                         stats.total_res <= 12'000'000'000'000ULL / std::max<uint64_t>(1, total_q_aa);
    const bool sensitive = use_msv || uint64_t(queries.size()) * stats.n_seqs <= 600'000'000ULL;
    TargetChunk chunk;
    const bool resident = use_msv && stream.next_chunk(chunk) && chunk.count == stats.n_seqs;
    auto mapping = resident ? all_vs_all_mapping(queries, chunk) : std::vector<int>{};
    const bool all_vs_all = !mapping.empty();
    const bool cluster = resident && !all_vs_all && !queries.empty() && chunk.count <= 200'000 &&
                         stats.total_res <= 100'000'000;
    const int iterations = use_msv ? 4 : 3;
    auto profiles = initial_profiles(queries, threads);
    Hits hits(queries.size());
    ClusterSearch centers;
    std::vector<uint8_t> weak(queries.size());
    for (int iter = 0; iter < iterations; ++iter) {
        const bool last = iter + 1 == iterations;
        if (last && cluster) centers = cluster_and_enrich_small(queries, chunk, stats, opts, weak);
        const bool collect = !last || all_vs_all || !centers.profiles.empty();
        const int msv_cap = all_vs_all
            ? std::min(last ? 900 : 600, std::max(400, int(stats.n_seqs / 18)))
            : std::min(last ? 6000 : 4500, std::max(600, int(stats.n_seqs / 12)));
        const int seed_cap = stats.n_seqs <= 2'000'000 ? (last ? 6000 : 4500)
                           : stats.n_seqs <= 8'000'000 ? (last ? 3500 : 2500)
                                                      : (last ? 2000 : 1400);
        const int cap = use_msv ? msv_cap : seed_cap;
        const double e_inc = use_msv ? (iter < 2 ? 0.03 : 0.01) : (iter == 0 ? 1e-3 : 5e-4);
        const double e_rep = last ? opts.evalue_report : e_inc;
        PrefilterOptions pre{threads, iter, cap, sensitive, use_msv};
        QueryIndex index;
        index.build(profiles, pre);
        if (!resident) stream.reset();
        Alignments aligns(queries.size());
        std::vector<std::vector<Candidate>> candidates;
        while (resident || stream.next_chunk(chunk)) {
            index.search_chunk(chunk, profiles, pre, candidates);
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q) {
                if (last && cluster && !centers.seeds[q].empty()) {
                    std::vector<uint8_t> seen(chunk.count);
                    for (const auto& c : candidates[q]) seen[c.local_t_id] = 1;
                    for (auto t : centers.seeds[q]) {
                        if (seen[t] || chunk.names[t] == queries[q].name) continue;
                        seen[t] = 1;
                        candidates[q].push_back({uint32_t(q), t});
                    }
                }
                if (candidates[q].empty() && !(last && cluster && !centers.hits[q].empty())) continue;
                std::vector<Hit> found;
                std::vector<ProfileAlign> traces;
                score_chunk_candidates(profiles[q], queries[q], chunk, candidates[q], stats,
                                       last, collect, e_inc, e_rep,
                                       found, traces);
                if (last) {
                    if (cluster) {
                        for (auto& h : centers.hits[q]) found.push_back(std::move(h));
                    }
                    std::erase_if(found, [&](const Hit& h) { return h.target_name == queries[q].name; });
                    for (auto& h : found) sanitize(h);
                    merge_top(hits[q], found, opts.max_hits, hit_order);
                }
                if (collect) {
                    remove_self_alignments(traces, chunk, queries[q].name);
                    merge_top(aligns[q], traces, max_alignments, alignment_order);
                }
            }
            if (resident) break;
        }
        if (collect) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q) {
                if (cluster && iter == 1) weak[q] = aligns[q].size() <= 3;
                profiles[q] = build_next_profile(queries[q], profiles[q], aligns[q]);
            }
        }
    }
    if (all_vs_all)
        rescore_profile_profile(profiles, profiles, mapping, stats, threads, hits);
    else if (!centers.profiles.empty())
        rescore_profile_profile(profiles, centers.profiles, centers.mapping, stats, threads, hits);
    write_hits(out_path, queries, hits);
}

}  // namespace
}  // namespace crestsearch

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: crestsearch <queries.faa> <db.faa> <out.tsv> <threads>\n");
        return 2;
    }
    std::string_view arg(argv[4]);
    int threads = 0;
    auto [p, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), threads);
    if (ec != std::errc{} || p != arg.end() || threads < 1) {
        std::fprintf(stderr, "Thread count must be a positive integer\n");
        return 2;
    }
    try {
        crestsearch::run(argv[1], argv[2], argv[3], std::min(threads, omp_get_num_procs()));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "crestsearch: %s\n", e.what());
        return 1;
    }
    return 0;
}
