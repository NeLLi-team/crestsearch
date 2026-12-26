#include "common.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <omp.h>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace crestsearch {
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

void rescore_small(const std::vector<QuerySeq>& queries, const std::vector<QueryProfile>& profiles,
                   const TargetChunk& db, DbStats stats, const SearchOptions& opts, Hits& hits) {
    if (db.count != stats.n_seqs || !db.count) return;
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
    if (overlap * 2 >= db.count) {
        rescore_profile_profile(profiles, profiles, mapping, stats, opts.threads, hits);
        return;
    }
    if (db.count > 200000 || stats.total_res > 100000000) return;

    // Visit one rank across all queries before spending budget on the next.
    std::fill(mapping.begin(), mapping.end(), -1);
    std::vector<uint32_t> ids;
    constexpr size_t budget = 6000;
    for (size_t rank = 0; rank < 40 && ids.size() < budget; ++rank) {
        for (const auto& list : hits) {
            if (rank >= list.size()) continue;
            auto id = list[rank].t_global_id;
            if (mapping[id] >= 0) continue;
            mapping[id] = ids.size();
            ids.push_back(id);
            if (ids.size() == budget) break;
        }
    }
    if (ids.empty()) return;
    std::vector<QuerySeq> targets(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        auto id = ids[i];
        auto& target = targets[i];
        target.id = i;
        target.name = db.names[id];
        target.seq.assign(db.seq_data.begin() + db.offsets[id], db.seq_data.begin() + db.offsets[id + 1]);
        target.eff_len = std::max<int>(1, std::count_if(target.seq.begin(), target.seq.end(),
                                                        [](auto aa) { return aa < AA_X; }));
    }
    auto t_profiles = initial_profiles(targets, opts.threads);
    std::vector<std::vector<Candidate>> candidates;
    {
        PrefilterOptions pre{opts.threads, 0, 500, false, false};
        QueryIndex index;
        index.build(t_profiles, pre);
        index.search_chunk(db, t_profiles, pre, candidates);
    }
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t i = 0; i < ids.size(); ++i) {
        std::vector<Hit> ignored;
        std::vector<ProfileAlign> aligns;
        score_chunk_candidates(t_profiles[i], targets[i], db, candidates[i], stats, false, true,
                               opts.evalue_include, opts.evalue_include, ignored, aligns);
        remove_self_alignments(aligns, db, targets[i].name);
        std::sort(aligns.begin(), aligns.end(), alignment_order);
        if (aligns.size() > max_alignments) aligns.resize(max_alignments);
        t_profiles[i] = build_next_profile(targets[i], t_profiles[i], aligns);
    }
    rescore_profile_profile(profiles, t_profiles, mapping, stats, opts.threads, hits);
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
    const uint64_t total_cells = total_q_aa * stats.total_res;
    const bool use_msv = total_cells <= 12'000'000'000'000ULL && stats.n_seqs <= 300'000;
    const bool sensitive = use_msv || uint64_t(queries.size()) * stats.n_seqs <= 600'000'000ULL;
    constexpr int iterations = 3;
    const int seed_cap = stats.n_seqs <= 2'000'000 ? 6000 : (stats.n_seqs <= 8'000'000 ? 3500 : 2000);
    const bool can_rescore = stats.n_seqs <= 250'000;
    auto profiles = initial_profiles(queries, threads);
    TargetChunk chunk;
    Hits hits(queries.size());
    for (int iter = 0; iter < iterations; ++iter) {
        const bool last = iter + 1 == iterations;
        const bool collect = !last || can_rescore;
        const int msv_cap = std::min<int>(last ? 8000 : 6000, std::max<int>(600, int(stats.n_seqs / 12)));
        const int cap = use_msv ? msv_cap : seed_cap;
        const double e_inc = iter == 0 && stats.n_seqs <= 300'000 ? 1e-2 : opts.evalue_include;
        const double e_rep = last ? opts.evalue_report : e_inc;
        PrefilterOptions pre{threads, iter, cap, sensitive, use_msv};
        QueryIndex index;
        index.build(profiles, pre);
        stream.reset();
        Alignments aligns(queries.size());
        std::vector<std::vector<Candidate>> candidates;
        while (stream.next_chunk(chunk)) {
            index.search_chunk(chunk, profiles, pre, candidates);
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q) {
                if (candidates[q].empty()) continue;
                std::vector<Hit> found;
                std::vector<ProfileAlign> traces;
                score_chunk_candidates(profiles[q], queries[q], chunk, candidates[q], stats,
                                       last, collect, e_inc, e_rep,
                                       found, traces);
                if (last) {
                    std::erase_if(found, [&](const Hit& h) { return h.target_name == queries[q].name; });
                    for (auto& h : found) sanitize(h);
                    merge_top(hits[q], found, opts.max_hits, hit_order);
                }
                if (collect) {
                    remove_self_alignments(traces, chunk, queries[q].name);
                    merge_top(aligns[q], traces, max_alignments, alignment_order);
                }
            }
        }
        if (collect) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q)
                profiles[q] = build_next_profile(queries[q], profiles[q], aligns[q]);
        }
    }
    if (can_rescore) rescore_small(queries, profiles, chunk, stats, opts, hits);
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
