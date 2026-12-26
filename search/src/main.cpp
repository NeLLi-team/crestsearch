#include "common.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <omp.h>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace crestsearch {
namespace {

constexpr size_t max_alignments = 2500;
constexpr size_t kGlobalFwdCap = 1000;
using Hits = std::vector<std::vector<Hit>>;
using Alignments = std::vector<std::vector<ProfileAlign>>;
using Candidates = std::vector<std::vector<Candidate>>;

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

template<class T, class Id, class Compare>
void keep_best_by_id(std::vector<T>& row, Id T::*id, Compare better) {
    std::sort(row.begin(), row.end(), [&](const T& a, const T& b) {
        if (a.*id != b.*id) return a.*id < b.*id;
        return better(a, b);
    });
    row.erase(std::ranges::unique(row, {}, id).begin(), row.end());
}

// Global IDs belong to disjoint chunks. Resolve repeated IDs within the
// incoming chunk before merging with the already sorted prefix.
template<class T, class Compare>
void merge_top(std::vector<T>& kept, std::vector<T>& incoming, size_t cap, Compare better) {
    if (incoming.empty()) return;
    keep_best_by_id(incoming, &T::t_global_id, better);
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

void append_sequence(TargetChunk& chunk, const std::string& name, const std::vector<uint8_t>& seq) {
    if (!chunk.count) chunk.offsets.push_back(0);
    chunk.names.push_back(name);
    chunk.seq_data.insert(chunk.seq_data.end(), seq.begin(), seq.end());
    chunk.offsets.push_back(chunk.seq_data.size());
    ++chunk.count;
}

struct SavedHit {
    Hit hit;
    std::vector<uint8_t> seq;
};

// Chunks have disjoint, increasing IDs. After merge_top, surviving old hits
// are still a prefix of the old cache, interleaved with new hits.
void save_top_hits(const std::vector<Hit>& hits, const TargetChunk& chunk,
                   std::vector<SavedHit>& saved) {
    const size_t n = std::min(kGlobalFwdCap, hits.size());
    if (!n || (n == saved.size() && hits[n - 1].t_global_id == saved.back().hit.t_global_id)) return;
    std::vector<SavedHit> next;
    next.reserve(n);
    auto old = saved.begin();
    for (size_t k = 0; k < n; ++k) {
        const auto& h = hits[k];
        if (h.t_global_id < chunk.start_global_id) {
            next.push_back(std::move(*old++));
        } else {
            uint32_t t = h.t_global_id - chunk.start_global_id;
            auto seq = chunk.seq_ptr(t);
            next.push_back({h, {seq, seq + chunk.seq_len(t)}});
        }
    }
    saved.swap(next);
}

// A small call to the scorer gets at least 220 Forward evaluations, but
// one 1000-pair call would only rescore the best third. Both the global
// shortlist and targeted reverse pairs need Forward on every candidate.
std::vector<Hit> score_forward_pairs(const QueryProfile& profile, const QuerySeq& query,
                                     const TargetChunk& chunk, const std::vector<Candidate>& cands,
                                     DbStats stats, double e_inc, double e_rep) {
    constexpr size_t limit = 220;
    auto score = [&](const std::vector<Candidate>& batch) {
        std::vector<Hit> hits;
        std::vector<ProfileAlign> ignored;
        score_chunk_candidates(profile, query, chunk, batch, stats, true, false, e_inc, e_rep,
                               hits, ignored);
        return hits;
    };
    if (cands.size() <= limit) return score(cands);
    std::vector<Hit> result;
    result.reserve(cands.size());
    std::vector<Candidate> batch;
    for (size_t i = 0; i < cands.size(); i += limit) {
        batch.assign(cands.begin() + i, cands.begin() + std::min(i + limit, cands.size()));
        auto part = score(batch);
        for (auto& h : part) result.push_back(std::move(h));
    }
    return result;
}

void rescore_global_top(const QueryProfile& profile, const QuerySeq& query,
                        const std::vector<SavedHit>& saved, DbStats stats,
                        double e_inc, double e_rep, std::vector<Hit>& hits) {
    if (saved.empty()) return;
    TargetChunk top_chunk;
    std::vector<Candidate> top_cands;
    for (const auto& s : saved) {
        top_cands.push_back({query.id, top_chunk.count});
        append_sequence(top_chunk, s.hit.target_name, s.seq);
    }
    auto rescored = score_forward_pairs(profile, query, top_chunk, top_cands, stats, e_inc, e_rep);
    // Replace the entire prefix, including hits that fall below the report
    // threshold. The untouched tail is disjoint from every saved global ID.
    hits.erase(hits.begin(), hits.begin() + saved.size());
    for (auto& h : rescored) {
        h.t_global_id = saved[h.t_global_id].hit.t_global_id;
        hits.push_back(std::move(h));
    }
    std::sort(hits.begin(), hits.end(), hit_order);
}

struct DbEdge {
    uint32_t member;
    float bitscore;
    double evalue;
    uint16_t c_beg, c_end, m_beg, m_end;
};

double domain_overlap(const Hit& rev, const DbEdge& e) {
    int ov = std::min(rev.q_end, e.c_end) - std::max(rev.q_beg, e.c_beg) + 1;
    int shorter = std::min(rev.q_end - rev.q_beg + 1, e.c_end - e.c_beg + 1);
    return shorter > 0 && ov * 10 >= shorter * 4 ? double(ov) / shorter : 0.0;
}

using Neighbors = std::vector<std::vector<DbEdge>>;

Candidates scan_profiles(const std::vector<QueryProfile>& profiles, const TargetChunk& db,
                         PrefilterOptions pre) {
    QueryIndex index;
    Candidates candidates;
    index.build(profiles, pre);
    index.search_chunk(db, profiles, pre, candidates);
    return candidates;
}

Neighbors profile_neighbors(const std::vector<QuerySeq>& targets, std::vector<QueryProfile>& t_profiles,
                            const TargetChunk& db, DbStats stats, int threads) {
    Neighbors edges(targets.size());
    Alignments previous(targets.size());
    for (int pass : {0, 1}) {
        // The index numbers its inputs densely. Keep the original target IDs
        // alongside them and move the matrices to avoid duplicating the index input.
        std::vector<uint32_t> active;
        std::vector<QueryProfile> batch;
        for (uint32_t i = 0; i < targets.size(); ++i) {
            if (pass && !t_profiles[i].has_profile) continue;
            active.push_back(i);
            batch.push_back(std::move(t_profiles[i]));
        }
        if (active.empty()) break;
        auto candidates = scan_profiles(batch, db, {threads, pass, 250, false, false, pass == 1});
        const double cutoff = pass ? 1e-3 : 2e-3;
        #pragma omp parallel for num_threads(threads) schedule(dynamic)
        for (size_t k = 0; k < active.size(); ++k) {
            const uint32_t i = active[k];
            auto& profile = t_profiles[i];
            profile = std::move(batch[k]);
            std::vector<Hit> found;
            std::vector<ProfileAlign> aligns;
            score_chunk_candidates(profile, targets[i], db, candidates[k], stats,
                                   false, true, cutoff, cutoff, found, aligns);
            auto usable = [&](const auto& a) {
                return db.names[a.t_global_id] != targets[i].name && a.cbs_adj <= 0.25 * a.bitscore;
            };
            std::erase_if(aligns, [&](const auto& a) { return !usable(a); });
            if (pass) {
                std::ranges::move(previous[i], std::back_inserter(aligns));
                keep_best_by_id(aligns, &ProfileAlign::t_global_id, alignment_order);
            }
            if (!aligns.empty()) profile = build_next_profile(targets[i], profile, aligns);
            if (!profile.has_profile) continue;
            if (!pass) previous[i] = std::move(aligns);
            for (const auto& h : found) {
                if (h.evalue <= 1e-4 && usable(h))
                    edges[i].push_back({uint32_t(h.t_global_id), float(h.bitscore), h.evalue,
                                        h.q_beg, h.q_end, h.t_beg, h.t_end});
            }
            if (pass) keep_best_by_id(edges[i], &DbEdge::member, [](const DbEdge& a, const DbEdge& b) {
                return a.bitscore > b.bitscore;
            });
        }
    }
    return edges;
}

struct TargetProfiles {
    std::vector<QueryProfile> profiles;
    std::vector<int> mapping;
};

TargetProfiles score_target_profiles(const std::vector<QuerySeq>& queries,
                                     const std::vector<QueryProfile>& profiles, const TargetChunk& db,
                                     DbStats stats, const SearchOptions& opts, Hits& hits) {
    constexpr size_t budget = 24'000;
    std::vector<uint32_t> ids;
    std::vector<int> mapping(db.count, -1);
    for (size_t rank = 0; rank < 200 && ids.size() < budget; ++rank) {
        for (const auto& row : hits) {
            if (rank >= row.size()) continue;
            uint32_t t = row[rank].t_global_id;
            if (mapping[t] >= 0) continue;
            mapping[t] = ids.size();
            ids.push_back(t);
            if (ids.size() == budget) break;
        }
    }
    if (ids.empty()) return {};
    std::vector<QuerySeq> targets(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        targets[i] = db_query(db, ids[i]);
        targets[i].id = i;
    }
    auto t_profiles = initial_profiles(targets, opts.threads);
    auto edges = profile_neighbors(targets, t_profiles, db, stats, opts.threads);
    // Neither reverse scoring nor profile comparison may boost an isolated target.
    for (size_t i = 0; i < ids.size(); ++i)
        if (!t_profiles[i].has_profile) mapping[ids[i]] = -1;

    TargetChunk qchunk;
    std::vector<std::vector<Candidate>> rev_cands(ids.size());
    for (uint32_t q = 0; q < queries.size(); ++q) {
        append_sequence(qchunk, queries[q].name, queries[q].seq);
        for (size_t rank = 0; rank < std::min<size_t>(500, hits[q].size()); ++rank) {
            int ti = mapping[hits[q][rank].t_global_id];
            if (ti >= 0) rev_cands[ti].push_back({uint32_t(ti), q, 100, 0});
        }
    }
    Hits rev_hits(ids.size());
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t i = 0; i < ids.size(); ++i) {
        if (rev_cands[i].empty()) continue;
        rev_hits[i] = score_forward_pairs(t_profiles[i], targets[i], qchunk, rev_cands[i],
                                          stats, 1e-3, opts.evalue_report);
    }

    // Group by query in selection order. Only the original top 500 can
    // supply a reverse score, so new neighbors never propagate in turn.
    std::vector<std::vector<std::pair<uint32_t, const Hit*>>> by_query(queries.size());
    for (uint32_t i = 0; i < ids.size(); ++i)
        for (const auto& rh : rev_hits[i])
            by_query[rh.t_global_id].emplace_back(i, &rh);
    #pragma omp parallel num_threads(opts.threads)
    {
        std::vector<int> slot(db.count, -1);
        #pragma omp for schedule(dynamic)
        for (size_t q = 0; q < queries.size(); ++q) {
            auto& row = hits[q];
            if (by_query[q].empty()) continue;
            for (size_t k = 0; k < row.size(); ++k) slot[row[k].t_global_id] = k;
            const double space = double(std::max(1, queries[q].eff_len)) * stats.total_res;
            for (auto [i, rh] : by_query[q]) {
                auto update = [&](uint32_t t, double bits, uint16_t beg, uint16_t end) {
                    if (slot[t] < 0) {
                        slot[t] = row.size();
                        row.push_back({t, db.names[t]});
                    }
                    auto& h = row[slot[t]];
                    if (bits <= h.bitscore) return;
                    h.bitscore = bits;
                    h.evalue = std::clamp(space * std::exp2(-bits), 1e-300, 1e6);
                    h.q_beg = rh->t_beg;
                    h.q_end = rh->t_end;
                    h.t_beg = beg;
                    h.t_end = end;
                };
                // Convert reverse bitscore from query-length to target-length normalization.
                const double rev_bits = std::max(
                    0.0, rh->bitscore + std::log2(std::max(1.0, double(queries[q].seq.size())) /
                                                  std::max(1.0, double(db.seq_len(ids[i])))));
                update(ids[i], rev_bits, rh->q_beg, rh->q_end);
                if (rh->evalue > 5e-3) continue;
                for (const auto& e : edges[i]) {
                    if (db.names[e.member] == queries[q].name) continue;
                    double overlap = domain_overlap(*rh, e);
                    double bits = 0.88 * std::min(rev_bits, double(e.bitscore)) * overlap;
                    if (bits >= 22.0) update(e.member, bits, e.m_beg, e.m_end);
                }
            }
            for (const auto& h : row) slot[h.t_global_id] = -1;
            std::sort(row.begin(), row.end(), hit_order);
            if (row.size() > size_t(opts.max_hits)) row.resize(opts.max_hits);
        }
    }
    rescore_profile_profile(profiles, t_profiles, mapping, stats, opts.threads, hits);
    for (auto& row : hits) std::sort(row.begin(), row.end(), hit_order);
    return {std::move(t_profiles), std::move(mapping)};
}

void enrich_top_targets(const std::vector<QuerySeq>& queries, std::vector<QueryProfile>& profiles,
                        const TargetChunk& db, DbStats stats, const SearchOptions& opts,
                        Hits& hits, Alignments& last_aligns) {
    constexpr double inclusion = 1e-2;
    std::vector<size_t> pre_confident(queries.size(), 0);
    for (uint32_t q = 0; q < queries.size(); ++q) {
        for (const auto& h : hits[q]) {
            if (h.evalue > inclusion) break;
            if (h.target_name != queries[q].name) ++pre_confident[q];
        }
    }
    auto [t_profiles, mapping] = score_target_profiles(queries, profiles, db, stats, opts, hits);
    std::vector<uint32_t> awakened;
    for (uint32_t q = 0; q < queries.size(); ++q) {
        size_t confident = 0;
        for (const auto& h : hits[q]) {
            if (h.evalue > inclusion) break;
            if (h.target_name != queries[q].name) ++confident;
        }
        if (!confident) continue;
        if (!profiles[q].has_profile || confident >= pre_confident[q] + 2) awakened.push_back(q);
    }
    if (awakened.empty()) return;

    std::vector<QueryProfile> aw_profiles(awakened.size());
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t k = 0; k < awakened.size(); ++k) {
        const uint32_t q = awakened[k];
        std::vector<Candidate> seeds;
        std::unordered_map<uint64_t, double> enriched;
        for (const auto& h : hits[q]) {
            if (h.evalue > inclusion || seeds.size() == 250) break;
            if (h.target_name == queries[q].name) continue;
            seeds.push_back({q, uint32_t(h.t_global_id)});
            enriched.emplace(h.t_global_id, h.evalue);
        }
        std::vector<Hit> ignored;
        std::vector<ProfileAlign> traced;
        score_chunk_candidates(profiles[q], queries[q], db, seeds, stats, false, true,
                               1e2, 1e2, ignored, traced);
        // Borrow only the enriched confidence. Bias and bits come from the
        // actual trace so profile selection can still reject biased matches.
        for (auto& a : traced) a.evalue = std::min(a.evalue, enriched.at(a.t_global_id));
        auto& merged = last_aligns[q];
        std::ranges::move(traced, std::back_inserter(merged));
        keep_best_by_id(merged, &ProfileAlign::t_global_id, alignment_order);
        aw_profiles[k] = build_next_profile(queries[q], profiles[q], merged);
    }

    size_t kept = 0;
    for (size_t k = 0; k < awakened.size(); ++k) {
        if (!aw_profiles[k].has_profile) continue;
        if (kept != k) {
            awakened[kept] = awakened[k];
            aw_profiles[kept] = std::move(aw_profiles[k]);
        }
        ++kept;
    }
    awakened.resize(kept);
    aw_profiles.resize(kept);
    if (awakened.empty()) return;

    auto candidates = scan_profiles(aw_profiles, db, {opts.threads, 4, 5000, true, true, false});
    Hits aw_hits(awakened.size());
    #pragma omp parallel for num_threads(opts.threads) schedule(dynamic)
    for (size_t k = 0; k < awakened.size(); ++k) {
        const uint32_t q = awakened[k];
        auto& row = aw_hits[k];
        std::vector<ProfileAlign> ignored;
        score_chunk_candidates(aw_profiles[k], queries[q], db, candidates[k], stats, true,
                               false, inclusion, opts.evalue_report, row, ignored);
        std::erase_if(row, [&](const Hit& h) { return h.target_name == queries[q].name; });
        for (auto& h : row) sanitize(h);
        keep_best_by_id(row, &Hit::t_global_id, hit_order);
        std::sort(row.begin(), row.end(), hit_order);
        if (row.size() > size_t(opts.max_hits)) row.resize(opts.max_hits);
    }
    rescore_profile_profile(aw_profiles, t_profiles, mapping, stats, opts.threads, aw_hits);
    for (size_t k = 0; k < awakened.size(); ++k) {
        const uint32_t q = awakened[k];
        auto& row = aw_hits[k];
        std::ranges::move(hits[q], std::back_inserter(row));
        keep_best_by_id(row, &Hit::t_global_id, hit_order);
        std::sort(row.begin(), row.end(), hit_order);
        if (row.size() > size_t(opts.max_hits)) row.resize(opts.max_hits);
        profiles[q] = std::move(aw_profiles[k]);
        hits[q] = std::move(row);
    }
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

void run(const char* query_path, const char* db_path, const char* out_path, const SearchOptions& opts) {
    const int threads = opts.threads;
    auto queries = load_queries(query_path, threads);
    TargetStream stream(db_path, opts.chunk_bytes, threads);
    auto stats = stream.scan_stats();
    uint64_t total_q_aa = 0;
    for (const auto& q : queries) total_q_aa += q.seq.size();
    const bool use_msv = stats.n_seqs <= 300'000 &&
                         stats.total_res <= 12'000'000'000'000ULL / std::max<uint64_t>(1, total_q_aa);
    const bool compact = !use_msv && stats.n_seqs > 2'000'000;
    const bool sensitive = use_msv || (!compact && uint64_t(queries.size()) * stats.n_seqs <= 600'000'000ULL);
    TargetChunk chunk;
    const bool resident = use_msv && stream.next_chunk(chunk) && chunk.count == stats.n_seqs;
    auto mapping = resident ? all_vs_all_mapping(queries, chunk) : std::vector<int>{};
    const bool all_vs_all = !mapping.empty();
    const bool enrich = resident && !all_vs_all && chunk.count <= 200'000 &&
                        stats.total_res <= 100'000'000;
    const int iterations = compact ? 3 : 4;
    auto profiles = initial_profiles(queries, threads);
    Hits hits(queries.size());
    Alignments last_aligns;
    for (int iter = 0; iter < iterations; ++iter) {
        const bool last = iter + 1 == iterations;
        const bool collect = !last || all_vs_all || enrich;
        const int msv_cap = all_vs_all
            ? std::min(last ? 800 : 500, std::max(400, int(stats.n_seqs / 18)))
            : (last ? 6000 : 4500);
        const int seed_cap = !compact ? (last ? 6000 : 4500)
                           : stats.n_seqs <= 8'000'000 ? (last ? 3200 : 2200)
                                                      : (last ? 1800 : (iter == 0 ? 1200 : 1400));
        const int cap = use_msv ? msv_cap : seed_cap;
        const double e_inc = use_msv ? (iter < 2 ? 0.03 : 0.01) : (iter == 0 ? 1e-3 : 5e-4);
        const double e_rep = last ? opts.evalue_report : e_inc;
        PrefilterOptions pre{threads, iter, cap, sensitive, use_msv, compact};
        QueryIndex index;
        index.build(profiles, pre);
        if (!resident) stream.reset();
        Alignments aligns(queries.size());
        std::vector<std::vector<SavedHit>> saved(last && !resident ? queries.size() : 0);
        std::vector<std::vector<Candidate>> candidates;
        while (resident || stream.next_chunk(chunk)) {
            index.search_chunk(chunk, profiles, pre, candidates);
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q) {
                if (candidates[q].empty()) continue;
                std::vector<Hit> found;
                std::vector<ProfileAlign> traces;
                score_chunk_candidates(profiles[q], queries[q], chunk, candidates[q], stats,
                                       last && resident, collect, e_inc, e_rep, found, traces);
                if (last) {
                    std::erase_if(found, [&](const Hit& h) { return h.target_name == queries[q].name; });
                    for (auto& h : found) sanitize(h);
                    merge_top(hits[q], found, opts.max_hits, hit_order);
                    if (!resident) save_top_hits(hits[q], chunk, saved[q]);
                }
                if (collect) {
                    remove_self_alignments(traces, chunk, queries[q].name);
                    merge_top(aligns[q], traces, max_alignments, alignment_order);
                }
            }
            if (resident) break;
        }
        if (last && !resident) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q)
                rescore_global_top(profiles[q], queries[q], saved[q], stats, e_inc, e_rep, hits[q]);
        }
        if (collect) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic)
            for (size_t q = 0; q < queries.size(); ++q)
                profiles[q] = build_next_profile(queries[q], profiles[q], aligns[q]);
        }
        if (last && enrich) last_aligns = std::move(aligns);
    }
    if (all_vs_all)
        rescore_profile_profile(profiles, profiles, mapping, stats, threads, hits);
    else if (enrich)
        enrich_top_targets(queries, profiles, chunk, stats, opts, hits, last_aligns);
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
        crestsearch::run(argv[1], argv[2], argv[3], {std::min(threads, omp_get_num_procs())});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "crestsearch: %s\n", e.what());
        return 1;
    }
    return 0;
}
