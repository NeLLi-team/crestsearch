// Tests for the alignment and profile layer on synthetic proteins (fixed seeds).
#include "common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>

using namespace crestsearch;
using Sequence = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

namespace crestsearch::detail {
struct LocalAlignment {
    int score = 0;
    int q_beg = -1;
    int q_end = -1;
    int t_beg = -1;
    int t_end = -1;
};
LocalAlignment sw_profile_avx2(const QueryProfile& prof, const uint8_t* target, int tlen, bool with_starts);
}  // namespace crestsearch::detail

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

std::mt19937 rng(20251225);

double uniform() { return std::uniform_real_distribution<>(0.0, 1.0)(rng); }

uint8_t background() {
    static std::discrete_distribution<int> d(BG_FREQ.begin(), BG_FREQ.end());
    return static_cast<uint8_t>(d(rng));
}

Sequence random_sequence(int len) {
    Sequence s(static_cast<size_t>(len));
    for (auto& a : s) a = background();
    return s;
}

// A different residue drawn from the BLOSUM62 substitution distribution of `a`.
uint8_t substitute(uint8_t a) {
    std::array<double, AA_ALPHA> w{};
    for (size_t b = 0; b < w.size(); ++b) w[b] = b == a ? 0.0 : BG_FREQ[b] * std::exp(B62_LAMBDA_UNGAPPED * BLOSUM62[a][b]);
    return static_cast<uint8_t>(std::discrete_distribution<int>(w.begin(), w.end())(rng));
}

Sequence evolve(const Sequence& s, double identity) {
    Sequence out = s;
    for (auto& a : out) {
        if (uniform() >= identity) a = substitute(a);
    }
    return out;
}

Sequence concat(std::initializer_list<Sequence> parts) {
    Sequence out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

QuerySeq make_query(const Sequence& s, uint32_t id = 0) {
    return {id, "q" + std::to_string(id), s, static_cast<int>(s.size())};
}

TargetChunk make_chunk(const std::vector<Sequence>& seqs) {
    TargetChunk c;
    c.count = static_cast<uint32_t>(seqs.size());
    c.offsets.push_back(0);
    for (size_t i = 0; i < seqs.size(); ++i) {
        c.names.push_back("t" + std::to_string(i));
        c.seq_data.insert(c.seq_data.end(), seqs[i].begin(), seqs[i].end());
        c.offsets.push_back(c.seq_data.size());
    }
    return c;
}

std::vector<Candidate> all_candidates(const TargetChunk& c) {
    std::vector<Candidate> out(c.count);
    for (uint32_t i = 0; i < c.count; ++i) out[i].local_t_id = i;
    return out;
}

ProfileAlign make_align(uint64_t id, const Sequence& row, double evalue, double bits) {
    ProfileAlign a;
    a.t_global_id = id;
    a.evalue = evalue;
    a.bitscore = bits;
    a.aligned_t = row;
    a.ins_after.assign(row.size(), 0);
    return a;
}

std::vector<double> bits_by_target(const std::vector<Hit>& hits, size_t n) {
    std::vector<double> bits(n, 0.0);
    for (const Hit& h : hits) bits[h.t_global_id] = h.bitscore;
    return bits;
}

// Textbook recurrence with the gap model documented in align_sw.cpp.
int scalar_sw(const QueryProfile& prof, const Sequence& t) {
    const size_t len = static_cast<size_t>(prof.len);
    std::vector<int> h(len, 0), e(len, 0);
    int best = 0;
    for (uint8_t b : t) {
        const int aa = std::min<int>(b & AA_CODE_MASK, AA_X);
        int diag = 0, up = 0, f = 0;
        for (size_t p = 0; p < len; ++p) {
            int s = prof.pssm_row(static_cast<int>(p))[aa];
            if (b & MASK_BIT) s = std::min(s, 0);
            f = std::max(0, std::max(f, up - prof.gap_open[p]) - prof.gap_ext[p]);
            const int cur = std::max({0, diag + s, e[p], f});
            e[p] = std::max(0, std::max(e[p], cur - prof.gap_open[p]) - prof.gap_ext[p]);
            diag = h[p];
            h[p] = up = cur;
            best = std::max(best, cur);
        }
    }
    return best;
}

void test_sw_equality() {
    for (int trial = 0; trial < 600; ++trial) {
        const int qlen = 1 + static_cast<int>(rng() % 200);
        Sequence q = random_sequence(qlen);
        for (auto& a : q) if (uniform() < 0.05) a |= MASK_BIT;
        QueryProfile prof = init_blosum_profile(make_query(q));
        for (auto& g : prof.gap_open) g = static_cast<int8_t>(4 + rng() % 24);
        for (auto& g : prof.gap_ext) g = static_cast<int8_t>(1 + rng() % 4);
        Sequence t = trial % 2 ? random_sequence(1 + static_cast<int>(rng() % 300)) : evolve(q, 0.5);
        for (auto& a : t) a &= AA_CODE_MASK;
        if (trial % 2 == 0 && t.size() > 20) {
            t.erase(t.begin() + 8, t.begin() + 8 + static_cast<int>(rng() % 6));
            const Sequence ins = random_sequence(static_cast<int>(rng() % 6));
            t.insert(t.begin() + static_cast<long>(t.size() / 2), ins.begin(), ins.end());
        }
        for (auto& a : t) if (uniform() < 0.05) a |= MASK_BIT;
        const int expected = scalar_sw(prof, t);
        const int tlen = static_cast<int>(t.size());
        const auto fast = detail::sw_profile_avx2(prof, t.data(), tlen, false);
        const auto starts = detail::sw_profile_avx2(prof, t.data(), tlen, true);
        CHECK(fast.score == expected);
        CHECK(starts.score == expected);
        CHECK(fast.q_end == starts.q_end && fast.t_end == starts.t_end);
        if (expected > 0) CHECK(starts.q_beg <= starts.q_end && starts.t_beg <= starts.t_end);
    }
    std::puts("ok  SW kernel equals the scalar recurrence (600 pairs)");
}

Sequence biased_region(int len) {
    constexpr std::array<uint8_t, 4> pool = {6, 3, 11, 5};  // E D K Q
    Sequence s(static_cast<size_t>(len));
    for (auto& a : s) a = uniform() < 0.8 ? pool[rng() % pool.size()] : background();
    return s;
}

void test_bias_traps() {
    constexpr int kPerClass = 60;
    std::array<double, 3> total{};  // homologs, single-region traps, repeat traps
    double best_trap = 0.0, best_repeat = 0.0, weakest_homolog = 1e9;
    double identity = 0.0;
    for (int rep = 0; rep < 5; ++rep) {
        const Sequence query = concat({random_sequence(120), biased_region(60), random_sequence(120)});
        std::vector<Sequence> targets;
        for (int i = 0; i < kPerClass; ++i) targets.push_back(evolve(query, 0.22));
        for (int i = 0; i < kPerClass; ++i) {
            targets.push_back(concat({random_sequence(100), biased_region(40 + i % 41), random_sequence(100)}));
        }
        for (int i = 0; i < kPerClass; ++i) {
            Sequence t = random_sequence(40);
            for (int r = 0; r < 5; ++r) t = concat({t, biased_region(60), random_sequence(30)});
            targets.push_back(t);
        }
        for (int i = 0; i < kPerClass; ++i) {
            int same = 0;
            for (size_t p = 0; p < query.size(); ++p) same += query[p] == targets[static_cast<size_t>(i)][p];
            identity += static_cast<double>(same) / static_cast<double>(query.size());
        }
        const QuerySeq q = make_query(query);
        const TargetChunk chunk = make_chunk(targets);
        std::vector<Hit> hits;
        std::vector<ProfileAlign> aligns;
        score_chunk_candidates(init_blosum_profile(q), q, chunk, all_candidates(chunk), {30000, 10'000'000},
                               true, true, 1e-2, 1e6, hits, aligns);
        const auto bits = bits_by_target(hits, targets.size());
        for (size_t i = 0; i < kPerClass; ++i) {
            weakest_homolog = std::min(weakest_homolog, bits[i]);
            best_trap = std::max(best_trap, bits[kPerClass + i]);
            best_repeat = std::max(best_repeat, bits[2 * kPerClass + i]);
            for (size_t c = 0; c < 3; ++c) total[c] += bits[c * kPerClass + i] / (5 * kPerClass);
        }
        for (const ProfileAlign& a : aligns) CHECK(a.t_global_id < kPerClass);
    }
    std::printf("    homolog identity %.3f, mean %.1f, weakest %.1f bits\n", identity / (5 * kPerClass), total[0], weakest_homolog);
    std::printf("    single-region traps mean %.1f, best %.1f; repeat traps mean %.1f, best %.1f bits\n",
                total[1], best_trap, total[2], best_repeat);
    // The best of 600 traps stays 16-fold (4 bits) in E-value below the weakest of 300 homologs,
    // and is not significant in a search space of 3e9.
    CHECK(std::max(best_trap, best_repeat) < weakest_homolog - 4.0);
    CHECK(3e9 * std::exp2(-std::max(best_trap, best_repeat)) > 0.1);
    CHECK(std::max(total[1], total[2]) < 0.5 * total[0]);
    std::puts("ok  biased traps stay below 22%-identity homologs");
}

void test_candidate_cap() {
    const Sequence query = random_sequence(120);
    std::vector<Sequence> targets;
    for (int i = 0; i < 6000; ++i) targets.push_back(random_sequence(100));
    targets.push_back(evolve(query, 0.4));
    const QuerySeq q = make_query(query);
    const TargetChunk chunk = make_chunk(targets);
    std::vector<Hit> hits;
    std::vector<ProfileAlign> aligns;
    score_chunk_candidates(init_blosum_profile(q), q, chunk, all_candidates(chunk), {6001, 600'000},
                           true, false, 1e-2, 1e6, hits, aligns);
    CHECK(!hits.empty() && hits.size() <= 4500);
    CHECK(hits[0].t_global_id == 6000);
    std::puts("ok  at most 4500 hits per chunk are adjusted, best first");
}

void test_effective_number() {
    const Sequence query = random_sequence(200);
    const QuerySeq q = make_query(query);
    const QueryProfile start = init_blosum_profile(q);
    const auto mean = [](const QueryProfile& p, int beg, int end) {
        return std::accumulate(p.neff.begin() + beg, p.neff.begin() + end, 0.0) / (end - beg);
    };

    // 100 diverse homologs against 100 rows that form one 62% cluster.
    std::vector<ProfileAlign> diverse, cluster;
    const Sequence center = evolve(query, 0.4);
    for (int i = 0; i < 100; ++i) {
        diverse.push_back(make_align(static_cast<uint64_t>(i), evolve(query, 0.4), 1e-20, 90));
        cluster.push_back(make_align(static_cast<uint64_t>(i), evolve(center, 0.87), 1e-20, 90));
    }
    const QueryProfile rich = build_next_profile(q, start, diverse);
    const double n_diverse = mean(rich, 0, 200);
    const double n_cluster = mean(build_next_profile(q, start, cluster), 0, 200);
    std::printf("    M_eff: 100 diverse rows %.1f, 100 clustered rows %.1f\n", n_diverse, n_cluster);
    CHECK(n_diverse > 80.0 && n_diverse <= 101.0);
    CHECK(n_cluster < 5.0);
    // With many independent rows the profile follows the data, not the pseudocounts.
    double error = 0.0;
    for (int p = 0; p < 200; ++p) error += std::abs(rich.freq_row(p)[query[static_cast<size_t>(p)]] - 0.4);
    CHECK(error / 200 < 0.08);

    // Rows with a large bias share never enter the profile.
    for (auto& a : diverse) a.cbs_adj = 30.0f;
    CHECK(!build_next_profile(q, start, diverse).has_profile);

    // 2000 confident hits on domain A must not starve 60 weaker hits on domain B.
    std::vector<ProfileAlign> domains;
    for (int i = 0; i < 2060; ++i) {
        const bool in_b = i >= 2000;
        Sequence row = evolve(query, 0.4);
        for (size_t p = 0; p < 200; ++p) if ((p >= 100) != in_b) row[p] = AA_OUTSIDE;
        domains.push_back(make_align(static_cast<uint64_t>(i), row, in_b ? 5e-4 : 1e-30, in_b ? 40 : 120));
    }
    const QueryProfile both = build_next_profile(q, start, domains);
    const double n_a = mean(both, 0, 85), n_b = mean(both, 115, 200);
    std::printf("    M_eff: crowded domain A %.1f, sparse domain B %.1f\n", n_a, n_b);
    CHECK(n_a > 150.0 && n_b > 50.0 && n_b <= 61.0);
    std::puts("ok  M_eff counts clusters and sparse domains keep their rows");
}

struct FamilySet {
    std::vector<QuerySeq> seqs;
    std::vector<int> family;
    std::vector<QueryProfile> profiles;
    std::vector<int> mapping;
    std::vector<std::vector<Hit>> hits;
    DbStats stats;
};

// Families of four remote members. A third of the columns is conserved. Each member has its own
// homologs, half of them close and half as remote as the other members, to build its profile.
FamilySet make_families(int n_families) {
    constexpr int kMembers = 4, kLen = 160, kHomologs = 40;
    FamilySet set;
    std::vector<Sequence> all;
    std::vector<std::vector<ProfileAlign>> aligns;
    for (int f = 0; f < n_families; ++f) {
        const Sequence root = random_sequence(kLen);
        std::vector<bool> conserved(kLen);
        for (size_t p = 0; p < kLen; ++p) conserved[p] = uniform() < 0.33;
        const auto descend = [&](const Sequence& s, double slow, double fast) {
            Sequence out = s;
            for (size_t p = 0; p < kLen; ++p) {
                if (uniform() >= (conserved[p] ? slow : fast)) out[p] = conserved[p] ? substitute(out[p]) : background();
            }
            return out;
        };
        for (int m = 0; m < kMembers; ++m) {
            const Sequence member = descend(root, 0.60, 0.05);
            const uint32_t id = static_cast<uint32_t>(all.size());
            set.seqs.push_back(make_query(member, id));
            set.family.push_back(f);
            all.push_back(member);
            aligns.emplace_back();
            for (int h = 0; h < kHomologs; ++h) {
                const Sequence homolog = h % 2 ? descend(member, 0.75, 0.35) : descend(root, 0.60, 0.05);
                aligns.back().push_back(make_align(static_cast<uint64_t>(h), homolog, 1e-12, 60));
            }
        }
    }
    const TargetChunk chunk = make_chunk(all);
    set.stats = {chunk.count, chunk.seq_data.size()};
    set.mapping.resize(all.size());
    std::iota(set.mapping.begin(), set.mapping.end(), 0);
    set.hits.resize(all.size());
    const auto cands = all_candidates(chunk);
    for (size_t q = 0; q < all.size(); ++q) {
        set.profiles.push_back(build_next_profile(set.seqs[q], init_blosum_profile(set.seqs[q]), aligns[q]));
        std::vector<ProfileAlign> ignored;
        score_chunk_candidates(set.profiles[q], set.seqs[q], chunk, cands, set.stats, true, false,
                               1e-2, 1e6, set.hits[q], ignored);
        std::erase_if(set.hits[q], [q](const Hit& h) { return h.t_global_id == q; });
    }
    return set;
}

// Mean fraction of family members ranked before the first unrelated target.
double auc1(const FamilySet& set, const std::vector<std::vector<Hit>>& hits) {
    double total = 0.0;
    for (size_t q = 0; q < hits.size(); ++q) {
        for (const Hit& h : hits[q]) {
            if (set.family[h.t_global_id] != set.family[q]) break;
            total += 1.0 / 3.0;
        }
    }
    return total / static_cast<double>(hits.size());
}

bool same_hits(const std::vector<std::vector<Hit>>& a, const std::vector<std::vector<Hit>>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
        return std::equal(x.begin(), x.end(), y.begin(), y.end(), [](const Hit& s, const Hit& t) {
            return s.t_global_id == t.t_global_id && s.evalue == t.evalue && s.bitscore == t.bitscore &&
                   s.q_beg == t.q_beg && s.q_end == t.q_end && s.t_beg == t.t_beg && s.t_end == t.t_end;
        });
    });
}

void test_profile_profile() {
    const FamilySet set = make_families(40);
    size_t pairs = 0;
    for (const auto& list : set.hits) pairs += std::min<size_t>(list.size(), 250);

    auto rescored = set.hits;
    const auto begin = Clock::now();
    rescore_profile_profile(set.profiles, set.profiles, set.mapping, set.stats, 1, rescored);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    const double before = auc1(set, set.hits), after = auc1(set, rescored);
    std::printf("    AUC1 %.4f -> %.4f; %.3f ms per pair of 160 x 160 (%zu pairs)\n",
                before, after, ms / static_cast<double>(pairs), pairs);
    CHECK(after > before);
    CHECK(ms / static_cast<double>(pairs) < 0.5);
    std::puts("ok  profile-profile rescoring raises AUC1 within the time budget");

    auto threaded = set.hits;
    rescore_profile_profile(set.profiles, set.profiles, set.mapping, set.stats, 4, threaded);
    CHECK(same_hits(rescored, threaded));

    // Without homologs on either side the sequence score stays.
    std::vector<QueryProfile> bare = set.profiles;
    for (auto& p : bare) std::fill(p.neff.begin(), p.neff.end(), 1.0f);
    auto untouched = set.hits;
    rescore_profile_profile(bare, bare, set.mapping, set.stats, 4, untouched);
    CHECK(same_hits(set.hits, untouched));
    std::puts("ok  rescoring is equal on 1 and 4 threads and skips empty profiles");
}

void test_search_determinism() {
    std::vector<QuerySeq> queries;
    std::vector<Sequence> targets;
    for (uint32_t q = 0; q < 16; ++q) {
        queries.push_back(make_query(random_sequence(150), q));
        for (int i = 0; i < 40; ++i) targets.push_back(evolve(queries.back().seq, 0.3 + 0.01 * i));
    }
    const TargetChunk chunk = make_chunk(targets);
    const auto cands = all_candidates(chunk);
    const DbStats stats{chunk.count, chunk.seq_data.size()};
    const auto run = [&](int threads) {
        std::vector<std::vector<Hit>> hits(queries.size());
        std::vector<QueryProfile> profiles(queries.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic)
        for (size_t q = 0; q < queries.size(); ++q) {
            std::vector<ProfileAlign> aligns, ignored;
            const QueryProfile first = init_blosum_profile(queries[q]);
            score_chunk_candidates(first, queries[q], chunk, cands, stats, false, true, 1e-2, 1e6, hits[q], aligns);
            profiles[q] = build_next_profile(queries[q], first, aligns);
            score_chunk_candidates(profiles[q], queries[q], chunk, cands, stats, true, false, 1e-2, 1e6, hits[q], ignored);
        }
        return std::pair{hits, profiles};
    };
    const auto [hits1, prof1] = run(1);
    const auto [hits4, prof4] = run(4);
    CHECK(same_hits(hits1, hits4));
    for (size_t q = 0; q < queries.size(); ++q) {
        CHECK(prof1[q].has_profile);
        CHECK(prof1[q].pssm == prof4[q].pssm && prof1[q].freq == prof4[q].freq && prof1[q].neff == prof4[q].neff);
    }
    std::puts("ok  search and profile construction are equal on 1 and 4 threads");
}

}  // namespace

int main() {
    test_sw_equality();
    test_bias_traps();
    test_candidate_cap();
    test_effective_number();
    test_profile_profile();
    test_search_determinism();
    std::puts("all part 2 tests passed");
}
