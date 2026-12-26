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
float fast_logf(float x);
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
    a &= AA_CODE_MASK;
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

void test_fast_log() {
    double worst = 0.0;
    for (double e = -4.0; e <= 4.0; e += 1e-5) {
        const float x = static_cast<float>(std::pow(10.0, e));
        worst = std::max(worst, std::abs(static_cast<double>(detail::fast_logf(x)) - std::log(static_cast<double>(x))));
    }
    std::printf("    fast_logf: largest error %.1e over 1e-4..1e4\n", worst);
    CHECK(worst < 1e-4);
    std::puts("ok  fast logarithm");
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
    constexpr int kPerClass = 60, kReps = 10;
    std::array<double, 3> total{};  // homologs, single-region traps, repeat traps
    std::array<std::vector<double>, 3> scores;
    int trap_rows = 0;
    double identity = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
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
            for (size_t c = 0; c < 3; ++c) {
                total[c] += bits[c * kPerClass + i] / (kReps * kPerClass);
                scores[c].push_back(bits[c * kPerClass + i]);
            }
        }
        for (const ProfileAlign& a : aligns) trap_rows += a.t_global_id >= kPerClass;
    }
    // Extremes of random proteins depend on the seed, so compare the tails of the classes.
    for (auto& v : scores) std::sort(v.begin(), v.end());
    const auto quantile = [&](size_t c, double f) { return scores[c][static_cast<size_t>(f * static_cast<double>(scores[c].size() - 1))]; };
    const double homolog = quantile(0, 0.02), trap = quantile(1, 0.98), repeat = quantile(2, 0.98);
    std::printf("    homolog identity %.3f, mean %.1f, lowest 2%% %.1f bits\n", identity / (kReps * kPerClass), total[0], homolog);
    std::printf("    single-region traps mean %.1f, highest 2%% %.1f; repeat traps mean %.1f, highest 2%% %.1f bits\n",
                total[1], trap, total[2], repeat);
    std::printf("    traps collected for the profile: %d of %d\n", trap_rows, 2 * kReps * kPerClass);
    CHECK(std::max(trap, repeat) < homolog - 10.0);
    CHECK(std::max(total[1], total[2]) < 0.25 * total[0]);
    CHECK(trap_rows <= 2 * kReps * kPerClass / 100);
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
    // The data weight saturates: at M_eff = 100 it is 21.6 against 12 for the pseudocounts (64%).
    double observed = 0.0, kept = 0.0;
    for (size_t p = 0; p < 200; ++p) {
        for (size_t b = 0; b < AA_ALPHA; ++b) {
            double seen = query[p] == b;
            for (const auto& a : diverse) seen += a.aligned_t[p] == b;
            const double excess = seen / 101.0 - BG_FREQ[b];
            observed += excess * excess;
            kept += excess * (rich.freq_row(static_cast<int>(p))[b] - BG_FREQ[b]);
        }
    }
    std::printf("    profile keeps %.2f of the observed signal at M_eff 100\n", kept / observed);
    CHECK(kept / observed > 0.60 && kept / observed < 0.90);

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

// Mean bits of remote targets under a profile.
double mean_bits(const QueryProfile& prof, const QuerySeq& q, const std::vector<Sequence>& targets) {
    const TargetChunk chunk = make_chunk(targets);
    std::vector<Hit> hits;
    std::vector<ProfileAlign> ignored;
    score_chunk_candidates(prof, q, chunk, all_candidates(chunk), {1000, 200'000}, true, false, 1e-2, 1e6, hits, ignored);
    const auto bits = bits_by_target(hits, targets.size());
    return std::accumulate(bits.begin(), bits.end(), 0.0) / static_cast<double>(bits.size());
}

// A deep diverse family must sharpen the profile. Many close homologs must not narrow it so
// much that remote targets are lost.
void test_profile_drift() {
    double single = 0.0, deep = 0.0, close = 0.0;
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        const Sequence root = random_sequence(200);
        const Sequence query = evolve(root, 0.5);
        std::vector<Sequence> remote;
        for (int i = 0; i < 40; ++i) remote.push_back(evolve(root, 0.4));
        std::vector<ProfileAlign> deep_rows, close_rows;
        for (uint64_t i = 0; i < 150; ++i) {
            deep_rows.push_back(make_align(i, evolve(root, 0.4), 1e-12, 60));
            close_rows.push_back(make_align(i, evolve(query, 0.75), 1e-60, 250));
        }
        const QuerySeq q = make_query(query);
        const QueryProfile start = init_blosum_profile(q);
        single += mean_bits(start, q, remote) / kReps;
        deep += mean_bits(build_next_profile(q, start, deep_rows), q, remote) / kReps;
        close += mean_bits(build_next_profile(q, start, close_rows), q, remote) / kReps;
    }
    std::printf("    remote targets: single sequence %.1f, deep family %.1f, close homologs only %.1f bits\n",
                single, deep, close);
    CHECK(deep > 1.2 * single);
    // 150 rows at 75% identity still cost some remote signal. An uncapped data weight against 6 pseudocounts
    // keeps 45%.
    CHECK(close > 0.55 * single);
    std::puts("ok  deep families gain and close homologs leave most of the remote signal");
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
            const Sequence member = descend(root, 0.42, 0.05);
            const uint32_t id = static_cast<uint32_t>(all.size());
            set.seqs.push_back(make_query(member, id));
            set.family.push_back(f);
            all.push_back(member);
            aligns.emplace_back();
            for (int h = 0; h < kHomologs; ++h) {
                const Sequence homolog = h % 2 ? descend(member, 0.75, 0.35) : descend(root, 0.42, 0.05);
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
    for (const auto& list : set.hits) pairs += std::min<size_t>(list.size(), 200);

    // A second copy of the profiles turns the all-vs-all graph steps off.
    const std::vector<QueryProfile> copy = set.profiles;
    auto rescored = set.hits;
    const auto begin = Clock::now();
    rescore_profile_profile(set.profiles, copy, set.mapping, set.stats, 1, rescored);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    auto linked = set.hits;
    rescore_profile_profile(set.profiles, set.profiles, set.mapping, set.stats, 1, linked);
    const double before = auc1(set, set.hits), after = auc1(set, rescored), graph = auc1(set, linked);
    std::printf("    AUC1 %.4f, rescored %.4f, with graph %.4f; %.3f ms per pair of 160 x 160 (%zu pairs)\n",
                before, after, graph, ms / static_cast<double>(pairs), pairs);
    CHECK(after > before);
    CHECK(graph > after - 0.01);
    CHECK(ms / static_cast<double>(pairs) < 0.5);
    std::puts("ok  profile-profile rescoring raises AUC1 within the time budget and the hit graph keeps it");

    auto threaded = set.hits;
    rescore_profile_profile(set.profiles, set.profiles, set.mapping, set.stats, 4, threaded);
    CHECK(same_hits(linked, threaded));

    // Queries without homologs profit from rich target profiles.
    std::vector<QueryProfile> bare;
    std::vector<std::vector<Hit>> bare_hits(set.seqs.size());
    std::vector<Sequence> all;
    for (const QuerySeq& q : set.seqs) all.push_back(q.seq);
    const TargetChunk chunk = make_chunk(all);
    for (size_t q = 0; q < all.size(); ++q) {
        bare.push_back(init_blosum_profile(set.seqs[q]));
        std::vector<ProfileAlign> ignored;
        score_chunk_candidates(bare[q], set.seqs[q], chunk, all_candidates(chunk), set.stats, true, false,
                               1e-2, 1e6, bare_hits[q], ignored);
        std::erase_if(bare_hits[q], [q](const Hit& h) { return h.t_global_id == q; });
    }
    auto one_sided = bare_hits;
    rescore_profile_profile(bare, set.profiles, set.mapping, set.stats, 4, one_sided);
    std::printf("    single-sequence queries, profile targets: AUC1 %.4f -> %.4f\n",
                auc1(set, bare_hits), auc1(set, one_sided));
    CHECK(!bare[0].has_profile && set.profiles[0].has_profile);
    CHECK(auc1(set, one_sided) > auc1(set, bare_hits));

    // Without homologs only the graph acts.
    auto bare_linked = bare_hits;
    rescore_profile_profile(bare, bare, set.mapping, set.stats, 4, bare_linked);
    std::printf("    single sequences only, with graph: AUC1 %.4f -> %.4f\n", auc1(set, bare_hits), auc1(set, bare_linked));

    // Without homologs on either side the sequence score stays.
    const std::vector<QueryProfile> bare_copy = bare;
    auto untouched = bare_hits;
    rescore_profile_profile(bare, bare_copy, set.mapping, set.stats, 4, untouched);
    CHECK(same_hits(bare_hits, untouched));
    std::puts("ok  rescoring works with one profile, skips pairs without any, and is equal on 1 and 4 threads");
}

// A chain A - B - C - D - E with 30% identity per step, plus proteins with domains D1+D2 where A
// matches D1 only. The direct hit A-B starts the propagation, so E needs all three hops.
void test_hit_graph() {
    constexpr int kReps = 20, kDecoys = 60, kLen = 160;
    double identity = 0.0, direct = 0.0, linked = 0.0;
    double worst_c = 1e9, best_d2 = 0.0, best_decoy = 0.0;
    int ranked_first = 0, crossed = 0;
    std::array<double, 2> far_bits{};  // D and E
    std::array<int, 2> far_first{};
    for (int rep = 0; rep < kReps; ++rep) {
        const Sequence a = random_sequence(kLen);
        const Sequence b = evolve(a, 0.30);
        const Sequence c = evolve(b, 0.30);
        const Sequence d = evolve(c, 0.30);
        const Sequence e = evolve(d, 0.30);
        const Sequence d2 = random_sequence(kLen);
        const Sequence chimera = concat({evolve(a, 0.45), evolve(d2, 0.6)});
        std::vector<Sequence> all = {a, b, c, chimera, evolve(chimera, 0.6), evolve(d2, 0.5), evolve(d2, 0.5), d, e};
        const size_t first_decoy = all.size();
        for (int i = 0; i < kDecoys; ++i) all.push_back(random_sequence(kLen));
        for (size_t p = 0; p < kLen; ++p) identity += (a[p] == c[p]) / static_cast<double>(kLen * kReps);

        const TargetChunk chunk = make_chunk(all);
        const DbStats stats{chunk.count, chunk.seq_data.size()};
        std::vector<int> mapping(all.size());
        std::iota(mapping.begin(), mapping.end(), 0);
        std::vector<QueryProfile> profiles;
        std::vector<std::vector<Hit>> hits(all.size());
        for (size_t q = 0; q < all.size(); ++q) {
            const QuerySeq seq = make_query(all[q], static_cast<uint32_t>(q));
            profiles.push_back(init_blosum_profile(seq));
            std::vector<ProfileAlign> ignored;
            score_chunk_candidates(profiles[q], seq, chunk, all_candidates(chunk), stats, true, false,
                                   1e-2, 1e6, hits[q], ignored);
            std::erase_if(hits[q], [q](const Hit& h) { return h.t_global_id == q; });
        }
        direct += bits_by_target(hits[0], all.size())[2] / kReps;
        // A has no hit on C or on the second two-domain protein, as after a failed prefilter. It
        // reaches the second one through the first, and may carry only D1 along.
        // The chain keeps only the hits between direct neighbors.
        constexpr std::array<std::array<size_t, 2>, 7> kRemoved = {
            {{0, 2}, {0, 4}, {0, 7}, {0, 8}, {1, 7}, {1, 8}, {2, 8}}};
        for (const auto& [x, y] : kRemoved) {
            std::erase_if(hits[x], [y](const Hit& h) { return h.t_global_id == y; });
            std::erase_if(hits[y], [x](const Hit& h) { return h.t_global_id == x; });
        }
        // Without a path to them, the D2-only proteins can gain the mutual bonus and nothing else.
        std::array<double, 2> limit{};
        for (size_t t = 0; t < 2; ++t) {
            limit[t] = 1.12 * std::max(bits_by_target(hits[0], all.size())[5 + t], bits_by_target(hits[5 + t], all.size())[0]);
        }
        auto threaded = hits;
        rescore_profile_profile(profiles, profiles, mapping, stats, 1, hits);
        rescore_profile_profile(profiles, profiles, mapping, stats, 4, threaded);
        CHECK(same_hits(hits, threaded));

        const auto bits = bits_by_target(hits[0], all.size());
        for (const Hit& h : hits[0]) CHECK(h.target_name == "t" + std::to_string(h.t_global_id));
        const double decoy = *std::max_element(bits.begin() + static_cast<long>(first_decoy), bits.end());
        linked += bits[2] / kReps;
        worst_c = std::min(worst_c, bits[2]);
        best_d2 = std::max({best_d2, bits[5], bits[6]});
        best_decoy = std::max(best_decoy, decoy);
        for (size_t t = 0; t < 2; ++t) crossed += bits[5 + t] > limit[t] + 1e-9;
        const double unrelated = std::max({decoy, bits[5], bits[6]});
        ranked_first += bits[2] > unrelated;
        for (size_t t = 0; t < 2; ++t) {
            far_bits[t] += bits[7 + t] / kReps;
            far_first[t] += bits[7 + t] > unrelated;
        }
    }
    std::printf("    A vs C: identity %.3f, direct %.1f bits, through B %.1f bits (lowest %.1f), above all unrelated in %d of %d\n",
                identity, direct, linked, worst_c, ranked_first, kReps);
    std::printf("    best D2-only protein %.1f bits, best decoy %.1f bits; raised by the graph: %d of %d\n",
                best_d2, best_decoy, crossed, 2 * kReps);
    std::printf("    A vs D %.1f bits, above all unrelated in %d of %d; A vs E %.1f bits, %d of %d\n",
                far_bits[0], far_first[0], kReps, far_bits[1], far_first[1], kReps);
    CHECK(ranked_first >= kReps * 9 / 10);
    CHECK(far_first[0] >= kReps * 9 / 10);
    CHECK(far_bits[1] > 20.0);
    CHECK(crossed <= 2 * kReps / 10);
    std::puts("ok  the hit graph recovers A-B-C-D and does not cross a two-domain protein");
}

// The mean database length sets the length adjustment. Changing n_seqs at a fixed total changes
// only that mean, so it isolates the adjustment.
void test_length_normalization() {
    // 110 + 110 candidates: all of them get a Forward score when it is on.
    constexpr int kPerLength = 110, kReps = 10, kShort = 150, kLong = 900;
    for (const bool use_forward : {false, true}) {
        double short_bits = 0.0, long_bits = 0.0;
        for (int rep = 0; rep < kReps; ++rep) {
            const QuerySeq q = make_query(random_sequence(150));
            std::vector<Sequence> targets;
            for (int i = 0; i < 2 * kPerLength; ++i) targets.push_back(random_sequence(i < kPerLength ? kShort : kLong));
            const TargetChunk chunk = make_chunk(targets);
            std::vector<Hit> hits;
            std::vector<ProfileAlign> ignored;
            score_chunk_candidates(init_blosum_profile(q), q, chunk, all_candidates(chunk),
                                   {chunk.count, chunk.seq_data.size()}, use_forward, false, 1e-2, 1e6, hits, ignored);
            const auto bits = bits_by_target(hits, targets.size());
            short_bits += std::accumulate(bits.begin(), bits.begin() + kPerLength, 0.0) / (kPerLength * kReps);
            long_bits += std::accumulate(bits.begin() + kPerLength, bits.end(), 0.0) / (kPerLength * kReps);
        }
        std::printf("    %s: random targets of 150 aa %.2f bits, of 900 aa %.2f bits (%.2f without adjustment)\n",
                    use_forward ? "Forward" : "SW     ", short_bits, long_bits, long_bits + std::log2(6.0));
        CHECK(long_bits < short_bits + 0.5);
        CHECK(long_bits > short_bits - 2.0);
    }

    // A short target gains exactly log2(avg / tlen) with and without Forward. A report limit just
    // above its adjusted E-value must not lose it, although its plain E-value is 10 times higher.
    int kept = 0, total = 0;
    for (int rep = 0; rep < 20; ++rep) {
        const QuerySeq q = make_query(random_sequence(150));
        std::vector<Sequence> targets;
        for (int i = 0; i < 10; ++i) {
            targets.push_back(evolve(Sequence(q.seq.begin() + 50, q.seq.begin() + 100), 0.5));
        }
        const TargetChunk chunk = make_chunk(targets);
        const QueryProfile prof = init_blosum_profile(q);
        const DbStats same_length{100'000, 5'000'000}, ten_times{10'000, 5'000'000};
        for (const bool use_forward : {false, true}) {
            const auto search = [&](const DbStats& stats, double e_report) {
                std::vector<Hit> hits;
                std::vector<ProfileAlign> ignored;
                score_chunk_candidates(prof, q, chunk, all_candidates(chunk), stats, use_forward, false, 1e-2, e_report, hits, ignored);
                return hits;
            };
            const auto plain = bits_by_target(search(same_length, 1e6), targets.size());
            for (const Hit& h : search(ten_times, 1e6)) {
                const double before = plain[h.t_global_id];
                if (before > 0.0) CHECK(std::abs(h.bitscore - before - std::log2(10.0)) < 1e-9);
                const auto strict = search(ten_times, h.evalue * 1.001);
                ++total;
                kept += std::any_of(strict.begin(), strict.end(), [&](const Hit& x) { return x.t_global_id == h.t_global_id; });
            }
        }
    }
    std::printf("    short homologs kept at their own E-value: %d of %d\n", kept, total);
    CHECK(total == 400 && kept == total);
    std::puts("ok  scores do not depend on target length and short homologs pass the raw filter");
}

// The two directions of a pair are charged for different targets, 3 bits apart here.
void test_reverse_length() {
    const std::vector<QueryProfile> profiles = {init_blosum_profile(make_query(random_sequence(100), 0)),
                                                init_blosum_profile(make_query(random_sequence(800), 1))};
    std::vector<std::vector<Hit>> hits(2);
    for (size_t q = 0; q < 2; ++q) {
        Hit h;
        h.t_global_id = 1 - q;
        h.target_name = "t" + std::to_string(1 - q);
        h.bitscore = q == 0 ? 40.0 : 50.0;
        h.q_end = h.t_end = 99;
        hits[q].push_back(h);
    }
    rescore_profile_profile(profiles, profiles, {0, 1}, {2, 900}, 1, hits);
    CHECK(std::abs(hits[0][0].bitscore - (47.0 + 0.12 * 40.0)) < 1e-9);
    CHECK(std::abs(hits[1][0].bitscore - (50.0 + 0.12 * 43.0)) < 1e-9);
    std::puts("ok  reverse scores are converted to the length of the forward target");
}

// An identical core followed by 60 columns that gain `rate` units each on average. Every block of
// 20 columns has its positive scores at its end, so a trimmed flank disappears completely.
void test_adaptive_trim() {
    constexpr uint8_t kAla = 0, kGly = 7, kSer = 15;  // A scores 8 with A, 2 with S and 0 with G
    constexpr size_t kCore = 80, kFlank = 60;
    const std::array<std::pair<double, Sequence>, 4> tails = {{{0.6, {kSer, kSer, kAla}},
                                                               {0.8, {kAla, kAla}},
                                                               {1.0, {kSer, kSer, kAla, kAla}},
                                                               {1.2, {kAla, kAla, kAla}}}};
    const Sequence core = random_sequence(kCore);
    const QuerySeq q = make_query(concat({core, Sequence(kFlank, kAla)}));
    std::vector<Sequence> targets;
    for (const auto& [rate, tail] : tails) {
        const Sequence block = concat({Sequence(20 - tail.size(), kGly), tail});
        targets.push_back(concat({core, block, block, block}));
    }
    const TargetChunk chunk = make_chunk(targets);
    const auto flank_kept = [&](uint64_t n_seqs) {
        std::vector<Hit> hits;
        std::vector<ProfileAlign> aligns;
        score_chunk_candidates(init_blosum_profile(q), q, chunk, all_candidates(chunk), {n_seqs, 60'000'000},
                               false, true, 1e-2, 1e6, hits, aligns);
        CHECK(aligns.size() == tails.size());
        std::array<bool, 4> kept{};
        for (const ProfileAlign& a : aligns) {
            CHECK(a.q_end == kCore - 1 || a.q_end == kCore + kFlank - 1);
            kept[a.t_global_id] = a.q_end > kCore;
        }
        return kept;
    };
    CHECK((flank_kept(300'000) == std::array{false, true, true, true}));   // 0.6 < tax < 0.8
    CHECK((flank_kept(300'001) == std::array{false, false, false, true})); // 1.0 < tax < 1.2
    std::puts("ok  the trim cost lies in 0.6-0.8 up to 300000 sequences and in 1.0-1.2 above");
}

// Time of the graph steps on an all-vs-all search of 13827 proteins: families of 60 with confident
// hits, and 200 chance hits per query. No profile is enriched, so no pair is realigned.
void test_graph_speed() {
    constexpr size_t kNodes = 13827, kFamily = 60, kChance = 200;
    std::vector<QueryProfile> profiles;
    std::vector<std::vector<Hit>> hits(kNodes);
    std::vector<int> mapping(kNodes);
    std::iota(mapping.begin(), mapping.end(), 0);
    const DbStats stats{kNodes, kNodes * 180};
    for (size_t q = 0; q < kNodes; ++q) {
        profiles.push_back(init_blosum_profile(make_query(random_sequence(180), static_cast<uint32_t>(q))));
        const auto add = [&](size_t t, double bits) {
            if (t == q || t >= kNodes) return;
            Hit h;
            h.t_global_id = t;
            h.target_name = "t" + std::to_string(t);
            h.bitscore = bits;
            h.evalue = 180.0 * static_cast<double>(stats.total_res) * std::exp2(-bits);
            h.q_end = h.t_end = 179;
            hits[q].push_back(std::move(h));
        };
        const size_t first = q / kFamily * kFamily;
        for (size_t t = first; t < first + kFamily; ++t) add(t, 28.0 + 60.0 * uniform());
        for (size_t i = 0; i < kChance; ++i) add(rng() % kNodes, 10.0 + 14.0 * uniform());
        std::sort(hits[q].begin(), hits[q].end(), [](const Hit& a, const Hit& b) { return a.evalue < b.evalue; });
    }
    const auto begin = Clock::now();
    rescore_profile_profile(profiles, profiles, mapping, stats, 8, hits);
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::printf("    graph steps on %zu proteins: %.2f s on 8 threads\n", kNodes, seconds);
    CHECK(seconds < 2.0);
    std::puts("ok  the hit graph stays within its time budget");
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
    test_fast_log();
    test_sw_equality();
    test_bias_traps();
    test_candidate_cap();
    test_effective_number();
    test_profile_drift();
    test_profile_profile();
    test_hit_graph();
    test_search_determinism();
    test_length_normalization();
    test_reverse_length();
    test_adaptive_trim();
    test_graph_speed();
    std::puts("all part 2 tests passed");
}
