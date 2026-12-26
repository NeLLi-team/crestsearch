#include "common.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

using namespace crestsearch;
using Clock = std::chrono::steady_clock;
using Sequence = std::vector<uint8_t>;

QueryProfile crestsearch::init_blosum_profile(const QuerySeq& q) {
    QueryProfile p;
    p.q_id = q.id;
    p.seq = q.seq;
    p.len = static_cast<int>(q.seq.size());
    p.eff_len = q.eff_len;
    for (auto aa : p.seq) {
        for (auto score : BLOSUM62[aa & AA_CODE_MASK]) {
            int s = score * PSSM_SCALE;
            p.pssm.push_back((aa & MASK_BIT) && s > 0 ? s / 2 : s);
        }
    }
    return p;
}

static Sequence encode(std::string_view letters) {
    Sequence seq;
    for (auto c : letters) seq.push_back(aa_to_code(c));
    return seq;
}

static size_t masked(const Sequence& seq) {
    return std::count_if(seq.begin(), seq.end(), [](auto aa) { return aa & MASK_BIT; });
}

static void test_mask() {
    for (auto motif : {"A", "RP", "YGC", "LEKIAQS", "EEEQQEQEQ", "ARNDCQEGHILKMFPSTWYVAGLQRPNSKY"}) {
        std::string letters;
        while (letters.size() < 120) letters += motif;
        auto seq = encode(letters);
        const auto original = seq;
        soft_mask_sequence(seq);
        assert(masked(seq) >= seq.size() * 9 / 10);
        for (size_t i = 0; i < seq.size(); ++i) assert((seq[i] & AA_CODE_MASK) == original[i]);
        auto once = seq;
        soft_mask_sequence(seq);
        assert(seq == once);
    }
    auto globular = encode("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG");
    soft_mask_sequence(globular);
    assert(masked(globular) * 100 < globular.size() * 6);
    // No 12-residue window triggers. The first 30-mer has H = 2.628,
    // the second H = 3.156 but 17 E/K residues. The control has 16.
    for (auto letters : {"QNEQNSKQNKNDQEQPQEKNEQPDDNKDDE", "FEKEAKGEERHEQEPMLKDIKKECNEKKEK"}) {
        auto tract = encode(letters);
        soft_mask_sequence(tract);
        assert(masked(tract) == tract.size());
    }
    auto control = encode("EKKESGNQKKMEKECKLHEEDFPEKAIKRE");
    soft_mask_sequence(control);
    assert(masked(control) == 0);
    // H = 2.748, 2.628, 2.766. Only the middle window triggers.
    auto extended = encode("RQNEQNSKQNKNDQEQPQEKNEQPDDNKDDEL");
    soft_mask_sequence(extended);
    assert(masked(extended) == extended.size());
    auto short_seq = encode("AAAEACPAEQAE");
    soft_mask_sequence(short_seq);
    assert(masked(short_seq) == short_seq.size());
    // The end windows are above the trigger but within the extension limit.
    auto flanks = encode("RSLAAAEACPAEQAEV");
    soft_mask_sequence(flanks);
    assert(masked(flanks) == flanks.size());
    soft_mask_span(nullptr, 0);
}

// Keep generated FASTA inputs in anonymous memory.
struct Fasta {
    int fd = memfd_create("test-input", 0);
    std::string path = "/proc/self/fd/" + std::to_string(fd);
    explicit Fasta(const std::string& data) {
        auto n = write(fd, data.data(), data.size());
        assert(n == static_cast<ssize_t>(data.size()));
    }
    ~Fasta() { close(fd); }
};

static void test_stream() {
    std::string data = ">  one\tignored text\r\naR ND\tx\r\n>two\nxxxxxxxxxxxx\n>empty\n";
    size_t residues = 17;
    for (int i = 0; i < 109; ++i) {
        data += ">id_" + std::to_string(i) + " description\n";
        const int len = i == 10 ? 490 : 7 + i % 53;
        data += std::string(len, 'e') + "\n Bzjuo\r\n";
        residues += len + 5;
    }
    data += ">last\nAcWx";
    residues += 4;
    Fasta file(data);
    auto qs = load_queries(file.path, 4);
    assert(qs.size() == 113 && qs[0].name == "one" && qs[0].seq == encode("ARNDX"));
    assert(qs[0].eff_len == 4 && qs[1].eff_len == 1 && qs[2].seq.empty());
    auto decoded = qs[3].seq;
    for (auto& aa : decoded) aa &= AA_CODE_MASK;
    assert(decoded == encode("EEEEEEEDELCK"));
    assert(qs[13].eff_len >= 1 && masked(qs[13].seq) >= 490);
    assert(qs.back().name == "last" && qs.back().seq == encode("ACWX"));
    for (auto bytes : {size_t(200), data.size()}) {
        TargetStream stream(file.path, bytes, 3);
        auto stats = stream.scan_stats();
        assert(stats.n_seqs == qs.size() && stats.total_res == residues);
        TargetChunk chunk;
        const uint8_t* cached = nullptr;
        for (int pass = 0; pass < 3; ++pass) {
            stream.reset();
            if (pass == 2) chunk = {};
            size_t seen = 0, chunks = 0;
            while (stream.next_chunk(chunk)) {
                assert(chunk.start_global_id == seen && chunk.count > 0);
                assert(chunk.names.size() == chunk.count && chunk.offsets.size() == chunk.count + 1);
                assert(chunk.offsets[0] == 0 && chunk.offsets.back() == chunk.seq_data.size());
                if (bytes == data.size()) {
                    if (pass == 0) cached = chunk.seq_data.data();
                    if (pass == 1) assert(cached == chunk.seq_data.data());
                }
                for (unsigned i = 0; i < chunk.count; ++i, ++seen) {
                    assert(qs[seen].id == seen && chunk.names[i] == qs[seen].name);
                    assert(chunk.seq_len(i) == static_cast<int>(qs[seen].seq.size()));
                    assert(std::equal(qs[seen].seq.begin(), qs[seen].seq.end(), chunk.seq_ptr(i)));
                }
                ++chunks;
            }
            assert(seen == qs.size() && (bytes == data.size() ? chunks == 1 : chunks > 1));
            assert(stream.scan_stats().total_res == residues);
        }
    }
    Fasta empty("");
    TargetStream stream(empty.path, 200, 1);
    TargetChunk chunk;
    assert(stream.scan_stats().n_seqs == 0 && !stream.next_chunk(chunk));

    std::string split = ">id ";
    split.resize((8u << 20) + 7, 'a');
    split += "\nAR\tN \n>other\nV\fX\vP\n";
    Fasta large(split);
    TargetStream parts(large.path, 1u << 20, 2);
    assert(parts.next_chunk(chunk) && chunk.count == 1 && chunk.names[0] == "id");
    auto stats = parts.scan_stats();
    assert(stats.n_seqs == 2 && stats.total_res == 6);
    assert(parts.next_chunk(chunk) && chunk.start_global_id == 1 && chunk.seq_data == encode("VXP"));
    assert(!parts.next_chunk(chunk));
}

static void append(TargetChunk& chunk, const Sequence& seq) {
    if (chunk.offsets.empty()) chunk.offsets.push_back(0);
    chunk.seq_data.insert(chunk.seq_data.end(), seq.begin(), seq.end());
    chunk.offsets.push_back(chunk.seq_data.size());
    chunk.names.push_back(std::to_string(chunk.count++));
}

using Results = std::vector<std::vector<Candidate>>;

static Results search(const std::vector<QueryProfile>& profiles, const TargetChunk& db,
                      bool sensitive, int threads, int cap, bool msv = false, int iteration = 0) {
    PrefilterOptions opts{threads, iteration, cap, sensitive, msv};
    QueryIndex index;
    index.build(profiles, opts);
    Results result;
    QueryIndex moved(std::move(index));
    index = std::move(moved);
    index.search_chunk(db, profiles, opts, result);
    assert(result.size() == profiles.size());
    for (const auto& list : result) {
        assert(list.size() <= static_cast<size_t>(cap));
        assert(std::is_sorted(list.begin(), list.end(), [](const Candidate& a, const Candidate& b) {
            if (a.ungapped_score != b.ungapped_score) return a.ungapped_score > b.ungapped_score;
            return a.local_t_id < b.local_t_id;
        }));
    }
    return result;
}

static void test_diagonals() {
    auto seq = encode("ARNDCQEGHILKMFPSTWYV");
    auto prof = init_blosum_profile({0, "query", seq, 20});
    int score = 0;
    for (int i = 0; i < prof.len; ++i) score += prof.pssm_row(i)[seq[i]];
    TargetChunk db;
    auto padded = encode("TWC");
    padded.insert(padded.end(), seq.begin(), seq.end());
    for (int i = 0; i < 7; ++i) append(db, padded);
    for (auto& aa : padded) aa |= MASK_BIT;
    append(db, padded);
    append(db, {});
    for (bool mode : {true, false}) {
        auto result = search({prof}, db, mode, 4, 4);
        assert(result[0].size() == 4);
        for (unsigned i = 0; i < 4; ++i) {
            const auto& c = result[0][i];
            assert(c.local_t_id == i && c.ungapped_score == score && c.best_diag == 3);
        }
        assert(search({prof}, db, mode, 1, 10)[0].size() == 7);
        for (auto& aa : prof.seq) aa |= MASK_BIT;
        assert(search({prof}, db, mode, 1, 10)[0].empty());
        prof.seq = seq;
    }

    // Seeds and extension scores must follow the PSSM, even if its most
    // likely residues differ from the original query.
    std::fill(prof.seq.begin(), prof.seq.end(), aa_to_code('A'));
    prof.has_profile = true;
    TargetChunk shifted;
    auto fragment = Sequence(seq.begin() + 2, seq.end());
    fragment[10] |= MASK_BIT;
    append(shifted, fragment);
    int expected = score - prof.pssm_row(0)[seq[0]] - prof.pssm_row(1)[seq[1]]
                   - prof.pssm_row(12)[seq[12]] + prof.pssm_row(12)[AA_X];
    QueryIndex index;
    for (bool mode : {true, false}) {
        Results found;
        PrefilterOptions opts{2, 1, 10, mode};
        index.build({prof}, opts);
        index.search_chunk(shifted, {prof}, opts, found);
        assert(found[0].size() == 1 && found[0][0].best_diag == -2);
        assert(found[0][0].ungapped_score == expected);
    }

    auto tiny = encode("NDCQE");
    TargetChunk mixed;
    append(mixed, seq);
    append(mixed, tiny);
    auto result = search({init_blosum_profile({0, "long", seq, 20}),
                          init_blosum_profile({1, "tiny", tiny, 5}),
                          init_blosum_profile({2, "long2", seq, 20})}, mixed, false, 4, 10);
    assert(result[0].size() == 1 && result[2].size() == 1);
    assert(result[0][0].q_id == 0 && result[2][0].q_id == 2);
    assert(result[1].size() == 2 && result[1][0].best_diag == 2 && result[1][1].best_diag == 0);
}

static Sequence background(std::mt19937& rng, int len) {
    static std::discrete_distribution<int> draw(BG_FREQ.begin(), BG_FREQ.end());
    Sequence seq(len);
    for (auto& aa : seq) aa = draw(rng);
    return seq;
}

static void mask_chunk(TargetChunk& db) {
    for (uint32_t t = 0; t < db.count; ++t)
        soft_mask_span(db.seq_data.data() + db.offsets[t], db.seq_len(t));
}

static void test_plants(bool remote) {
    constexpr int length = 300, n_queries = 16, per_query = 15, decoys = 10000;
    std::mt19937 rng(1731);
    std::discrete_distribution<int> draw(BG_FREQ.begin(), BG_FREQ.end());
    std::vector<QueryProfile> profiles;
    TargetChunk db;
    for (int i = 0; i < decoys; ++i) append(db, background(rng, length));
    for (unsigned q = 0; q < n_queries; ++q) {
        auto original = background(rng, length);
        auto query = original;
        soft_mask_sequence(query);
        profiles.push_back(init_blosum_profile({q, "query", query, length}));
        std::vector<int> order(length);
        std::iota(order.begin(), order.end(), 0);
        for (int j = 0; j < per_query; ++j) {
            const int identity = remote ? 22 + 4 * (j % 3) : 25 + 5 * (j % 3);
            const int same = length * identity / 100;
            std::shuffle(order.begin(), order.end(), rng);
            auto plant = original;
            for (int k = same; k < length; ++k) {
                auto& aa = plant[order[k]];
                do { aa = draw(rng); } while (aa == original[order[k]]);
            }
            auto target = background(rng, j);
            target.reserve(j + length);
            target.insert(target.end(), plant.begin(), plant.end());
            append(db, target);
        }
    }
    mask_chunk(db);
    for (bool mode : {true, false}) {
        if (remote && mode) continue;
        auto start = Clock::now();
        auto one = search(profiles, db, mode, 1, 128);
        auto four = search(profiles, db, mode, 4, 128);
        int recalled = 0;
        for (int q = 0; q < n_queries; ++q) {
            assert(one[q].size() == four[q].size());
            std::vector<bool> seen(db.count);
            for (size_t i = 0; i < one[q].size(); ++i) {
                auto a = one[q][i], b = four[q][i];
                assert(a.local_t_id < db.count && !seen[a.local_t_id]);
                seen[a.local_t_id] = true;
                assert(a.q_id == static_cast<unsigned>(q) && a.q_id == b.q_id);
                assert(a.local_t_id == b.local_t_id && a.ungapped_score == b.ungapped_score);
                assert(a.best_diag == b.best_diag);
                auto first = static_cast<unsigned>(decoys + q * per_query);
                if (a.local_t_id >= first && a.local_t_id < first + per_query) {
                    // Count a hit only if the planted diagonal was recovered.
                    bool correct = a.best_diag == static_cast<int>(a.local_t_id - first);
                    if (!remote) assert(correct);
                    recalled += correct;
                }
            }
        }
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::printf("%s %s recall %d/%d, 1 + 4 threads %.3f s\n", mode ? "3-mer" : "5-mer",
                    remote ? "22/26/30%" : "25/30/35%", recalled, n_queries * per_query, elapsed);
        std::fflush(stdout);
        if (remote) assert(recalled > 187);  // v1, same seed and cap
        else assert(recalled * 10 > n_queries * per_query * 9);
    }
}

static double test_composition() {
    std::mt19937 rng(3617);
    auto letters = encode("QQQNNNEEDDKKPPS");
    size_t n = 0, covered = 0;
    for (int len = 40; len <= 100; ++len) {
        auto seq = background(rng, len + 120);
        for (int i = 60; i < 60 + len; ++i) seq[i] = letters[rng() % letters.size()];
        soft_mask_sequence(seq);
        n += len;
        covered += masked(Sequence(seq.begin() + 60, seq.end() - 60));
    }
    TargetChunk db;
    for (int i = 0; i < 16000; ++i) append(db, background(rng, 360));
    std::array<double, 3> times;
    for (auto& seconds : times) {
        for (auto& aa : db.seq_data) aa &= AA_CODE_MASK;
        auto start = Clock::now();
        mask_chunk(db);
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    const double speed = db.seq_data.size() / times[1] / 1e6;
    const double fraction = double(masked(db.seq_data)) / db.seq_data.size();
    std::printf("Biased masked %.2f%%, background %.2f%%, single core %.1f MB/s\n",
                100.0 * covered / n, 100 * fraction, speed);
    assert(covered * 100 > 85 * n && fraction < 0.06);
    return speed;
}

static int length_penalty(int len) {
    return std::lround(2 * std::log2(std::max(16, len)));
}

// Independent, unstriped DP in signed integers. All cells in a target
// column must see the same best score from the preceding columns.
static int reference_msv(const QueryProfile& p, const uint8_t* seq, int len) {
    std::vector<int> dp(p.len + 1);
    int cost = std::max(22, length_penalty(p.len) + length_penalty(len) - 6);
    int best = 0;
    for (int j = 0; j < len; ++j) {
        const int jump = std::max(0, best - cost);
        for (int i = p.len - 1; i >= 0; --i) {
            int s = std::lround(double(p.pssm_row(i)[seq[j] & AA_CODE_MASK]) / PSSM_SCALE);
            s = std::clamp(s, -8, (seq[j] & MASK_BIT) ? 0 : 20);
            dp[i + 1] = std::clamp(std::max(dp[i], jump) + s, 0, 255);
            best = std::max(best, dp[i + 1]);
        }
    }
    return best;
}

static void test_msv_reference() {
    // Two 44-point segments separated by four masked residues. The second
    // can restart at query position zero with 44 - 22 points carried over.
    auto segment = init_blosum_profile({0, "", encode("WWWW"), 4});
    TargetChunk pair;
    append(pair, encode("WWWWWWWWWWWW"));
    for (int i = 4; i < 8; ++i) pair.seq_data[i] |= MASK_BIT;
    auto chained = search({segment}, pair, true, 1, 1, true);
    assert(chained[0].size() == 1 && chained[0][0].ungapped_score == 2 * 66 - 8);

    std::mt19937 rng(193);
    TargetChunk db;
    db.start_global_id = 745;
    append(db, {});
    append(db, Sequence(80, MASK_BIT | 17));
    append(db, Sequence(80, 17));
    for (int len : {1, 14, 16, 31, 32, 33, 64, 65, 252, 511}) {
        auto seq = background(rng, len);
        for (auto& aa : seq) {
            if (rng() % 11 == 0) aa = AA_X;
            if (rng() % 4 == 0) aa |= MASK_BIT;
        }
        append(db, seq);
    }
    std::vector<QueryProfile> profiles;
    for (int len : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 289, 320, 453, 2087}) {
        auto seq = background(rng, len);
        auto p = init_blosum_profile({uint32_t(profiles.size()), "", seq, len});
        for (auto& s : p.pssm) s = (rng() % 41) ? s + int(rng() % 3) - 1 : int(rng() % 128) - 80;
        profiles.push_back(std::move(p));
        append(db, seq);
    }
    // Scores around the point where adding an 8-unit bias could overflow.
    for (int score : {246, 247, 248, 254, 255, 256}) {
        auto p = init_blosum_profile({uint32_t(profiles.size()), "", Sequence(13, 17), 13});
        for (int i = 0; i < 13; ++i) p.pssm[i * 21 + 17] = (i < 12 ? 20 : score - 240) * 2;
        profiles.push_back(std::move(p));
    }
    auto all = search(profiles, db, false, 1, db.count, true);
    auto top = search(profiles, db, true, 4, 7, true);
    for (size_t q = 0; q < profiles.size(); ++q) {
        assert(all[q].size() == db.count && top[q].size() == 7);
        std::vector<bool> seen(db.count);
        for (size_t i = 0; i < all[q].size(); ++i) {
            const auto& c = all[q][i];
            auto t = c.local_t_id;
            assert(c.q_id == q && t < db.count && !seen[t] && c.best_diag == 0);
            seen[t] = true;
            int raw = reference_msv(profiles[q], db.seq_ptr(t), db.seq_len(t));
            int expected = raw == 255 ? 510 : 2 * raw - length_penalty(db.seq_len(t));
            assert(c.ungapped_score == expected);
            if (i < top[q].size()) {
                const auto& b = top[q][i];
                assert(c.q_id == b.q_id && t == b.local_t_id &&
                       c.ungapped_score == b.ungapped_score && c.best_diag == b.best_diag);
            }
        }
    }
}

static void test_msv_plants() {
    constexpr int queries = 8, plants = 20, random = 10000, biased = 500, cap = 670;
    std::mt19937 rng(7861);
    TargetChunk db;
    for (int i = 0; i < random; ++i) {
        int len = i < 2500 ? 2000 : (i < 5000 ? 100 + rng() % 301 : 100 + rng() % 1901);
        append(db, background(rng, len));
    }
    auto letters = encode("QQNNEDKPSS");
    for (int i = 0; i < biased; ++i) {
        auto seq = background(rng, 500);
        for (int j = 40; j < 460; ++j) seq[j] = letters[rng() % letters.size()];
        append(db, seq);
    }
    // Draw substitutions from a background-weighted substitution matrix,
    // excluding self. Insert three gaps of 5 aa, with 63/315 matches.
    std::array<std::discrete_distribution<int>, AA_ALPHA> substitutions;
    for (int a = 0; a < AA_ALPHA; ++a) {
        std::array<double, AA_ALPHA> weights{};
        for (int b = 0; b < AA_ALPHA; ++b)
            if (b != a) weights[b] = BG_FREQ[b] * std::exp(B62_LAMBDA_UNGAPPED * BLOSUM62[a][b]);
        substitutions[a] = std::discrete_distribution<int>(weights.begin(), weights.end());
    }
    std::vector<QueryProfile> profiles;
    for (unsigned q = 0; q < queries; ++q) {
        auto seq = background(rng, 300);
        std::array<int, 300> order;
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < plants; ++i) {
            std::shuffle(order.begin(), order.end(), rng);
            auto plant = seq;
            for (int pos = 63; pos < 300; ++pos)
                plant[order[pos]] = substitutions[seq[order[pos]]](rng);
            for (int pos : {225, 150, 75}) {
                auto gap = background(rng, 5);
                plant.insert(plant.begin() + pos, gap.begin(), gap.end());
            }
            append(db, plant);
        }
        soft_mask_sequence(seq);
        profiles.push_back(init_blosum_profile({q, "", seq, 300}));
    }
    mask_chunk(db);
    auto start = Clock::now();
    auto all = search(profiles, db, true, 8, db.count, true);
    double sec = std::chrono::duration<double>(Clock::now() - start).count();
    auto one = search(profiles, db, true, 1, cap, true);
    auto four = search(profiles, db, true, 4, cap, true);
    int recalled = 0, peak = 0, saturated = 0;
    double short_sum = 0, long_sum = 0;
    for (int q = 0; q < queries; ++q) {
        assert(all[q].size() == db.count && one[q].size() == cap && four[q].size() == cap);
        for (size_t i = 0; i < all[q].size(); ++i) {
            auto c = all[q][i];
            auto t = c.local_t_id;
            if (t < random) {
                if (t < 2500) long_sum += c.ungapped_score;
                else if (t < 5000) short_sum += c.ungapped_score;
                if (c.ungapped_score == 510) ++saturated;
                else peak = std::max(peak, (c.ungapped_score + length_penalty(db.seq_len(t))) / 2);
            }
            if (i >= cap) continue;
            unsigned first = random + biased + q * plants;
            recalled += t >= first && t < first + plants;
            for (auto b : {one[q][i], four[q][i]})
                assert(c.q_id == b.q_id && t == b.local_t_id &&
                       c.ungapped_score == b.ungapped_score && c.best_diag == b.best_diag);
        }
    }
    std::printf("MSV top %d, 20%% gapped %d/%d, random peak %d, saturated %d/%d, 8 cores %.1f GCUPS\n",
                cap, recalled, queries * plants, peak, saturated, random * queries,
                300.0 * queries * db.seq_data.size() / sec / 1e9);
    double drift = (long_sum - short_sum) / (2500 * queries);
    std::printf("Mean adjusted score increase, 100-400 to 2000 aa: %.2f\n", drift);
    assert(saturated == 0 && drift < 15 && recalled * 100 > 98 * queries * plants);
}

static void benchmark(bool msv) {
    const int nq = msv ? 64 : 1000, nt = msv ? 94000 : 100000;
    const int qlen = msv ? 290 : 360, tlen = 360;
    std::mt19937 rng(6729);
    std::vector<QueryProfile> profiles;
    for (int q = 0; q < nq; ++q) {
        auto seq = background(rng, qlen);
        soft_mask_sequence(seq);
        profiles.push_back(init_blosum_profile({uint32_t(q), "", seq, qlen}));
    }
    TargetChunk db;
    db.seq_data.reserve(size_t(nt) * tlen);
    for (int t = 0; t < nt; ++t) append(db, background(rng, tlen));
    mask_chunk(db);
    for (int iter = 0; iter < (msv ? 1 : 2); ++iter) {
        PrefilterOptions opts{8, iter, 6000, msv, msv};
        QueryIndex index;
        Results hits;
        auto start = Clock::now();
        index.build(profiles, opts);
        auto built = Clock::now();
        index.search_chunk(db, profiles, opts, hits);
        double sec = std::chrono::duration<double>(Clock::now() - built).count();
        size_t count = 0;
        for (auto& list : hits) count += list.size();
        std::printf("%s iter %d, %d x %d (%d x %d aa), 8 threads, build %.3f s, scan %.3f s, %zu hits, ",
                    msv ? "MSV" : "5-mer", iter, nq, nt, qlen, tlen,
                    std::chrono::duration<double>(built - start).count(), sec, count);
        if (msv) std::printf("%.1f GCUPS\n", double(nq) * nt * qlen * tlen / sec / 1e9);
        else std::printf("%.1f s per 1M projected\n", sec * 1e6 / nt);
    }
}

int main(int argc, char** argv) {
    bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    test_mask();
    double mask_speed = test_composition();
    test_stream();
    test_diagonals();
    test_plants(true);
    test_plants(false);
    test_msv_reference();
    test_msv_plants();
    if (bench) {
        benchmark(true);
        benchmark(false);
        if (mask_speed < 200) {
            std::fprintf(stderr, "Single-core masking below 200 MB/s\n");
            return 1;
        }
    }
}
