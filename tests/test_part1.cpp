#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common.hpp"

// Link with io_mask.cpp, prefilter.cpp, align_sw.cpp and profile.cpp. Exercise
// the same private orchestration helpers as the CLI without a second entry point.
#define main crestsearch_cli
#include "../search/src/main.cpp"
#undef main

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <numeric>
#include <random>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

using namespace crestsearch;
using Clock = std::chrono::steady_clock;
using Sequence = std::vector<uint8_t>;

namespace crestsearch::detail {
std::pair<int, int> ungapped(const QueryProfile&, const uint8_t*, int, int, int, int);
int refine_strong(const QueryProfile&, const uint8_t*, int, int, int);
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
    std::string read_all() const {
        auto len = lseek(fd, 0, SEEK_END);
        assert(len >= 0);
        std::string text(len, '\0');
        assert(pread(fd, text.data(), text.size(), 0) == len);
        return text;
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
                      bool sensitive, int threads, int cap, bool msv = false, int iteration = 0,
                      bool compact = false) {
    PrefilterOptions opts{threads, iteration, cap, sensitive, msv, compact};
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

static void test_compact_index() {
    // One seed per query. A score at the floor must pass, one less must fail.
    for (int span : {5, 7}) {
        Sequence seq(span, 0);
        TargetChunk db;
        append(db, seq);
        auto p = init_blosum_profile({0, "", seq, span});
        std::fill(p.pssm.begin(), p.pssm.end(), -20);
        for (int i = 0; i < span; ++i) p.pssm[21 * i] = 0;
        for (int iter : {0, 1, 2}) {
            p.pssm[0] = (17 - iter) * PSSM_SCALE;
            assert(search({p}, db, false, 1, 1, false, iter, true)[0].size() == 1);
            --p.pssm[0];
            assert(search({p}, db, false, 1, 1, false, iter, true)[0].empty());
            assert(search({p}, db, false, 1, 1, false, iter)[0].size() == 1);
        }
    }
    // Equal-scoring words with distinct reduced-alphabet suffixes fill the heap.
    TargetChunk db;
    auto letters = encode("ARNDCQGHILFPSW");
    for (auto a : letters)
        for (auto b : letters) append(db, {0, 0, 0, a, b});
    auto p = init_blosum_profile({0, "", Sequence(5, 0), 5});
    std::fill(p.pssm.begin(), p.pssm.begin() + 3 * 21, -20);
    for (int i = 0; i < 3; ++i) p.pssm[21 * i] = 6 * PSSM_SCALE;
    std::fill(p.pssm.begin() + 3 * 21, p.pssm.end(), 0);
    for (int iter : {0, 1}) {
        assert(search({p}, db, false, 1, 100, false, iter)[0].size() == (iter ? 50u : 42u));
        assert(search({p}, db, false, 4, 100, false, iter, true)[0].size() == (iter ? 40u : 32u));
    }
    // The spaced word scores 30, but its skipped columns count in extension.
    Sequence seq(308, AA_X);
    std::fill_n(seq.begin(), 7, 0);
    TargetChunk long_db;
    append(long_db, seq);
    auto long_p = init_blosum_profile({0, "", seq, 7});
    for (int i : {0, 1, 2, 4, 6}) long_p.pssm[21 * i] = 6 * PSSM_SCALE;
    long_p.pssm[21 * 5] = 0;
    for (int iter : {0, 1}) {
        long_p.pssm[21 * 3] = ((iter ? 22 : 24) - 30) * PSSM_SCALE;
        assert(search({long_p}, long_db, false, 1, 1, false, iter, true)[0].size() == 1);
        --long_p.pssm[21 * 3];
        assert(search({long_p}, long_db, false, 1, 1, false, iter, true)[0].empty());
        assert(search({long_p}, long_db, false, 1, 1, false, iter)[0].size() == 1);
    }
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

    // Only the spaced word fits the score floor. Neither skipped letter
    // may be omitted from the extension score.
    TargetChunk spaced;
    append(spaced, encode("AAAWAWA"));
    auto seven = init_blosum_profile({0, "", encode("AAAAAAA"), 7});
    auto hit = search({seven}, spaced, false, 1, 1);
    assert(hit[0].size() == 1 && hit[0][0].ungapped_score == 14 * PSSM_SCALE);

    // A single spaced word, with no alternative seed or extension. The
    // skipped positions bring the total down to the 13-point short HSP cutoff.
    for (int iter : {0, 1}) {
        int floor = iter == 0 ? 15 : 14;
        auto p = seven;
        for (int i : {0, 1, 2, 4, 6}) p.pssm[i * 21] = 3 * PSSM_SCALE;
        p.pssm[0] = (floor - 12) * PSSM_SCALE;
        p.pssm[3 * 21 + 17] = (13 - floor) * PSSM_SCALE;
        p.pssm[5 * 21 + 17] = 0;
        auto threshold = search({p}, spaced, false, 1, 1, false, iter);
        assert(threshold[0].size() == 1 && threshold[0][0].ungapped_score == 13 * PSSM_SCALE);
        --p.pssm[3 * 21 + 17];
        assert(search({p}, spaced, false, 1, 1, false, iter)[0].empty());
    }

    // An early strong word must not hide a later, better HSP on this diagonal.
    TargetChunk separate;
    append(separate, encode("WWWWWWWXXXXXXXXXXXXXXXXXXXXWWWWWWWWWWWWWW"));
    auto two = init_blosum_profile({0, "", separate.seq_data, 21});
    auto first = detail::ungapped(two, separate.seq_ptr(0), two.len, 0, 0, 7);
    assert(first.first == 7 * 11 * PSSM_SCALE && first.second == 17);
    assert(detail::ungapped(two, separate.seq_ptr(0), two.len, 27, 27, 7).first ==
           14 * 11 * PSSM_SCALE);
    // Keep the first word below the strong-pair refinement threshold so
    // this also tests the scanner's skip interval independently.
    for (int i = 0; i < 7; ++i) two.pssm[21 * i + 17] = 5 * PSSM_SCALE;
    auto second = search({two}, separate, false, 4, 1);
    assert(second[0].size() == 1 &&
           second[0][0].ungapped_score == (7 * 5 - 20 + 14 * 11) * PSSM_SCALE);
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

static int full_diagonal(const QueryProfile& p, const uint8_t* target, int len, int diag) {
    int q = std::max(0, -diag), t = std::max(0, diag);
    int run = 0, best = 0;
    for (int n = std::min(p.len - q, len - t); n > 0; --n, ++q, ++t) {
        run = std::max(0, run + p.pssm_row(q)[target[t]]);
        best = std::max(best, run);
    }
    return best;
}

static void test_xdrop_speed() {
    // Time the same million false hits, including the strong-pair check.
    // Thread CPU time excludes other jobs and idle OpenMP workers.
    auto cpu = [] {
        timespec ts{};
        int rc = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        assert(rc == 0);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    };
    constexpr int len = 377, batch = 4000, runs = 250;
    struct Sample { std::array<uint8_t, len> seq; int pos, j; };
    std::vector<Sample> samples(batch);
    std::mt19937 rng(5917);
    auto p = init_blosum_profile({0, "", background(rng, len), len});
    auto letters = background(rng, 4096);
    double exact_time = 0, drop_time = 0;
    int64_t exact_sum = 0, drop_sum = 0;
    for (int i = 0; i < runs; ++i) {
        for (auto& s : samples) {
            s.pos = rng() % (len - 6);
            s.j = rng() % (len - 6);
            for (auto& aa : s.seq) aa = letters[rng() % letters.size()];
            for (int k : {0, 1, 2, 4, 6}) s.seq[s.j + k] = p.seq[s.pos + k];
        }
        auto start = cpu();
        for (const auto& s : samples)
            exact_sum += full_diagonal(p, s.seq.data(), len, s.j - s.pos);
        auto split = cpu();
        for (const auto& s : samples) {
            int raw = detail::ungapped(p, s.seq.data(), len, s.pos, s.j, 7).first;
            drop_sum += detail::refine_strong(p, s.seq.data(), len, s.j - s.pos, raw);
        }
        drop_time += cpu() - split;
        exact_time += split - start;
    }
    std::printf("%d extensions, full %.3f s, X-drop %.3f s, %.2fx\n",
                batch * runs, exact_time, drop_time, exact_time / drop_time);
    std::fflush(stdout);
    assert(drop_sum > 0 && drop_sum <= exact_sum && drop_time * 3 <= exact_time);
}

static auto substitution_model() {
    std::array<std::discrete_distribution<int>, AA_ALPHA> substitutions;
    for (int a = 0; a < AA_ALPHA; ++a) {
        std::array<double, AA_ALPHA> weights{};
        for (int b = 0; b < AA_ALPHA; ++b)
            if (b != a) weights[b] = BG_FREQ[b] * std::exp(B62_LAMBDA_UNGAPPED * BLOSUM62[a][b]);
        substitutions[a] = std::discrete_distribution<int>(weights.begin(), weights.end());
    }
    return substitutions;
}

static void test_spaced_plants() {
    constexpr int len = 400, plants = 100, decoys = 2000;
    std::mt19937 rng(6173);
    auto substitutions = substitution_model();
    auto seq = background(rng, len);
    auto profile = init_blosum_profile({0, "", seq, len});
    std::array<int, len> order;
    std::iota(order.begin(), order.end(), 0);
    TargetChunk db;
    for (int i = 0; i < decoys; ++i) append(db, background(rng, len));
    for (int identity : {22, 25, 30, 35}) {
        for (int i = 0; i < plants; ++i) {
            std::shuffle(order.begin(), order.end(), rng);
            auto plant = seq;
            for (int k = identity * len / 100; k < len; ++k)
                plant[order[k]] = substitutions[seq[order[k]]](rng);
            append(db, plant);
            for (int j : {300, 200, 100}) plant.insert(plant.begin() + j, rng() % AA_ALPHA);
            append(db, plant);
        }
    }
    auto one = search({profile}, db, false, 1, 8 * plants);
    auto four = search({profile}, db, false, 4, 8 * plants);
    assert(one[0].size() == four[0].size());
    int recalled = 0, gapped = 0, exact = 0, xdrop = 0;
    // Charge missed ungapped plants their full reference score as well.
    for (uint32_t t = decoys; t < db.count; t += 2)
        exact += full_diagonal(profile, db.seq_ptr(t), len, 0);
    for (size_t i = 0; i < one[0].size(); ++i) {
        auto a = one[0][i], b = four[0][i];
        assert(a.q_id == b.q_id && a.local_t_id == b.local_t_id &&
               a.ungapped_score == b.ungapped_score && a.best_diag == b.best_diag);
        if (a.local_t_id < decoys) continue;
        if (a.local_t_id % 2) {
            gapped += a.best_diag >= 0 && a.best_diag <= 3;
        } else if (a.best_diag == 0) {
            int best = full_diagonal(profile, db.seq_ptr(a.local_t_id), len, 0);
            assert(a.ungapped_score <= best);
            if (a.ungapped_score >= 48 * PSSM_SCALE) assert(a.ungapped_score == best);
            xdrop += a.ungapped_score;
            ++recalled;
        }
    }
    std::printf("Spaced 5-mer 22-35%% recall %d/%d, gapped %d/%d, diagonal score %.3f%%\n",
                recalled, 4 * plants, gapped, 4 * plants, 100.0 * xdrop / exact);
    std::fflush(stdout);
    assert(recalled * 10 >= 9 * 4 * plants && gapped * 10 >= 9 * 4 * plants);
    assert(xdrop * 100 >= 99 * exact);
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
        if (remote) assert(recalled >= 197);  // Previous 5-mer baseline at this seed and cap.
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
    auto substitutions = substitution_model();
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

static std::string fasta_record(const std::string& name, const uint8_t* seq, int len) {
    std::string text = ">" + name + "\n";
    for (int i = 0; i < len; ++i) text += "ARNDCQEGHILKMFPSTWYVX"[seq[i] & AA_CODE_MASK];
    return text + "\n";
}

static std::string run_fasta(const Fasta& queries, const Fasta& db, int threads,
                             size_t chunk_bytes = SearchOptions{}.chunk_bytes) {
    Fasta out("");
    run(queries.path.c_str(), db.path.c_str(), out.path.c_str(), {threads, chunk_bytes});
    return out.read_all();
}

static void test_global_forward() {
    // All matches are exact fragments, so profile construction rejects them
    // as redundant. Vary length and tie order across many 2000-byte chunks.
    constexpr int count = 4017;
    std::mt19937 rng(6841);
    auto seq = background(rng, 80);
    Fasta input(fasta_record("q", seq.data(), seq.size()) +
                fasta_record("suffix", seq.data() + 13, seq.size() - 13));
    std::string text;
    for (uint32_t t = 0; t < count; ++t) {
        int begin = (t * 7) % 16;
        text += fasta_record("t" + std::to_string(count - t), seq.data() + begin, seq.size() - begin);
    }
    // Force the same non-MSV schedule even when the entire file fits.
    for (int t = count; t <= 300'000; ++t) text += ">x\nX\n";
    Fasta db(text);
    TargetStream stream(db.path, text.size(), 1);
    auto stats = stream.scan_stats();
    TargetChunk full;
    assert(stream.next_chunk(full) && full.count == 300'001);
    auto qs = load_queries(input.path, 1);
    Hits expected(qs.size());
    std::vector<ProfileAlign> ignored;
    for (const auto& q : qs) {
        auto p = init_blosum_profile(q);
        std::vector<Candidate> all;
        for (uint32_t t = 0; t < count; ++t) all.push_back({q.id, t});
        auto& row = expected[q.id];
        score_chunk_candidates(p, q, full, all, stats, false, false, 5e-4, 1e6, row, ignored);
        assert(row.size() == count);
        std::sort(row.begin(), row.end(), hit_order);
        row.resize(4000);
        // Score each pair independently using its database ID to avoid
        // inheriting any batch-dependent Forward limit in the reference.
        std::vector<Hit> single;
        for (int rank = 0; rank < 1000; ++rank) {
            auto& h = row[rank];
            score_chunk_candidates(p, q, full, {{q.id, uint32_t(h.t_global_id)}}, stats,
                                   true, false, 5e-4, 1e6, single, ignored);
            assert(single.size() == 1 && single[0].bitscore != h.bitscore);
            h = single[0];
        }
    }
    assert(expected[0][0].t_global_id != expected[1][0].t_global_id);
    Fasta out("");
    write_hits(out.path.c_str(), qs, expected);
    auto reference = out.read_all();
    assert(std::count(reference.begin(), reference.end(), '\n') == 8000);
    for (int threads : {1, 4}) {
        assert(run_fasta(input, db, threads) == reference);
        assert(run_fasta(input, db, threads, 2000) == reference);
    }
    std::printf("Global Forward matches 1000 direct scores and 3000 unchanged hits per query, "
                "single and 2000-byte chunks, 1 and 4 threads\n");
}

static void test_enrich_top_targets() {
    // Intervals are inclusive. Check the 40% boundary on the shorter domain.
    Hit segment;
    segment.q_beg = 10;
    segment.q_end = 29;
    DbEdge boundary{1, 50, 1e-10, 26, 35, 0, 9};
    assert(domain_overlap(segment, boundary) == 0.4);
    boundary.c_beg = 27;
    boundary.c_end = 36;
    assert(domain_overlap(segment, boundary) == 0);

    constexpr int len = 400, decoys = 2000;
    std::mt19937 rng(9471);
    auto substitutions = substitution_model();
    auto query = background(rng, len);
    std::array<Sequence, 5> family;
    // Each 40-column block contains eight exact matches to the query and
    // another eight shared only among the family. The other columns vary.
    for (int i = 0; i < len; ++i) {
        auto a = query[i];
        if (i % 40 < 16) {
            uint8_t b = i % 40 < 8 ? a : substitutions[a](rng);
            for (auto& s : family) s.push_back(b);
        } else {
            std::array<bool, AA_ALPHA> used{};
            for (auto& s : family) {
                uint8_t b;
                do { b = substitutions[a](rng); } while (used[b]);
                used[b] = true;
                s.push_back(b);
            }
        }
    }
    auto matches = [](const Sequence& a, const Sequence& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0, std::plus<>(), std::equal_to<>());
    };
    TargetChunk db;
    for (int i = 0; i < decoys; ++i) append(db, background(rng, 160));
    for (size_t i = 0; i < family.size(); ++i) {
        assert(matches(query, family[i]) * 5 == len);
        for (size_t j = 0; j < i; ++j) assert(matches(family[i], family[j]) * 5 == len * 2);
        append(db, family[i]);
    }
    auto other = background(rng, 220);
    const auto center = db.count;
    auto chimera = family.front();
    chimera.insert(chimera.end(), 20, AA_X);
    chimera.insert(chimera.end(), other.begin(), other.end());
    append(db, chimera);
    const auto unrelated = db.count;
    append(db, other);
    mask_chunk(db);
    DbStats stats{db.count, db.seq_data.size()};
    std::vector<QuerySeq> queries{{0, "weak", query, len}, {1, "rich", query, len},
                                  {2, "other", other, int(other.size())}};
    queries.push_back({3, "unseeded", query, len});
    auto decoy = db_query(db, 0);
    decoy.id = 4;
    decoy.name = "decoy";
    queries.push_back(decoy);
    queries.push_back({5, "inside", query, len});
    queries.push_back({6, "outside", query, len});
    queries.push_back({7, db.names[decoys], query, len});
    for (uint32_t i = 8; i < 48; ++i)
        queries.push_back({i, "noise" + std::to_string(i), background(rng, 160), 160});
    // A shared target must give the same reverse score to identical queries
    // on both sides of the scorer's 220-pair Forward budget.
    const size_t repeat_start = queries.size();
    for (uint32_t i = 0; i < 220; ++i)
        queries.push_back({uint32_t(queries.size()), "repeat" + std::to_string(i), other, int(other.size())});
    auto profiles = initial_profiles(queries, 1);
    profiles[4].has_profile = true;
    Hits original(queries.size());
    // Isolate reverse propagation before the extra database scan. Only the
    // chimera is known, so other domains need a qualifying edge.
    Hit seed{center, db.names[center], 1e5, 10};
    original[0] = original[2] = original[7] = {seed};
    original[1] = {{center, db.names[center], 1e-300, 2000}};
    original[4] = {{0, db.names[0], 1e5, 10}};
    for (int q : {5, 6}) {
        for (uint32_t t = 0; t < (q == 5 ? 499u : 500u); ++t)
            original[q].push_back({t, db.names[t], 1e-300, 2000});
        original[q].push_back(seed);
    }
    for (size_t q = 8; q < repeat_start; ++q)
        original[q].push_back({q, db.names[q], 1e5, 10});
    for (size_t q = repeat_start; q < queries.size(); ++q) original[q] = {seed};
    auto enrich = [&](int threads) {
        Hits hits = original;
        score_target_profiles(queries, profiles, db, stats, SearchOptions{threads}, hits);
        return hits;
    };
    auto one = enrich(1), four = enrich(4);
    for (size_t q = 0; q < queries.size(); ++q) {
        assert(one[q].size() == four[q].size());
        assert(std::is_sorted(one[q].begin(), one[q].end(), hit_order));
        std::unordered_set<uint64_t> seen;
        for (size_t i = 0; i < one[q].size(); ++i) {
            const auto& a = one[q][i];
            const auto& b = four[q][i];
            assert(seen.insert(a.t_global_id).second);
            assert(a.t_global_id == b.t_global_id && a.target_name == b.target_name &&
                   a.bitscore == b.bitscore && a.evalue == b.evalue &&
                   a.q_beg == b.q_beg && a.q_end == b.q_end && a.t_beg == b.t_beg && a.t_end == b.t_end);
        }
    }
    auto hit = [&](int q, uint32_t t) -> const Hit* {
        for (const auto& h : one[q]) if (h.t_global_id == t) return &h;
        return nullptr;
    };
    const Hit* found = hit(0, center);
    assert(found && found->evalue <= 5e-3 && found->t_end < len + 20);
    assert(std::abs(found->evalue / (len * double(stats.total_res) * std::exp2(-found->bitscore)) - 1) < 1e-10);
    assert(one[0].size() == 6 && one[1].size() == 6 && hit(1, center) && hit(1, center)->bitscore == 2000);
    for (uint32_t t = decoys; t < center; ++t) {
        const auto* h = hit(0, t);
        assert(h && h->bitscore >= 22 && h->bitscore <= 0.88 * found->bitscore + 1e-8);
        assert(hit(1, t) && hit(1, t)->bitscore == h->bitscore);
    }
    assert(!hit(0, unrelated) && hit(2, unrelated) && one[2].size() == 2);
    assert(one[3].empty()); // Same query sequence, no original evidence.
    assert(hit(5, center) && hit(5, center)->bitscore > seed.bitscore);
    assert(hit(6, center) && hit(6, center)->bitscore == seed.bitscore);
    assert(one[5].size() == 505 && one[6].size() == 501);
    assert(one[7].size() == 5 && !hit(7, decoys));
    assert(one[4].size() == 1 && one[4][0].bitscore == original[4][0].bitscore);
    for (size_t q = 8; q < repeat_start; ++q) {
        assert(one[q].size() == 1 && one[q][0].t_global_id == original[q][0].t_global_id &&
               one[q][0].bitscore == original[q][0].bitscore);
    }
    for (size_t q = repeat_start; q < queries.size(); ++q) {
        assert(one[q].size() == one[2].size());
        for (const auto& h : one[2]) {
            const auto* copy = hit(q, h.t_global_id);
            assert(copy && copy->bitscore == h.bitscore && copy->evalue == h.evalue);
        }
    }

    std::string text;
    for (uint32_t t = 0; t < db.count; ++t)
        text += fasta_record(db.names[t], db.seq_ptr(t), db.seq_len(t));
    Fasta fasta(text), input(fasta_record("weak", query.data(), len));
    auto output = run_fasta(input, fasta, 1);
    assert(output == run_fasta(input, fasta, 4));
    for (uint32_t t = decoys; t <= center; ++t)
        assert(output.contains("weak\t" + db.names[t] + "\t"));
    std::printf("20%% query, 40%% family, 5/5 propagated, no decoy or cross-domain additions, identical TSV\n");
}

static void test_profile_feedback() {
    constexpr int len = 150;
    auto substitutions = substitution_model();
    for (int seed : {955, 1935}) {
        // Each block has two 40% links. Only four columns match all four
        // sequences. The other four query/T3 matches are outside both links.
        std::mt19937 rng(seed);
        auto query = background(rng, len);
        Sequence t1(len), t2(len), t3(len);
        for (int i = 0; i < len; ++i) {
            const int k = i % 50;
            const auto a = query[i];
            auto b = substitutions[a](rng);
            auto c = substitutions[a](rng);
            while (c == b) c = substitutions[a](rng);
            auto d = substitutions[a](rng);
            while (d == b || d == c) d = substitutions[a](rng);
            t1[i] = k < 10 ? a : b;
            t2[i] = k < 10 ? a : k < 20 ? b : k < 36 ? c : d;
            t3[i] = k < 4 || (k >= 40 && k < 44) ? a : c;
        }
        auto identity = [](const Sequence& a, const Sequence& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0, std::plus<>(), std::equal_to<>())
                   * 100 / len;
        };
        assert(identity(query, t1) == 20 && identity(query, t3) == 16);
        assert(identity(t1, t2) == 40 && identity(t2, t3) == 40);
        TargetChunk db;
        append_sequence(db, "T1", t1);
        append_sequence(db, "T2", t2);
        append_sequence(db, "T3", t3);
        for (int i = 0; i < 1000; ++i) append(db, background(rng, 160));
        mask_chunk(db);
        DbStats stats{db.count, db.seq_data.size()};
        std::vector<QuerySeq> targets{db_query(db, 0)};
        auto tp = initial_profiles(targets, 1);
        std::vector<Hit> direct;
        std::vector<ProfileAlign> traces;
        score_chunk_candidates(tp[0], targets[0], db, {{0, 1}, {0, 2}}, stats,
                               false, true, 2e-3, 2e-3, direct, traces);
        assert(traces.size() == 1 && traces[0].t_global_id == 1);
        auto edges = profile_neighbors(targets, tp, db, stats, 1);
        if (seed == 955) {
            // The second target pass alone can recruit T3 in this family.
            assert(edges[0].size() == 2 && edges[0][0].member != edges[0][1].member);
            assert(std::ranges::any_of(edges[0], [](auto e) { return e.member == 2 && e.evalue <= 1e-4; }));
            assert(*std::max_element(tp[0].neff.begin(), tp[0].neff.end()) > 2);
            continue;
        }
        // Here T3 has no propagation edge. It must be found by the new query scan.
        assert(edges[0].size() == 1 && edges[0][0].member == 1);
        std::vector<QuerySeq> queries{{0, "unseeded", query, len}, {1, "weak", query, len}};
        auto profiles = initial_profiles(queries, 1);
        score_chunk_candidates(profiles[1], queries[1], db, {{1, 0}, {1, 2}}, stats,
                               false, true, 1e2, 1e2, direct, traces);
        assert(direct.size() == 2);
        assert(std::ranges::all_of(direct, [](const Hit& h) { return h.evalue > 1e-2; }));
        Hits input(queries.size());
        for (auto& h : direct) if (h.t_global_id == 0) input[1].push_back(h);
        assert(input[1].size() == 1 && input[1][0].evalue > 0.05);
        auto feedback = [&](int threads) {
            auto p = profiles;
            auto hits = input;
            Alignments last_aligns(queries.size());
            enrich_top_targets(queries, p, db, stats, SearchOptions{threads}, hits, last_aligns);
            assert(hits[0].empty() && !p[0].has_profile);
            assert(p[1].has_profile && p[1].pssm != profiles[1].pssm);
            auto seed_trace = std::ranges::find(last_aligns[1], 0, &ProfileAlign::t_global_id);
            assert(seed_trace != last_aligns[1].end() && seed_trace->evalue <= 1e-2);
            assert(seed_trace->bitscore == input[1][0].bitscore && seed_trace->cbs_adj == input[1][0].cbs_adj);
            assert(std::is_sorted(hits[1].begin(), hits[1].end(), hit_order));
            std::unordered_set<uint64_t> seen;
            for (auto& h : hits[1]) {
                assert(seen.insert(h.t_global_id).second);
                if (h.t_global_id == 2) assert(h.evalue <= 1e-3 && h.raw_score > 0);
                if (h.t_global_id >= 3) assert(h.evalue > 1e-2);
            }
            assert(seen.contains(2));
            return std::pair{std::move(p[1].pssm), std::move(hits[1])};
        };
        auto [p1, one] = feedback(1);
        auto [p4, four] = feedback(4);
        assert(p1 == p4 && one.size() == four.size());
        for (size_t i = 0; i < one.size(); ++i) {
            const auto& a = one[i];
            const auto& b = four[i];
            assert(a.t_global_id == b.t_global_id && a.bitscore == b.bitscore &&
                   a.evalue == b.evalue && a.cbs_adj == b.cbs_adj && a.raw_score == b.raw_score &&
                   a.q_beg == b.q_beg && a.q_end == b.q_end && a.t_beg == b.t_beg && a.t_end == b.t_end);
        }
        std::printf("Two-hop 20%%/16%% query recovered T3 only by feedback, identical at 1 and 4 threads\n");
    }
}

static void test_search_modes() {
    std::mt19937 rng(8164);
    auto seq = background(rng, 140);
    std::string text;
    for (int t = 0; t < 12; ++t) {
        auto copy = seq;
        for (auto& a : copy) if (rng() % 3 == 0) a = rng() % AA_ALPHA;
        text += fasta_record("s" + std::to_string(t), copy.data(), copy.size());
    }
    Fasta self(text);
    auto all = run_fasta(self, self, 1);
    assert(!all.empty() && all == run_fasta(self, self, 4));
    for (int t = 0; t < 12; ++t) {
        auto name = "s" + std::to_string(t);
        assert(!all.contains(name + "\t" + name + "\t"));
    }

    // Cross the large-database and spaced-word cutoffs without a giant
    // fixture. Filler rows have no indexable letters.
    std::string qtext = fasta_record("planted", seq.data(), seq.size());
    for (int q = 1; q < 2000; ++q) qtext += ">q" + std::to_string(q) + "\nX\n";
    for (int t = 12; t <= 300'000; ++t) text += ">t" + std::to_string(t) + "\nX\n";
    Fasta queries(qtext), db(text);
    auto large = run_fasta(queries, db, 1);
    assert(large == run_fasta(queries, db, 4));
    assert(std::count(large.begin(), large.end(), '\n') == 12);
    assert(large.contains("planted\ts0\t"));

    std::vector<Hit> first{{1, "a", 1e-9, 55}, {0, "b", 1e-2, 32}};
    std::vector<Hit> next{{2, "c", 1e-3, 35}, {2, "c", 1e-7, 48}, {3, "d", 1e-1, 28}};
    merge_top(first, next, 2, hit_order);
    assert(first.size() == 2 && first[0].t_global_id == 1 &&
           first[1].t_global_id == 2 && first[1].bitscore == 48);
    std::printf("All-vs-all and large-database TSV identical at 1 and 4 threads, chunk merge passed\n");
}

static void benchmark(bool msv) {
    const int nq = msv ? 64 : 1000, nt = msv ? 94000 : 1'000'000;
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
    // Place a 25%, 30% or 35% match for each query across the whole scan.
    if (!msv) {
        auto substitutions = substitution_model();
        std::vector<int> order(qlen);
        std::iota(order.begin(), order.end(), 0);
        for (int q = 0; q < nq; ++q) {
            auto plant = profiles[q].seq;
            for (auto& aa : plant) aa &= AA_CODE_MASK;
            std::shuffle(order.begin(), order.end(), rng);
            for (int i = qlen * (25 + 5 * (q % 3)) / 100; i < qlen; ++i) {
                auto& aa = plant[order[i]];
                aa = substitutions[aa](rng);
            }
            std::copy(plant.begin(), plant.end(), db.seq_data.begin() + db.offsets[q * (nt / nq)]);
        }
    }
    mask_chunk(db);
    double slowest = 0;
    auto scan = [&](int iter, bool compact) {
        PrefilterOptions opts{8, iter, iter == 0 ? 4500 : 6000, msv, msv, compact};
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
                    msv ? "MSV" : compact ? "compact 5-mer" : "5-mer", iter, nq, nt, qlen, tlen,
                    std::chrono::duration<double>(built - start).count(), sec, count);
        if (msv) std::printf("%.1f GCUPS\n", double(nq) * nt * qlen * tlen / sec / 1e9);
        else {
            int recalled = 0;
            for (int q = 0; q < nq; ++q) {
                recalled += std::ranges::any_of(hits[q], [&](const Candidate& c) {
                    return c.local_t_id == uint32_t(q * (nt / nq)) && c.best_diag == 0;
                });
            }
            std::printf("%.1f M residues/s, recall %d/%d\n", db.seq_data.size() / sec / 1e6, recalled, nq);
            slowest = std::max(slowest, sec);
            assert(recalled * 100 >= (compact ? 97 : 98) * nq);
        }
        std::fflush(stdout);
        return sec;
    };
    for (int iter = 0; iter < (msv ? 1 : 2); ++iter) {
        const double standard = scan(iter, false);
        if (!msv) {
            const double compact = scan(iter, true);
            std::printf("Compact index speedup iter %d: %.2fx\n", iter, standard / compact);
            std::fflush(stdout);
            assert(compact < standard);
        }
    }
    assert(slowest <= 35.0);
}

int main(int argc, char** argv) {
    bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    test_mask();
    double mask_speed = test_composition();
    test_stream();
    test_compact_index();
    test_diagonals();
    test_plants(true);
    test_plants(false);
    test_spaced_plants();
    test_xdrop_speed();
    test_msv_reference();
    test_msv_plants();
    test_global_forward();
    test_profile_feedback();
    test_enrich_top_targets();
    test_search_modes();
    if (bench) {
        benchmark(true);
        benchmark(false);
        if (mask_speed < 200) {
            std::fprintf(stderr, "Single-core masking below 200 MB/s\n");
            return 1;
        }
    }
}
