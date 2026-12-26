#include "common.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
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
        for (auto score : BLOSUM62[aa & AA_CODE_MASK]) p.pssm.push_back(score * PSSM_SCALE);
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
    assert(masked(globular) < globular.size() / 5);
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
                      bool sensitive, int threads, int cap) {
    PrefilterOptions opts{threads, 0, cap, sensitive};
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

static void test_plants() {
    constexpr int length = 300, n_queries = 16, per_query = 15, decoys = 10000;
    std::mt19937 rng(1731);
    std::discrete_distribution<int> draw(BG_FREQ.begin(), BG_FREQ.end());
    auto random_seq = [&](int len) {
        Sequence seq(len);
        for (auto& aa : seq) aa = draw(rng);
        return seq;
    };
    std::vector<QueryProfile> profiles;
    TargetChunk db;
    for (int i = 0; i < decoys; ++i) append(db, random_seq(length));
    for (unsigned q = 0; q < n_queries; ++q) {
        auto original = random_seq(length);
        auto query = original;
        soft_mask_sequence(query);
        profiles.push_back(init_blosum_profile({q, "query", query, length}));
        std::vector<int> order(length);
        std::iota(order.begin(), order.end(), 0);
        for (int j = 0; j < per_query; ++j) {
            const int same = length * (25 + 5 * (j % 3)) / 100;
            std::shuffle(order.begin(), order.end(), rng);
            auto plant = original;
            for (int k = same; k < length; ++k) {
                auto& aa = plant[order[k]];
                do { aa = draw(rng); } while (aa == original[order[k]]);
            }
            auto target = random_seq(j);
            target.reserve(j + length);
            target.insert(target.end(), plant.begin(), plant.end());
            append(db, target);
        }
    }
    auto start = Clock::now();
    for (unsigned t = 0; t < db.count; ++t)
        soft_mask_span(db.seq_data.data() + db.offsets[t], db.seq_len(t));
    const double sec = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("Single-core mask %.1f MB/s\n", db.seq_data.size() / sec / 1e6);
    for (bool mode : {true, false}) {
        start = Clock::now();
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
                    assert(a.best_diag == static_cast<int>(a.local_t_id - first));
                    ++recalled;
                }
            }
        }
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::printf("%s recall %d/%d, 1 + 4 threads %.3f s\n", mode ? "3-mer" : "5-mer",
                    recalled, n_queries * per_query, elapsed);
        std::fflush(stdout);
        assert(recalled * 10 > n_queries * per_query * 9);
    }
}

int main() {
    test_mask();
    test_stream();
    test_diagonals();
    test_plants();
}
