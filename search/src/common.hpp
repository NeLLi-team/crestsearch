#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace crestsearch {

// Canonical 20 amino acids in standard order: A R N D C Q E G H I L K M F P S T W Y V
// Code 20 = X / unknown / masked, 21 = gap, 22 = unaligned overhang.
inline constexpr int AA_ALPHA = 20;
inline constexpr uint8_t AA_X = 20;
inline constexpr uint8_t AA_GAP = 21;
inline constexpr uint8_t AA_OUTSIDE = 22;
inline constexpr uint8_t MASK_BIT = 0x80;
inline constexpr uint8_t AA_CODE_MASK = 0x1F;

// PSSM scores are stored in quarter-bit integer units (2x standard half-bit BLOSUM62).
inline constexpr int PSSM_SCALE = 2;
inline constexpr int DEFAULT_GAP_OPEN = 11 * PSSM_SCALE;   // 22 (standard BLOSUM62 -11)
inline constexpr int DEFAULT_GAP_EXT = 1 * PSSM_SCALE;     // 2  (standard BLOSUM62 -1)
inline constexpr int MAX_HITS_PER_QUERY = 4000;

// Robinson & Robinson background amino acid frequencies (sum = 1.0).
inline constexpr std::array<double, AA_ALPHA> BG_FREQ = {
    0.07805, 0.05129, 0.04487, 0.05364, 0.01925,
    0.04264, 0.06295, 0.07377, 0.02199, 0.05142,
    0.09019, 0.05744, 0.02243, 0.03856, 0.05203,
    0.07120, 0.05841, 0.01330, 0.03216, 0.06441
};

// Standard BLOSUM62 substitution matrix (21 x 21, row/col 20 = X).
inline constexpr int8_t BLOSUM62[21][21] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-1},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3,-1},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3,-1},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-2},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2,-1},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2,-1},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3,-1},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-1},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-1},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2,-1},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-1},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0, 0},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-2},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-1},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-1},
    {-1,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1}
};

// Standard BLOSUM62 (-11/-1) Karlin-Altschul statistical parameters (in half-bit units).
inline constexpr double B62_LAMBDA_UNGAPPED = 0.3176;
inline constexpr double B62_LAMBDA_GAPPED = 0.2670;
inline constexpr double B62_K_GAPPED = 0.0410;
inline constexpr double B62_H_GAPPED = 0.1400;

// Map ASCII character to 0..19 canonical AA code or 20 (X).
inline uint8_t aa_to_code(unsigned char c) {
    static constexpr std::array<uint8_t, 256> LUT = [] {
        std::array<uint8_t, 256> t{};
        t.fill(AA_X);
        const char* alpha = "ARNDCQEGHILKMFPSTWYV";
        for (uint8_t i = 0; i < 20; ++i) {
            t[static_cast<unsigned char>(alpha[i])] = i;
            t[static_cast<unsigned char>(alpha[i] + ('a' - 'A'))] = i;
        }
        // Ambiguous codes: B->D(3), Z->E(6), J->L(10), U->C(4), O->K(11)
        t['B'] = t['b'] = 3;
        t['Z'] = t['z'] = 6;
        t['J'] = t['j'] = 10;
        t['U'] = t['u'] = 4;
        t['O'] = t['o'] = 11;
        return t;
    }();
    return LUT[c];
}

// Single sequence record (used for queries).
struct QuerySeq {
    uint32_t id = 0;
    std::string name;
    // Low 5 bits: 0..20 AA code; bit 7 (MASK_BIT): soft-masked low-complexity/repeat flag.
    std::vector<uint8_t> seq;
    int eff_len = 0;
};

// Flat contiguous chunk of database target sequences for bounded-RAM streaming over 30M+ DBs.
struct TargetChunk {
    uint64_t start_global_id = 0;
    uint32_t count = 0;
    std::vector<std::string> names;     // size == count
    std::vector<uint8_t> seq_data;      // concatenated packed sequences (AA | MASK_BIT)
    std::vector<uint64_t> offsets;      // size == count + 1

    inline const uint8_t* seq_ptr(uint32_t local_id) const {
        return seq_data.data() + offsets[local_id];
    }
    inline int seq_len(uint32_t local_id) const {
        return static_cast<int>(offsets[local_id + 1] - offsets[local_id]);
    }
};

struct DbStats {
    uint64_t n_seqs = 0;
    uint64_t total_res = 0;
};

// Query position-specific scoring matrix and amino-acid profile.
struct QueryProfile {
    uint32_t q_id = 0;
    int len = 0;
    int eff_len = 0;
    std::vector<uint8_t> seq;           // [len], low 5 bits = AA, bit 7 = MASK_BIT
    std::vector<int8_t> pssm;           // [len * 21], in PSSM_SCALE (quarter-bit) units
    std::vector<float> freq;            // [len * 20], posterior AA frequencies per column
    std::vector<int8_t> gap_open;       // [len], positive gap-open cost in PSSM_SCALE units
    std::vector<int8_t> gap_ext;        // [len], positive gap-extend cost in PSSM_SCALE units
    std::vector<float> neff;            // [len], effective sequence count >= 1.0
    double lambda_u = B62_LAMBDA_UNGAPPED / PSSM_SCALE;
    double lambda_g = B62_LAMBDA_GAPPED / PSSM_SCALE;
    double k_g = B62_K_GAPPED;
    double bg_score_mean = 0.0;         // empirical null location (0 if uncalibrated)
    double bg_score_scale = 0.0;        // empirical null scale (0 if uncalibrated)
    bool has_profile = false;

    inline const int8_t* pssm_row(int pos) const {
        return pssm.data() + static_cast<size_t>(pos) * 21;
    }
    inline const float* freq_row(int pos) const {
        return freq.data() + static_cast<size_t>(pos) * AA_ALPHA;
    }
};

// Candidate pair produced by Part 1 prefilter inside one TargetChunk.
struct Candidate {
    uint32_t q_id = 0;
    uint32_t local_t_id = 0;
    int16_t ungapped_score = 0;
    int16_t best_diag = 0;
};

// Scored alignment hit (compact, used across streaming chunks and final output).
struct Hit {
    uint64_t t_global_id = 0;
    std::string target_name;
    double evalue = 1e30;
    double bitscore = 0.0;
    float raw_score = 0.0f;
    float cbs_adj = 0.0f;
    uint16_t q_beg = 0;
    uint16_t q_end = 0;
    uint16_t t_beg = 0;
    uint16_t t_end = 0;
};

// Alignment trace of a confident hit projected onto query columns for PSSM construction.
struct ProfileAlign {
    uint64_t t_global_id = 0;
    double evalue = 1e30;
    double bitscore = 0.0;
    float cbs_adj = 0.0f;
    uint16_t q_beg = 0;
    uint16_t q_end = 0;
    // Length == query.len: 0..19 AA, 20 X, 21 deletion in target, 22 outside local alignment.
    std::vector<uint8_t> aligned_t;
    // Per query column: number of target insertions immediately following this column (capped 255).
    std::vector<uint8_t> ins_after;
};

struct PrefilterOptions {
    int threads = 1;
    int iteration = 0;              // 0 = BLOSUM62, 1 = PSSM1, 2 = PSSM2
    int max_cands_per_query = 8000; // per-chunk candidate cap per query
    bool high_sensitivity = false;  // true for small/medium DBs (N_Q * N_T <= 6e8)
    bool use_msv = false;           // true when Q_aa * T_aa <= 1.2e13: exact 32-way AVX2 MSV all-pairs scan
    bool compact_index = false;     // true for very large DBs (>2M targets) for faster 5-mer scan
};

struct SearchOptions {
    int threads = 1;
    size_t chunk_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB FASTA streaming chunks
    int max_hits = MAX_HITS_PER_QUERY;
    double evalue_report = 1e6;
    double evalue_include = 5e-3;
};

// ---------------- Part 1 (io_mask.cpp, prefilter.cpp, main.cpp) ----------------

// Apply tantan-style tandem-repeat + SEG-style compositional soft-masking in-place (sets MASK_BIT).
void soft_mask_sequence(std::vector<uint8_t>& seq);
void soft_mask_span(uint8_t* seq, int len);

// Load all queries from queries.faa and apply soft-masking in parallel.
std::vector<QuerySeq> load_queries(const std::string& queries_path, int threads);

// Streaming FASTA chunk reader over db.faa (supports 30M+ targets in bounded RAM).
class TargetStream {
public:
    TargetStream(const std::string& db_path, size_t chunk_bytes, int threads);
    ~TargetStream();
    TargetStream(const TargetStream&) = delete;
    TargetStream& operator=(const TargetStream&) = delete;

    // Reset stream to beginning of db.faa for a new search iteration.
    void reset();
    // Read and soft-mask next chunk of targets. Returns false at EOF.
    bool next_chunk(TargetChunk& out);
    // Quick header/size scan or accumulated stats after first full pass.
    DbStats scan_stats();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Opaque query-side neighborhood k-mer index built once per iteration from active QueryProfiles.
class QueryIndex {
public:
    QueryIndex();
    ~QueryIndex();
    QueryIndex(QueryIndex&&) noexcept;
    QueryIndex& operator=(QueryIndex&&) noexcept;
    QueryIndex(const QueryIndex&) = delete;
    QueryIndex& operator=(const QueryIndex&) = delete;

    // Build query-side k-mer / spaced-seed neighborhood index from profiles.
    void build(const std::vector<QueryProfile>& profiles, const PrefilterOptions& opts);

    // Scan one TargetChunk against all indexed queries in parallel; returns per-query candidates
    // (cands[q_id] sorted deterministically by ungapped_score desc, local_t_id asc).
    void search_chunk(const TargetChunk& chunk,
                      const std::vector<QueryProfile>& profiles,
                      const PrefilterOptions& opts,
                      std::vector<std::vector<Candidate>>& cands_out) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ---------------- Part 2 (align_sw.cpp, profile.cpp) ----------------

// Initialize an Iteration-1 BLOSUM62 QueryProfile from a QuerySeq.
QueryProfile init_blosum_profile(const QuerySeq& q);

// Compute exact ungapped Karlin-Altschul lambda and gapped parameters for a QueryProfile.
void calibrate_profile_stats(QueryProfile& prof);

// Score a single query's candidates in one TargetChunk with AVX2 striped profile-SW,
// local-region Yu-Altschul CBS + null-2 bias correction, and Forward log-sum-exp rescoring on top hits.
// If collect_alignments is true, also returns query-projected alignments for hits with E <= e_include.
void score_chunk_candidates(const QueryProfile& prof,
                            const QuerySeq& qseq,
                            const TargetChunk& chunk,
                            const std::vector<Candidate>& cands,
                            const DbStats& db_stats,
                            bool use_forward_rescore,
                            bool collect_alignments,
                            double e_include,
                            double e_report,
                            std::vector<Hit>& hits_out,
                            std::vector<ProfileAlign>& aligns_out);

// Build next-iteration QueryProfile from collected confident ProfileAlign hits using
// 90%-identity filtering, per-region Henikoff weights, Dirichlet/BLOSUM pseudocounts,
// and column-specific gap penalties.
QueryProfile build_next_profile(const QuerySeq& qseq,
                                const QueryProfile& prev_prof,
                                const std::vector<ProfileAlign>& aligns);

// Re-score top hits using symmetric profile-profile local alignment when both query and target
// have profiles (e.g. all-vs-all or target-profile enriched small/medium databases).
void rescore_profile_profile(const std::vector<QueryProfile>& q_profiles,
                             const std::vector<QueryProfile>& t_profiles,
                             const std::vector<int>& global_to_tprof,
                             const DbStats& db_stats,
                             int threads,
                             std::vector<std::vector<Hit>>& all_hits);

}  // namespace crestsearch
