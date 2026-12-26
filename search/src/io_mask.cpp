#include "common.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace crestsearch {
namespace {

void mark(uint8_t* seq, int begin, int end) {
    for (int i = begin; i < end; ++i) seq[i] |= MASK_BIT;
}

bool dominant_pair(const int* counts) {
    int first = 0, second = 0;
    for (int a = 0; a < AA_ALPHA; ++a) {
        int n = counts[a];
        second = std::max(second, std::min(n, first));
        first = std::max(first, n);
    }
    return first + second >= 17;
}

// H = log2(W) - sum(n * log2(n)) / W. Tabulate the change on adding
// one residue, so the sliding window needs no logs or floating point work.
template<int w>
void mask_entropy(uint8_t* seq, int len) {
    if (len < w) return;
    constexpr int scale = 100000;
    static const auto delta = [] {
        std::array<int, w + 1> d{};
        int prev = 0;
        for (int i = 1; i <= w; ++i) {
            int v = std::lround(scale * i * std::log2(i));
            d[i] = v - prev;
            prev = v;
        }
        return d;
    }();
    const int trigger = std::lround(scale * w * (std::log2(w) - (w == 12 ? 2.2 : 2.65)));
    const int extend = std::lround(scale * w * (std::log2(w) - (w == 12 ? 2.5 : 2.95)));
    // A 9+8 split with all remaining letters distinct minimizes the sum
    // for a dominant pair. Avoid scanning counts for ordinary windows.
    const int pair_min = std::lround(scale * 9 * std::log2(9)) + scale * 8 * 3;
    int counts[32]{};
    int sum = 0;
    for (int i = 0; i < w; ++i) sum += delta[++counts[seq[i] & AA_CODE_MASK]];
    int start = 0;
    bool active = false;
    for (int i = w;; ++i) {
        bool pair = false;
        if (w == 30 && sum >= pair_min) [[unlikely]]
            pair = sum < trigger && dominant_pair(counts);
        if (sum < extend && !pair) {
            if (active) mark(seq, start, i - 1);
            start = i - w + 1;
            active = false;
        } else if (sum >= trigger || pair) {
            active = true;
        }
        if (i == len) break;
        sum -= delta[counts[seq[i - w] & AA_CODE_MASK]--];
        sum += delta[++counts[seq[i] & AA_CODE_MASK]];
    }
    if (active) mark(seq, start, len);
}

void mask_composition_w30(uint8_t* seq, int len) {
    mask_entropy<30>(seq, len);
}

constexpr int window = 16;
constexpr int repeat_threshold = 39;

#ifdef __AVX2__
// Each byte lane follows one lag. The sum over 16 scores is in [-64,176],
// so offset it by -64 to compare signed bytes without losing precision.
struct alignas(32) ScoreRow {
    int8_t low[32]{}, high[32]{};
};
constexpr auto rows = [] {
    std::array<ScoreRow, 32> table{};
    for (int a = 0; a < 32; ++a) {
        const auto& row = BLOSUM62[std::min(a, int(AA_X))];
        for (int b = 0; b < 32; ++b) {
            table[a].low[b] = row[b % 16];
            table[a].high[b] = row[std::min(16 + b % 16, int(AA_X))];
        }
    }
    return table;
}();

void mask_repeats(uint8_t* seq, int len) {
    if (len <= window) return;
    alignas(32) uint8_t head[64];
    std::memset(head, AA_X, 32);
    std::memcpy(head + 32, seq, std::min(len, 32));
    __m256i ring[window]{};
    __m256i sum = _mm256_set1_epi8(-64);
    for (int i = 0; i < len; ++i) {
        const auto& row = rows[seq[i] & AA_CODE_MASK];
        const auto* ptr = i < 32 ? head + i : seq + (i - 32);
        auto keys = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),
                                     _mm256_set1_epi8(AA_CODE_MASK));
        auto lo = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(row.low)), keys);
        auto hi = _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(row.high)), keys);
        auto scores = _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16(keys, 3));
        auto& old = ring[i % window];
        sum = _mm256_add_epi8(sum, _mm256_sub_epi8(scores, old));
        old = scores;
        auto hit = _mm256_cmpgt_epi8(sum, _mm256_set1_epi8(repeat_threshold - 65));
        unsigned lags = _mm256_movemask_epi8(hit) & ~3u;
        if (lags && i >= window) {
            int start = i + 1 - window;
            lags &= ~0u << std::max(0, 32 - start);
            if (!lags) continue;
            mark(seq, start, i + 1);
            while (lags) {
                int lag = 32 - std::countr_zero(lags);
                mark(seq, start - lag, i + 1 - lag);
                lags &= lags - 1;
            }
        }
    }
}
#else
void mask_repeats(uint8_t* seq, int len) {
    auto code = [seq](int i) { return std::min<int>(seq[i] & AA_CODE_MASK, AA_X); };
    for (int p = 1; p <= 30 && p + window <= len; ++p) {
        auto score = [&](int i) {
            return BLOSUM62[code(i)][code(i - p)];
        };
        int sum = 0;
        for (int i = p; i < len; ++i) {
            sum += score(i);
            if (i >= window + p) sum -= score(i - window);
            if (i + 1 >= window + p && sum >= repeat_threshold) {
                mark(seq, i + 1 - window, i + 1);
                mark(seq, i + 1 - window - p, i + 1 - p);
            }
        }
    }
}
#endif

constexpr size_t read_size = 8u << 20;

bool space(unsigned char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

const char* header(const char* p, const char* end, const char* begin) {
    while (p < end) {
        p = static_cast<const char*>(std::memchr(p, '>', end - p));
        if (!p) break;
        if (p == begin || p[-1] == '\n' || p[-1] == '\r') return p;
        ++p;
    }
    return end;
}

const char* header_end(const char* p, const char* end) {
    while (p < end && *p != '\n' && *p != '\r') ++p;
    return p;
}

uint64_t count_residues(const char* p, const char* end) {
    uint64_t n = 0;
#ifdef __AVX2__
    for (; end - p >= 32; p += 32) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        auto shifted = _mm256_sub_epi8(v, _mm256_set1_epi8('\t'));
        auto ws = _mm256_cmpeq_epi8(_mm256_subs_epu8(shifted, _mm256_set1_epi8(4)),
                                    _mm256_setzero_si256());
        ws = _mm256_or_si256(ws, _mm256_cmpeq_epi8(v, _mm256_set1_epi8(' ')));
        n += 32 - std::popcount(unsigned(_mm256_movemask_epi8(ws)));
    }
#endif
    for (; p != end; ++p) n += !space(*p);
    return n;
}

void parse(const char* data, size_t size, int threads, TargetChunk& out) {
    out.names.clear();
    out.seq_data.clear();
    out.seq_data.resize(size);
    out.offsets.clear();
    out.offsets.push_back(0);
    size_t n = 0;
    const char* end = data + size;
    auto p = header(data, end, data);
    while (p != end) {
        auto eol = header_end(++p, end);
        while (p < eol && space(*p)) ++p;
        auto name = p;
        while (p < eol && !space(*p)) ++p;
        if (name == p) throw std::runtime_error("Empty FASTA identifier");
        out.names.emplace_back(name, p);
        auto next = header(eol, end, data);
        for (p = eol; p != next; ++p) {
            unsigned char c = *p;
            out.seq_data[n] = aa_to_code(c);
            n += !space(c);
        }
        if (n - out.offsets.back() > INT_MAX) throw std::length_error("FASTA sequence too long");
        out.offsets.push_back(n);
    }
    out.seq_data.resize(n);
    out.count = out.names.size();
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (uint32_t i = 0; i < out.count; ++i)
        soft_mask_span(out.seq_data.data() + out.offsets[i], out.seq_len(i));
}

}  // namespace

void soft_mask_span(uint8_t* seq, int len) {
    mask_entropy<12>(seq, len);
    mask_composition_w30(seq, len);
    mask_repeats(seq, len);
}

void soft_mask_sequence(std::vector<uint8_t>& seq) {
    soft_mask_span(seq.data(), static_cast<int>(seq.size()));
}

struct TargetStream::Impl {
    int fd;
    size_t limit;
    size_t file_size;
    int threads;
    bool small, eof = false, have_stats = false, served = false;
    uint64_t next_id = 0;
    DbStats stats;
    TargetChunk cache;
    const TargetChunk* last_output = nullptr;
    const uint8_t* last_data = nullptr;
    std::vector<char> raw;
    size_t begin = 0, consumed = 0;

    Impl(const std::string& path, size_t bytes, int nt)
        : limit(std::max<size_t>(bytes, 1)), threads(std::max(nt, 1)) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "Cannot open FASTA");
        struct stat info{};
        if (fstat(fd, &info) < 0) {
            int error = errno;
            close(fd);
            throw std::system_error(error, std::generic_category(), "Cannot stat FASTA");
        }
        file_size = info.st_size;
        small = S_ISREG(info.st_mode) && file_size <= limit;
    }
    ~Impl() { close(fd); }

    void rewind_file() {
        if (lseek(fd, 0, SEEK_SET) < 0)
            throw std::system_error(errno, std::generic_category(), "Cannot rewind FASTA");
        next_id = begin = consumed = 0;
        raw.clear();
        eof = false;
    }

    // Preserve the unread suffix between chunks. A single oversized record
    // is allowed to cross the limit and is delivered intact.
    size_t read_records() {
        begin += consumed;
        consumed = 0;
        if (begin == raw.size() && eof) return 0;
        if (raw.empty()) raw.reserve(small ? file_size : limit + read_size);
        size_t checked = 0;
        for (;;) {
            size_t used = raw.size() - begin;
            if (used > limit) {
                auto data = raw.data() + begin;
                if (!checked) {
                    for (size_t i = limit; i > 0; --i)
                        if (data[i] == '>' && (data[i-1] == '\n' || data[i-1] == '\r')) return consumed = i;
                    checked = limit + 1;
                }
                auto next = header(data + checked, data + used, data);
                if (next != data + used) return consumed = next - data;
                checked = used;
            }
            if (eof) return consumed = used;
            if (begin) {
                raw.erase(raw.begin(), raw.begin() + begin);
                begin = 0;
            }
            const size_t take = small ? std::min(file_size - used, read_size) : read_size;
            if (!take) return consumed = used;
            raw.resize(used + take);
            ssize_t n;
            do { n = read(fd, raw.data() + used, take); } while (n < 0 && errno == EINTR);
            if (n < 0) throw std::system_error(errno, std::generic_category(), "Cannot read FASTA");
            raw.resize(used + n);
            eof = n == 0;
        }
    }

    void cache_small() {
        if (have_stats) return;
        if (auto bytes = read_records()) parse(raw.data(), bytes, threads, cache);
        stats = {cache.count, cache.seq_data.size()};
        have_stats = true;
        std::vector<char>().swap(raw);
        consumed = 0;
    }
};

TargetStream::TargetStream(const std::string& path, size_t bytes, int threads)
    : impl_(new Impl(path, bytes, threads)) {}

TargetStream::~TargetStream() { delete impl_; }

void TargetStream::reset() {
    if (impl_->small) impl_->served = false;
    else impl_->rewind_file();
}

bool TargetStream::next_chunk(TargetChunk& out) {
    auto& s = *impl_;
    if (s.small) {
        s.cache_small();
        if (s.served || !s.cache.count) return false;
        // The search keeps its chunk intact across iterations. New destinations
        // still receive independent owning vectors from the parsed cache.
        if (s.last_output != &out || s.last_data != out.seq_data.data() ||
            out.count != s.cache.count || out.seq_data.size() != s.cache.seq_data.size() ||
            out.names.size() != s.cache.count || out.offsets.size() != s.cache.offsets.size()) {
            out = s.cache;
            s.last_output = &out;
            s.last_data = out.seq_data.data();
        }
        out.start_global_id = 0;
        s.served = true;
        return true;
    }
    while (auto bytes = s.read_records()) {
        parse(s.raw.data() + s.begin, bytes, s.threads, out);
        if (out.count == 0) continue;
        out.start_global_id = s.next_id;
        s.next_id += out.count;
        return true;
    }
    return false;
}

DbStats TargetStream::scan_stats() {
    auto& s = *impl_;
    if (s.small) s.cache_small();
    if (s.have_stats) return s.stats;
    // Use independent offsets so even a mid-pass stats call preserves the
    // stream cursor. Split on headers and count full records in parallel.
    struct stat info{};
    if (fstat(s.fd, &info) < 0)
        throw std::system_error(errno, std::generic_category(), "Cannot stat FASTA");
    uint64_t n = 0, total = 0;
    std::vector<char> block(read_size);
    off_t pos = 0;
    bool in_header = false, line_start = true;
    while (pos < info.st_size) {
        ssize_t got;
        do { got = pread(s.fd, block.data(), block.size(), pos); } while (got < 0 && errno == EINTR);
        if (got < 0) throw std::system_error(errno, std::generic_category(), "Cannot scan FASTA");
        if (got == 0) throw std::runtime_error("Truncated FASTA");
        pos += got;
        const char* data = block.data();
        const char* end = data + got;
        auto first = in_header ? header_end(data, end) : data;
        if (first != end) in_header = false;
        auto record = first;
        if (record == data && !line_start && record < end) ++record;
        record = header(record, end, data);
        total += count_residues(first, record);
        constexpr size_t step = 512u << 10;
        #pragma omp parallel for num_threads(s.threads) reduction(+:n,total) reduction(||:in_header) schedule(static)
        for (size_t off = 0; off < size_t(end - record); off += step) {
            auto p = header(record + off, end, data);
            auto stop = record + off + std::min(step, size_t(end - (record + off)));
            while (p < stop) {
                ++n;
                auto seq = header_end(p, end);
                if (seq == end) in_header = true;
                p = header(seq, end, data);
                total += count_residues(seq, p);
            }
        }
        line_start = end[-1] == '\n' || end[-1] == '\r';
    }
    s.stats = {n, total};
    s.have_stats = true;
    return s.stats;
}

std::vector<QuerySeq> load_queries(const std::string& path, int threads) {
    TargetStream stream(path, 64u << 20, threads);
    std::vector<QuerySeq> queries;
    TargetChunk chunk;
    while (stream.next_chunk(chunk)) {
        queries.reserve(queries.size() + chunk.count);
        for (uint32_t i = 0; i < chunk.count; ++i) {
            QuerySeq q;
            q.id = queries.size();
            q.name = std::move(chunk.names[i]);
            q.seq.assign(chunk.seq_data.begin() + chunk.offsets[i],
                         chunk.seq_data.begin() + chunk.offsets[i + 1]);
            q.eff_len = std::max<int>(1, std::count_if(q.seq.begin(), q.seq.end(),
                                                       [](auto aa) { return aa < AA_X; }));
            queries.push_back(std::move(q));
        }
    }
    return queries;
}

}  // namespace crestsearch
