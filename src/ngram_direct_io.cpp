#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ngram_direct_io.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4 {
namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline void acquire_slot_lock(uint8_t* lock_ptr) {
    while (__atomic_exchange_n(lock_ptr, 1, __ATOMIC_ACQUIRE) != 0) {
        while (__atomic_load_n(lock_ptr, __ATOMIC_RELAXED) != 0) {
            cpu_relax();
        }
    }
}

inline void release_slot_lock(uint8_t* lock_ptr) {
    __atomic_store_n(lock_ptr, 0, __ATOMIC_RELEASE);
}

inline void dequantize_row_to_f32(const int8_t* src,
                                  size_t cols,
                                  uint16_t scale_f16_bits,
                                  bool has_scales,
                                  float* dst) {
#if defined(__AVX2__) && defined(__F16C__)
    const float scale_val = has_scales ? NgramDirectReader::f16_to_f32(scale_f16_bits) : 1.0f;
    // Use _mm256_cvtph_ps for hardware F16C conversion when scales are present
    const __m256 vscale = has_scales
                              ? _mm256_cvtph_ps(_mm_set1_epi16(static_cast<int16_t>(scale_f16_bits)))
                              : _mm256_set1_ps(1.0f);
    size_t c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
        const __m256i v32 = _mm256_cvtepi8_epi32(v8);
        const __m256 vf = _mm256_cvtepi32_ps(v32);
        const __m256 scaled = _mm256_mul_ps(vf, vscale);
        _mm256_storeu_ps(dst + c, scaled);
    }
    for (; c < cols; ++c) {
        dst[c] = static_cast<float>(src[c]) * scale_val;
    }
#else
    const float scale_val = has_scales ? NgramDirectReader::f16_to_f32(scale_f16_bits) : 1.0f;
    for (size_t c = 0; c < cols; ++c) {
        dst[c] = static_cast<float>(src[c]) * scale_val;
    }
#endif
}

inline void dequantize_row_to_f16(const int8_t* src,
                                  size_t cols,
                                  uint16_t scale_f16_bits,
                                  bool has_scales,
                                  uint16_t* dst_f16) {
#if defined(__AVX2__) && defined(__F16C__)
    const float scale_val = has_scales ? NgramDirectReader::f16_to_f32(scale_f16_bits) : 1.0f;
    const __m256 vscale = has_scales
                              ? _mm256_cvtph_ps(_mm_set1_epi16(static_cast<int16_t>(scale_f16_bits)))
                              : _mm256_set1_ps(1.0f);
    size_t c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + c));
        const __m256i v32 = _mm256_cvtepi8_epi32(v8);
        const __m256 vf = _mm256_cvtepi32_ps(v32);
        const __m256 scaled = _mm256_mul_ps(vf, vscale);
        const __m128i h8 = _mm256_cvtps_ph(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_f16 + c), h8);
    }
    for (; c < cols; ++c) {
        dst_f16[c] = NgramDirectReader::f32_to_f16(static_cast<float>(src[c]) * scale_val);
    }
#else
    const float scale_val = has_scales ? NgramDirectReader::f16_to_f32(scale_f16_bits) : 1.0f;
    for (size_t c = 0; c < cols; ++c) {
        dst_f16[c] = NgramDirectReader::f32_to_f16(static_cast<float>(src[c]) * scale_val);
    }
#endif
}

}  // namespace

float NgramDirectReader::f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t out_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            out_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1FU) {
        out_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        out_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out_bits, sizeof(f));
    return f;
}

uint16_t NgramDirectReader::f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));

    const uint32_t sign = (x >> 16) & 0x8000U;
    const uint32_t abs_x = x & 0x7FFFFFFFU;

    if (abs_x >= 0x7F800000U) {
        const uint32_t nan_mant = (abs_x > 0x7F800000U) ? 0x0200U | ((abs_x >> 13) & 0x03FFU) : 0U;
        return static_cast<uint16_t>(sign | 0x7C00U | nan_mant);
    }
    if (abs_x > 0x477FEFFFU) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (abs_x < 0x38800000U) {
        const uint32_t exp = (abs_x >> 23);
        if (exp < 102) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t mant = 0x00800000U | (abs_x & 0x007FFFFFU);
        const uint32_t shift = 126 - exp;
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1U << shift) - 1U);
        const uint32_t half = 1U << (shift - 1U);
        if (rem > half || (rem == half && (sub & 1U))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    uint32_t biased = ((abs_x >> 23) - 112U) << 10;
    uint32_t mant = (abs_x >> 13) & 0x03FFU;
    uint32_t round_bits = abs_x & 0x1FFFU;
    uint32_t res = sign | biased | mant;
    if (round_bits > 0x1000U || (round_bits == 0x1000U && (res & 1U))) {
        ++res;
    }
    return static_cast<uint16_t>(res);
}

NgramDirectReader::NgramDirectReader(const std::filesystem::path& bin_path, const NgramTableMeta& meta)
    : meta_(meta) {
    if (meta_.row_bytes > SECTOR_SIZE) {
        throw std::runtime_error("Unsupported row_bytes > 4096: " + std::to_string(meta_.row_bytes));
    }
    if (meta_.table_ov_type != "i8") {
        throw std::runtime_error("Expected i8 n-gram table, got: " + meta_.table_ov_type);
    }

    if (meta_.has_scales) {
        std::ifstream ifs(bin_path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open n-gram bin file for scales: " + bin_path.string());
        }
        scales_f16_.resize(static_cast<size_t>(meta_.scale_rows));
        ifs.seekg(static_cast<std::streamoff>(meta_.scale_byte_offset), std::ios::beg);
        const std::streamsize want_bytes =
            static_cast<std::streamsize>(scales_f16_.size() * sizeof(uint16_t));
        if (!ifs.read(reinterpret_cast<char*>(scales_f16_.data()), want_bytes)) {
            throw std::runtime_error("Failed to read n-gram f16 scales from " + bin_path.string());
        }
    }

    fd_ = ::open(bin_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0 && errno == EINVAL) {
        const char* allow_fb = std::getenv("ALLOW_BUFFERED_FALLBACK");
        if (allow_fb && std::string(allow_fb) == "1") {
            std::cerr << "[NgramDirectReader] WARNING: O_DIRECT returned EINVAL on " << bin_path
                      << "; falling back to buffered O_RDONLY because ALLOW_BUFFERED_FALLBACK=1\n";
            fd_ = ::open(bin_path.c_str(), O_RDONLY);
        }
    }
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open " + bin_path.string() + " with O_DIRECT: " +
                                 std::strerror(errno));
    }

    const int max_threads = std::max(1, omp_get_max_threads());
    bounce_bufs_.resize(static_cast<size_t>(max_threads), nullptr);
    for (int t = 0; t < max_threads; ++t) {
        void* buf = nullptr;
        if (posix_memalign(&buf, SECTOR_SIZE, BOUNCE_SIZE) != 0 || buf == nullptr) {
            throw std::runtime_error("posix_memalign failed for O_DIRECT bounce buffer");
        }
        std::memset(buf, 0, BOUNCE_SIZE);
        bounce_bufs_[static_cast<size_t>(t)] = static_cast<uint8_t*>(buf);
    }

    cache_tags_.assign(CACHE_SLOTS, 0ULL);
    cache_locks_.assign(CACHE_SLOTS, 0U);
    void* vals_ptr = nullptr;
    if (posix_memalign(&vals_ptr, 64, CACHE_SLOTS * meta_.row_bytes) != 0 || vals_ptr == nullptr) {
        throw std::runtime_error("posix_memalign failed for n-gram hot-row cache");
    }
    cache_vals_ = static_cast<int8_t*>(vals_ptr);
    std::memset(cache_vals_, 0, CACHE_SLOTS * meta_.row_bytes);

    std::cout << "[NgramDirectReader] Opened " << bin_path << " with O_DIRECT | rows="
              << meta_.num_rows << " cols=" << meta_.cols
              << " | hot-row cache=" << (cache_memory_bytes() / (1024.0 * 1024.0)) << " MiB"
              << " | scales=" << (scales_f16_.size() * sizeof(uint16_t) / (1024.0 * 1024.0))
              << " MiB | threads=" << max_threads << std::endl;
}

NgramDirectReader::~NgramDirectReader() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    for (uint8_t* ptr : bounce_bufs_) {
        std::free(ptr);
    }
    bounce_bufs_.clear();
    if (cache_vals_ != nullptr) {
        std::free(cache_vals_);
        cache_vals_ = nullptr;
    }
}

template <typename IndexT, typename OutT, bool ToF16>
void NgramDirectReader::fetch_rows_impl(const IndexT* row_ids, size_t n_rows, OutT* out) {
    if (n_rows == 0) {
        return;
    }

    const size_t cols = static_cast<size_t>(meta_.cols);
    const size_t row_bytes = meta_.row_bytes;
    const uint64_t base_offset = meta_.table_byte_offset;
    const int64_t num_rows = meta_.num_rows;
    const bool has_scales = meta_.has_scales && !scales_f16_.empty();

    std::atomic<bool> io_error{false};
    std::atomic<bool> bounds_error{false};
    std::atomic<int64_t> bad_row{-1};
    uint64_t local_hits = 0;
    uint64_t local_misses = 0;

#pragma omp parallel for schedule(dynamic, 1) reduction(+ : local_hits, local_misses) if (n_rows > 16)
    for (size_t i = 0; i < n_rows; ++i) {
        if (io_error.load(std::memory_order_relaxed)) {
            continue;
        }
        const int64_t row_id = static_cast<int64_t>(row_ids[i]);
        if (row_id < 0 || row_id >= num_rows) {
            bad_row.store(row_id, std::memory_order_relaxed);
            bounds_error.store(true, std::memory_order_relaxed);
            io_error.store(true, std::memory_order_relaxed);
            continue;
        }

        const uint64_t uid = static_cast<uint64_t>(row_id);
        const uint64_t slot = hash_slot(uid);
        const uint64_t want_tag = uid + 1ULL;

        int8_t local_row[4096];
        bool hit = false;

        acquire_slot_lock(&cache_locks_[slot]);
        if (cache_tags_[slot] == want_tag) {
            std::memcpy(local_row, cache_vals_ + slot * row_bytes, row_bytes);
            hit = true;
        }
        release_slot_lock(&cache_locks_[slot]);

        if (hit) {
            ++local_hits;
        } else {
            ++local_misses;
            const uint64_t exact_offset = base_offset + uid * static_cast<uint64_t>(row_bytes);
            const uint64_t aligned_offset = exact_offset & ~static_cast<uint64_t>(SECTOR_SIZE - 1ULL);
            const size_t delta = static_cast<size_t>(exact_offset - aligned_offset);
            const size_t read_len = (delta + row_bytes <= SECTOR_SIZE) ? SECTOR_SIZE : BOUNCE_SIZE;

            const int tid = omp_get_thread_num();
            uint8_t* bounce = bounce_bufs_[static_cast<size_t>(tid)];

            size_t total_read = 0;
            bool read_ok = true;
            while (total_read < read_len) {
                const ssize_t n = ::pread(fd_,
                                          bounce + total_read,
                                          read_len - total_read,
                                          static_cast<off_t>(aligned_offset + total_read));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    read_ok = false;
                    break;
                }
                if (n == 0) {
                    read_ok = false;
                    break;
                }
                total_read += static_cast<size_t>(n);
            }

            if (!read_ok) {
                io_error.store(true, std::memory_order_relaxed);
                continue;
            }

            std::memcpy(local_row, bounce + delta, row_bytes);

            acquire_slot_lock(&cache_locks_[slot]);
            std::memcpy(cache_vals_ + slot * row_bytes, local_row, row_bytes);
            cache_tags_[slot] = want_tag;
            release_slot_lock(&cache_locks_[slot]);
        }

        const uint16_t scale_bits = has_scales ? scales_f16_[uid] : 0x3C00U;
        if constexpr (ToF16) {
            dequantize_row_to_f16(local_row, cols, scale_bits, has_scales, out + i * cols);
        } else {
            dequantize_row_to_f32(local_row, cols, scale_bits, has_scales, out + i * cols);
        }
    }

    cache_hits_.fetch_add(local_hits, std::memory_order_relaxed);
    cache_misses_.fetch_add(local_misses, std::memory_order_relaxed);

    if (io_error.load(std::memory_order_relaxed)) {
        if (bounds_error.load(std::memory_order_relaxed)) {
            throw std::out_of_range("N-gram row_id out of bounds: " +
                                    std::to_string(bad_row.load(std::memory_order_relaxed)));
        }
        throw std::runtime_error("O_DIRECT pread failed on n-gram embedding table");
    }
}

void NgramDirectReader::fetch_rows_f32(const int64_t* row_ids, size_t n_rows, float* out_f32) {
    fetch_rows_impl<int64_t, float, false>(row_ids, n_rows, out_f32);
}

void NgramDirectReader::fetch_rows_f32(const int32_t* row_ids, size_t n_rows, float* out_f32) {
    fetch_rows_impl<int32_t, float, false>(row_ids, n_rows, out_f32);
}

void NgramDirectReader::fetch_rows_f16(const int64_t* row_ids, size_t n_rows, uint16_t* out_f16_bits) {
    fetch_rows_impl<int64_t, uint16_t, true>(row_ids, n_rows, out_f16_bits);
}

void NgramDirectReader::fetch_rows_f16(const int32_t* row_ids, size_t n_rows, uint16_t* out_f16_bits) {
    fetch_rows_impl<int32_t, uint16_t, true>(row_ids, n_rows, out_f16_bits);
}

bool NgramDirectReader::verify_row(int64_t row_id, const std::filesystem::path& bin_path) {
    if (row_id < 0 || row_id >= meta_.num_rows) {
        std::cerr << "[Verify] Row " << row_id << " out of bounds [0, " << meta_.num_rows << ")\n";
        return false;
    }

    const size_t cols = static_cast<size_t>(meta_.cols);
    std::vector<int8_t> raw(cols);
    {
        std::ifstream ifs(bin_path, std::ios::binary);
        if (!ifs) {
            std::cerr << "[Verify] Failed to open reference file: " << bin_path << "\n";
            return false;
        }
        const uint64_t exact_offset =
            meta_.table_byte_offset + static_cast<uint64_t>(row_id) * static_cast<uint64_t>(meta_.row_bytes);
        ifs.seekg(static_cast<std::streamoff>(exact_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(cols))) {
            std::cerr << "[Verify] Failed to read reference row " << row_id << "\n";
            return false;
        }
    }

    const float ref_scale =
        (meta_.has_scales && !scales_f16_.empty()) ? f16_to_f32(scales_f16_[static_cast<size_t>(row_id)]) : 1.0f;

    std::vector<float> got_miss(cols, 0.0f);
    std::vector<float> got_hit(cols, 0.0f);
    fetch_rows_f32(&row_id, 1, got_miss.data());
    fetch_rows_f32(&row_id, 1, got_hit.data());

    float max_diff = 0.0f;
    float max_hit_diff = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
        const float ref_val = static_cast<float>(raw[c]) * ref_scale;
        max_diff = std::max(max_diff, std::fabs(got_miss[c] - ref_val));
        max_hit_diff = std::max(max_hit_diff, std::fabs(got_hit[c] - ref_val));
    }

    const bool ok = (max_diff < 1e-3f) && (max_hit_diff < 1e-3f);
    std::cout << "[Verify] row=" << row_id << " scale=" << ref_scale
              << " max_abs_diff_miss=" << max_diff << " max_abs_diff_hit=" << max_hit_diff
              << " -> " << (ok ? "PASS" : "FAIL") << std::endl;
    return ok;
}

}  // namespace qwen4
