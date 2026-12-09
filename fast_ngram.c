#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <immintrin.h>
#include <omp.h>

#define CACHE_SLOTS (1U << 21) /* 2,097,152 slots (~272 MB) */
#define CACHE_MASK  (CACHE_SLOTS - 1U)
#define ALIGN_BYTES 4096U

typedef struct {
    int fd;
    int64_t base_offset;
    int64_t num_rows;
    int32_t row_bytes;
    int32_t num_threads;
    const uint16_t *scales_f16;
    uint8_t **thread_bufs;
    uint8_t *cache_locks;  /* 1-byte per-slot atomic spinlock (2 MB) */
    uint64_t *cache_tags;  /* 0 = empty; otherwise (uint64_t)row_id + 1ULL */
    float *cache_vals;
} NgramContext;

static inline uint32_t hash_row_id(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)(x & CACHE_MASK);
}

static inline void slot_lock(uint8_t *lock_ptr) {
    while (__atomic_exchange_n(lock_ptr, 1U, __ATOMIC_ACQUIRE) != 0U) {
        while (__atomic_load_n(lock_ptr, __ATOMIC_RELAXED) != 0U) {
            _mm_pause();
        }
    }
}

static inline void slot_unlock(uint8_t *lock_ptr) {
    __atomic_store_n(lock_ptr, 0U, __ATOMIC_RELEASE);
}

static inline void dequant_row_avx2(const int8_t *src_i8, uint16_t scale_u16, float *dst_f32, int32_t cols) {
    __m128i s16 = _mm_set1_epi16((short)scale_u16);
    __m256 scale_vec = _mm256_cvtph_ps(s16);

    int32_t j = 0;
    for (; j + 8 <= cols; j += 8) {
        __m128i v8 = _mm_loadl_epi64((const __m128i *)(src_i8 + j));
        __m256i v32 = _mm256_cvtepi8_epi32(v8);
        __m256 vf = _mm256_cvtepi32_ps(v32);
        __m256 out = _mm256_mul_ps(vf, scale_vec);
        _mm256_storeu_ps(dst_f32 + j, out);
    }
    if (j < cols) {
        float scale_f = _cvtsh_ss(scale_u16);
        for (; j < cols; ++j) {
            dst_f32[j] = (float)src_i8[j] * scale_f;
        }
    }
}

void *ngram_init(const char *bin_path, int64_t base_offset, int64_t num_rows, int32_t row_bytes, const uint16_t *scales_f16) {
    if (!bin_path || base_offset < 0 || num_rows <= 0 || row_bytes <= 0 || row_bytes > 2048 || !scales_f16) {
        fprintf(stderr, "[C-Accel] Invalid init arguments (row_bytes=%d)\n", row_bytes);
        return NULL;
    }

    int fd = open(bin_path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        fprintf(stderr, "[C-Accel] Failed to open %s with O_DIRECT: %s\n", bin_path, strerror(errno));
        return NULL;
    }

    int max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
    if (max_t > 64) max_t = 64;

    NgramContext *ctx = (NgramContext *)calloc(1, sizeof(NgramContext));
    if (!ctx) {
        close(fd);
        return NULL;
    }

    ctx->fd = fd;
    ctx->base_offset = base_offset;
    ctx->num_rows = num_rows;
    ctx->row_bytes = row_bytes;
    ctx->num_threads = max_t;
    ctx->scales_f16 = scales_f16;

    ctx->thread_bufs = (uint8_t **)calloc((size_t)max_t, sizeof(uint8_t *));
    ctx->cache_locks = (uint8_t *)calloc((size_t)CACHE_SLOTS, sizeof(uint8_t));
    ctx->cache_tags = (uint64_t *)calloc((size_t)CACHE_SLOTS, sizeof(uint64_t));
    ctx->cache_vals = (float *)aligned_alloc(64, (size_t)CACHE_SLOTS * (size_t)row_bytes * sizeof(float));

    if (!ctx->thread_bufs || !ctx->cache_locks || !ctx->cache_tags || !ctx->cache_vals) {
        fprintf(stderr, "[C-Accel] Failed to allocate cache memory\n");
        if (ctx->thread_bufs) free(ctx->thread_bufs);
        if (ctx->cache_locks) free(ctx->cache_locks);
        if (ctx->cache_tags) free(ctx->cache_tags);
        if (ctx->cache_vals) free(ctx->cache_vals);
        close(fd);
        free(ctx);
        return NULL;
    }

    for (int t = 0; t < max_t; ++t) {
        void *buf = NULL;
        if (posix_memalign(&buf, ALIGN_BYTES, ALIGN_BYTES * 2U) != 0 || !buf) {
            fprintf(stderr, "[C-Accel] posix_memalign failed for thread %d\n", t);
            for (int k = 0; k < t; ++k) free(ctx->thread_bufs[k]);
            free(ctx->thread_bufs);
            free(ctx->cache_locks);
            free(ctx->cache_tags);
            free(ctx->cache_vals);
            close(fd);
            free(ctx);
            return NULL;
        }
        ctx->thread_bufs[t] = (uint8_t *)buf;
    }

    return (void *)ctx;
}

int ngram_fetch_f32(void *vctx, const int32_t *row_indices, int64_t n_rows, float *out_f32) {
    NgramContext *ctx = (NgramContext *)vctx;
    if (!ctx || !row_indices || !out_f32 || n_rows <= 0) {
        return -1;
    }

    const int32_t cols = ctx->row_bytes;
    const int64_t num_rows = ctx->num_rows;
    const int fd = ctx->fd;
    const int64_t base_offset = ctx->base_offset;
    const uint16_t *scales_f16 = ctx->scales_f16;
    uint8_t *cache_locks = ctx->cache_locks;
    uint64_t *cache_tags = ctx->cache_tags;
    float *cache_vals = ctx->cache_vals;
    const size_t row_f32_bytes = (size_t)cols * sizeof(float);

    int err_flag = 0;

    #pragma omp parallel for schedule(dynamic, 1) if(n_rows > 16)
    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t row_id = (int64_t)row_indices[i];
        float *dst = out_f32 + i * (int64_t)cols;

        if (row_id < 0 || row_id >= num_rows) {
            memset(dst, 0, row_f32_bytes);
            continue;
        }

        const uint64_t expected_tag = (uint64_t)row_id + 1ULL;
        const uint32_t slot = hash_row_id((uint64_t)row_id);
        float *slot_ptr = cache_vals + (size_t)slot * (size_t)cols;

        /* Thread-safe cache lookup */
        int hit = 0;
        slot_lock(&cache_locks[slot]);
        if (cache_tags[slot] == expected_tag) {
            memcpy(dst, slot_ptr, row_f32_bytes);
            hit = 1;
        }
        slot_unlock(&cache_locks[slot]);

        if (hit) {
            continue;
        }

        /* Cache miss: unbuffered 4K-aligned O_DIRECT pread + AVX2 dequant outside lock */
        int tid = omp_get_thread_num();
        if (tid < 0 || tid >= ctx->num_threads) tid = 0;
        uint8_t *buf = ctx->thread_bufs[tid];

        int64_t exact_offset = base_offset + row_id * (int64_t)cols;
        int64_t aligned_offset = exact_offset & ~((int64_t)ALIGN_BYTES - 1LL);
        int64_t delta = exact_offset - aligned_offset;
        size_t read_len = (delta + cols <= (int64_t)ALIGN_BYTES) ? ALIGN_BYTES : (ALIGN_BYTES * 2U);

        ssize_t nread = pread(fd, buf, read_len, (off_t)aligned_offset);
        if (nread < (ssize_t)(delta + cols)) {
            __atomic_store_n(&err_flag, 1, __ATOMIC_RELAXED);
            memset(dst, 0, row_f32_bytes);
            continue;
        }

        const int8_t *raw_i8 = (const int8_t *)(buf + delta);
        uint16_t scale_u16 = scales_f16[row_id];
        dequant_row_avx2(raw_i8, scale_u16, dst, cols);

        /* Thread-safe cache insert */
        slot_lock(&cache_locks[slot]);
        memcpy(slot_ptr, dst, row_f32_bytes);
        cache_tags[slot] = expected_tag;
        slot_unlock(&cache_locks[slot]);
    }

    return err_flag ? -2 : 0;
}

void ngram_close(void *vctx) {
    NgramContext *ctx = (NgramContext *)vctx;
    if (!ctx) return;
    if (ctx->fd >= 0) close(ctx->fd);
    if (ctx->thread_bufs) {
        for (int t = 0; t < ctx->num_threads; ++t) {
            if (ctx->thread_bufs[t]) free(ctx->thread_bufs[t]);
        }
        free(ctx->thread_bufs);
    }
    if (ctx->cache_locks) free(ctx->cache_locks);
    if (ctx->cache_tags) free(ctx->cache_tags);
    if (ctx->cache_vals) free(ctx->cache_vals);
    free(ctx);
}
