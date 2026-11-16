// sev_shm_writer.c
// Trigger-gated RAM ringbuf + per-trigger file writer (optional SHM ring).
//
// See sev_shm_writer.h for the full architecture and API contract.

#include "sev_shm_writer.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// "WSHM" little-endian as a uint32 for header validation convenience.
#define WSHM_MAGIC_U32  0x4D485357u   // 'W','S','H','M' in memory

// File format version.
#define WSHM_VERSION    1u

// RGB ' ' FourCC (spec: 'RGB ' = 0x52474220, i.e. big-endian 'R','G','B',' ').
#define WSHM_FOURCC_RGB 0x20424752u   // 0x52 0x47 0x42 0x20 in little-endian

// Frame flag bits.
#define FRAME_FLAG_PREROLL 0x01u
#define FRAME_FLAG_EOF     0x02u

// ---------------------------------------------------------------------------
// File header layout (36 bytes, packed)
// ---------------------------------------------------------------------------
//
// Offsets are hard-coded below so we can seek-and-write individual fields.
// Do NOT introduce padding — the spec requires exact layout.

#pragma pack(push, 1)
typedef struct {
    char     magic[4];          // offset  0: "WSHM"   (4 bytes)
    uint16_t version;           // offset  4: 1        (2 bytes)
    uint16_t reserved;          // offset  6: 0        (2 bytes)
    uint8_t  trigger_uuid[16]; // offset  8: UUID big-endian (16 bytes)
    uint16_t width;             // offset 24: 1920     (2 bytes)
    uint16_t height;            // offset 26: 1080     (2 bytes)
    uint32_t format_fourcc;    // offset 28: 'RGB '   (4 bytes)
    uint32_t frame_count;      // offset 32: filled at finalize (4 bytes)
    uint32_t reserved2;        // offset 36: 0        (4 bytes)
    // Total: 4+2+2+16+2+2+4+4+4 = 40 bytes. Matches the reader
    // (scripts/vlm_lib.py:WSHM_HEADER_FMT = "<4sHH16sHHIII").
} SEVShmFileHeader;
#pragma pack(pop)

// Compile-time layout check (C11 _Static_assert).
// The spec says 40 bytes total (corrected 2026-04-30 — the original spec
// comment said 36 but the field list summed to 40; reader at commit 45c0749
// uses 40 per the field list, spec at commit 0b5a755 confirms 40).
_Static_assert(sizeof(SEVShmFileHeader) == 40, "file header must be 40 bytes");

// Byte offset of frame_count in the header (for seek-back finalize).
#define FRAME_COUNT_OFFSET  32u

// ---------------------------------------------------------------------------
// Frame record header layout (16 bytes, packed)
// ---------------------------------------------------------------------------

#pragma pack(push, 1)
typedef struct {
    uint64_t capture_ns_wall;  // 8 bytes
    uint32_t payload_bytes;    // 4 bytes
    uint32_t flags;            // 4 bytes
} SEVShmFrameRecordHeader;   // 16 bytes total
#pragma pack(pop)

_Static_assert(sizeof(SEVShmFrameRecordHeader) == 16, "frame record header must be 16 bytes");

// ---------------------------------------------------------------------------
// Ring buffer slot
// ---------------------------------------------------------------------------

typedef struct {
    uint8_t  *rgb;              // heap-allocated; size = width * height * 3
    uint64_t  capture_ns_wall;
    int       valid;            // 1 if this slot contains a live frame
} RingSlot;

// ---------------------------------------------------------------------------
// SEVShmWriter (opaque to callers)
// ---------------------------------------------------------------------------

struct SEVShmWriter {
    // Immutable config (set at _new, never changed after).
    uint32_t  width;
    uint32_t  height;
    uint32_t  frame_bytes;         // width * height * 3
    uint32_t  ringbuf_capacity;
    uint32_t  sample_fps;
    uint64_t  sample_interval_ns;  // 1_000_000_000 / sample_fps
    char      output_dir[256];

    // Ring buffer state (protected by mutex).
    RingSlot *slots;               // [ringbuf_capacity]
    uint32_t  head;                // next slot to write (overwriting oldest)

    // Capture state (protected by mutex).
    int       capture_fd;          // -1 = no capture active
    char      capture_path[512];   // path of the currently-open file
    uint32_t  capture_frame_count; // frames written to current file
    uint64_t  capture_last_ns;     // timestamp of last frame written to file

    pthread_mutex_t mutex;
};

// ---------------------------------------------------------------------------
// Internal helpers (called with mutex held)
// ---------------------------------------------------------------------------

static int write_frame_to_fd(
    SEVShmWriter *w,
    int fd,
    const uint8_t *rgb,
    uint64_t capture_ns_wall,
    uint32_t flags
) {
    SEVShmFrameRecordHeader hdr;
    hdr.capture_ns_wall = capture_ns_wall;
    hdr.payload_bytes   = w->frame_bytes;
    hdr.flags           = flags;

    // Write frame header.
    ssize_t n = write(fd, &hdr, sizeof(hdr));
    if (n != (ssize_t)sizeof(hdr)) {
        fprintf(stderr, "[shm-writer] write frame header failed: %s\n", strerror(errno));
        return -1;
    }

    // Write RGB payload.
    size_t remaining = w->frame_bytes;
    const uint8_t *ptr = rgb;
    while (remaining > 0) {
        n = write(fd, ptr, remaining);
        if (n <= 0) {
            fprintf(stderr, "[shm-writer] write frame payload failed: %s\n", strerror(errno));
            return -1;
        }
        ptr += n;
        remaining -= (size_t)n;
    }

    return 0;
}

// Parse a canonical UUID string ("xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx", 36 chars)
// into 16 big-endian bytes.  Returns 0 on success, -1 on malformed input.
static int parse_uuid_bytes(const char *uuid_str, uint8_t out[16]) {
    if (!uuid_str) return -1;

    uint8_t bytes[16];
    int b = 0;
    int i = 0;

    while (b < 16 && uuid_str[i] != '\0') {
        if (uuid_str[i] == '-') { i++; continue; }

        char hi = uuid_str[i];
        char lo = uuid_str[i + 1];
        if (lo == '\0') return -1;

        // Hex digit to nibble.
        #define HEX(c) ((c) >= '0' && (c) <= '9' ? (c) - '0' : \
                         (c) >= 'a' && (c) <= 'f' ? (c) - 'a' + 10 : \
                         (c) >= 'A' && (c) <= 'F' ? (c) - 'A' + 10 : -1)

        int hi_n = HEX(hi);
        int lo_n = HEX(lo);
        #undef HEX

        if (hi_n < 0 || lo_n < 0) return -1;
        bytes[b++] = (uint8_t)((hi_n << 4) | lo_n);
        i += 2;
    }

    if (b != 16) return -1;
    memcpy(out, bytes, 16);
    return 0;
}

// ---------------------------------------------------------------------------
// NV12 → RGB conversion (BT.601 limited-range, plain C)
//
// NV12 is semi-planar 4:2:0 YUV:
//   Y plane:  y_stride * height bytes (one byte per pixel)
//   UV plane: uv_stride * (height/2) bytes (interleaved U,V, one pair per
//              2×2 pixel block)
//
// BT.601 limited-range formula (integer arithmetic, >>8 == /256 via rounding):
//   Y' = (Y - 16) * 298
//   R  = clamp((Y' + 409*(V-128) + 128) >> 8, 0, 255)
//   G  = clamp((Y' - 100*(U-128) - 208*(V-128) + 128) >> 8, 0, 255)
//   B  = clamp((Y' + 516*(U-128) + 128) >> 8, 0, 255)
//
// Output: top-down RGB, no row padding, width*height*3 bytes.
//
// Performance: ~10 cycles/pixel on Cortex-A78.  At 1080p25 with 5 fps
// trigger sampling that is ~60 frames/trigger × 10 ms/frame = ~600 ms of
// CPU spread over the trigger window.  Acceptable for v1.
// Future: NEON SIMD can bring this to ~2 cycles/pixel (5× speedup).
//
// Called with mutex held (same as push_frame internal body).
// ---------------------------------------------------------------------------

static inline uint8_t clamp_u8(int v) {
    if (v < 0)   return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static void nv12_to_rgb(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    uint32_t y_stride,
    uint32_t uv_stride,
    uint32_t width,
    uint32_t height,
    uint8_t  *out_rgb        // width * height * 3 bytes, no row padding
) {
    for (uint32_t row = 0; row < height; row++) {
        for (uint32_t col = 0; col < width; col++) {
            uint32_t y_idx  = row * y_stride + col;
            // UV: one pair per 2×2 block; U at even offset, V at odd offset.
            uint32_t uv_idx = (row / 2) * uv_stride + (col / 2) * 2;

            int Y = (int)y_plane[y_idx];
            int U = (int)uv_plane[uv_idx];
            int V = (int)uv_plane[uv_idx + 1];

            int Yp = (Y - 16) * 298;
            int R  = (Yp + 409 * (V - 128) + 128) >> 8;
            int G  = (Yp - 100 * (U - 128) - 208 * (V - 128) + 128) >> 8;
            int B  = (Yp + 516 * (U - 128) + 128) >> 8;

            uint32_t rgb_idx = (row * width + col) * 3;
            out_rgb[rgb_idx + 0] = clamp_u8(R);
            out_rgb[rgb_idx + 1] = clamp_u8(G);
            out_rgb[rgb_idx + 2] = clamp_u8(B);
        }
    }
}

// ---------------------------------------------------------------------------
// sev_shm_writer_new
// ---------------------------------------------------------------------------

SEVShmWriter* sev_shm_writer_new(
    uint32_t width,
    uint32_t height,
    uint32_t ringbuf_capacity,
    const char* output_dir,
    uint32_t sample_fps
) {
    if (!output_dir || ringbuf_capacity == 0 || sample_fps == 0) {
        fprintf(stderr, "[shm-writer] new: invalid args\n");
        return NULL;
    }

    SEVShmWriter *w = (SEVShmWriter *)calloc(1, sizeof(*w));
    if (!w) return NULL;

    w->width            = width;
    w->height           = height;
    w->frame_bytes      = width * height * 3;
    w->ringbuf_capacity = ringbuf_capacity;
    w->sample_fps       = sample_fps;
    w->sample_interval_ns = (uint64_t)(1000000000ULL / (uint64_t)sample_fps);
    w->capture_fd       = -1;

    // Copy output_dir safely (leave space for null terminator).
    strncpy(w->output_dir, output_dir, sizeof(w->output_dir) - 1);
    w->output_dir[sizeof(w->output_dir) - 1] = '\0';

    // Allocate ring slot array.
    w->slots = (RingSlot *)calloc(ringbuf_capacity, sizeof(RingSlot));
    if (!w->slots) {
        free(w);
        return NULL;
    }

    // Allocate per-slot RGB buffers.
    for (uint32_t i = 0; i < ringbuf_capacity; i++) {
        w->slots[i].rgb = (uint8_t *)malloc(w->frame_bytes);
        if (!w->slots[i].rgb) {
            // Cleanup already-allocated slots.
            for (uint32_t j = 0; j < i; j++) {
                free(w->slots[j].rgb);
            }
            free(w->slots);
            free(w);
            return NULL;
        }
        w->slots[i].valid = 0;
    }

    pthread_mutex_init(&w->mutex, NULL);

    return w;
}

// ---------------------------------------------------------------------------
// sev_shm_writer_destroy
// ---------------------------------------------------------------------------

void sev_shm_writer_destroy(SEVShmWriter* w) {
    if (!w) return;

    pthread_mutex_lock(&w->mutex);

    // If a capture is in progress, close the file (best-effort, no finalize).
    if (w->capture_fd >= 0) {
        close(w->capture_fd);
        w->capture_fd = -1;
        fprintf(stderr, "[shm-writer] destroy: closed incomplete capture %s\n",
                w->capture_path);
    }

    pthread_mutex_unlock(&w->mutex);

    // Free ring buffer memory.
    for (uint32_t i = 0; i < w->ringbuf_capacity; i++) {
        free(w->slots[i].rgb);
    }
    free(w->slots);

    pthread_mutex_destroy(&w->mutex);
    free(w);
}

// ---------------------------------------------------------------------------
// sev_shm_writer_push_frame
// ---------------------------------------------------------------------------

void sev_shm_writer_push_frame(
    SEVShmWriter* w,
    const uint8_t* rgb_data,
    size_t rgb_len,
    uint64_t capture_ns_wall
) {
    if (!w || !rgb_data) return;
    if (rgb_len < w->frame_bytes) {
        fprintf(stderr, "[shm-writer] push_frame: short buffer %zu < %u\n",
                rgb_len, w->frame_bytes);
        return;
    }

    pthread_mutex_lock(&w->mutex);

    // --- Ring buffer write: always ---
    uint32_t slot = w->head % w->ringbuf_capacity;
    memcpy(w->slots[slot].rgb, rgb_data, w->frame_bytes);
    w->slots[slot].capture_ns_wall = capture_ns_wall;
    w->slots[slot].valid = 1;
    w->head++;  // wraps at UINT32_MAX safely (just loses one oldest frame)

    // --- Live capture write: only when a capture is active ---
    if (w->capture_fd >= 0) {
        // Enforce ~sample_fps rate using the frame's own timestamp.
        int should_write = 0;
        if (w->capture_last_ns == 0) {
            // First live frame after preroll flush — always write.
            should_write = 1;
        } else {
            uint64_t elapsed = (capture_ns_wall > w->capture_last_ns)
                               ? capture_ns_wall - w->capture_last_ns
                               : 0;
            should_write = (elapsed >= w->sample_interval_ns) ? 1 : 0;
        }

        if (should_write) {
            if (write_frame_to_fd(w, w->capture_fd, rgb_data,
                                  capture_ns_wall, 0 /* not preroll */) == 0) {
                w->capture_frame_count++;
                w->capture_last_ns = capture_ns_wall;
            }
            // On write error: silently drop this frame; next push retries.
        }
    }

    pthread_mutex_unlock(&w->mutex);
}

// ---------------------------------------------------------------------------
// sev_shm_writer_push_nv12_frame
// ---------------------------------------------------------------------------
//
// Converts NV12 → RGB inline into the ring slot's pre-allocated RGB buffer,
// then follows the same ring+capture-write path as push_frame.
// No extra heap allocation: the slot's rgb[] buffer serves as the conversion
// destination, which is the same buffer that push_frame would memcpy into.
//
// The conversion is done with mutex held so that a concurrent start_capture
// sees a fully-converted (not partially-written) frame in the slot.  At 25 fps
// on Cortex-A78 the conversion takes ~10 ms, which is within the 40 ms frame
// budget.

void sev_shm_writer_push_nv12_frame(
    SEVShmWriter* w,
    const uint8_t* y_plane,
    const uint8_t* uv_plane,
    uint32_t y_stride,
    uint32_t uv_stride,
    uint32_t width,
    uint32_t height,
    uint64_t capture_ns_wall
) {
    if (!w || !y_plane || !uv_plane) return;
    if (width != w->width || height != w->height) {
        fprintf(stderr,
                "[shm-writer] push_nv12_frame: size mismatch %ux%u vs %ux%u\n",
                width, height, w->width, w->height);
        return;
    }

    pthread_mutex_lock(&w->mutex);

    // Convert directly into the ring slot's RGB buffer (no extra malloc).
    uint32_t slot = w->head % w->ringbuf_capacity;
    nv12_to_rgb(y_plane, uv_plane, y_stride, uv_stride,
                width, height, w->slots[slot].rgb);
    w->slots[slot].capture_ns_wall = capture_ns_wall;
    w->slots[slot].valid = 1;
    w->head++;

    // --- Live capture write: same logic as push_frame ---
    if (w->capture_fd >= 0) {
        int should_write = 0;
        if (w->capture_last_ns == 0) {
            should_write = 1;
        } else {
            uint64_t elapsed = (capture_ns_wall > w->capture_last_ns)
                               ? capture_ns_wall - w->capture_last_ns
                               : 0;
            should_write = (elapsed >= w->sample_interval_ns) ? 1 : 0;
        }

        if (should_write) {
            if (write_frame_to_fd(w, w->capture_fd, w->slots[slot].rgb,
                                  capture_ns_wall, 0 /* not preroll */) == 0) {
                w->capture_frame_count++;
                w->capture_last_ns = capture_ns_wall;
            }
        }
    }

    pthread_mutex_unlock(&w->mutex);
}

// ---------------------------------------------------------------------------
// sev_shm_writer_start_capture
// ---------------------------------------------------------------------------

int sev_shm_writer_start_capture(
    SEVShmWriter* w,
    const char* trigger_uuid_str,
    uint64_t start_ns
) {
    if (!w || !trigger_uuid_str) return -1;

    pthread_mutex_lock(&w->mutex);

    if (w->capture_fd >= 0) {
        // Another capture is already active.  Log and refuse.
        fprintf(stderr,
                "[shm-writer] start_capture: capture already active for %s\n",
                w->capture_path);
        pthread_mutex_unlock(&w->mutex);
        return -1;
    }

    // Build output path: output_dir/sev-frames-<uuid>.bin
    char path[512];
    int n = snprintf(path, sizeof(path), "%s/sev-frames-%s.bin",
                     w->output_dir, trigger_uuid_str);
    if (n < 0 || n >= (int)sizeof(path)) {
        fprintf(stderr, "[shm-writer] start_capture: path truncated\n");
        pthread_mutex_unlock(&w->mutex);
        return -1;
    }

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[shm-writer] start_capture: open %s failed: %s\n",
                path, strerror(errno));
        pthread_mutex_unlock(&w->mutex);
        return -1;
    }

    // Parse UUID bytes for the header.
    uint8_t uuid_bytes[16];
    if (parse_uuid_bytes(trigger_uuid_str, uuid_bytes) != 0) {
        fprintf(stderr, "[shm-writer] start_capture: bad UUID string\n");
        close(fd);
        pthread_mutex_unlock(&w->mutex);
        return -1;
    }

    // Write file header (frame_count = 0, filled at finalize).
    SEVShmFileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "WSHM", 4);
    hdr.version       = WSHM_VERSION;
    hdr.reserved      = 0;
    memcpy(hdr.trigger_uuid, uuid_bytes, 16);
    hdr.width         = (uint16_t)w->width;
    hdr.height        = (uint16_t)w->height;
    hdr.format_fourcc = WSHM_FOURCC_RGB;
    hdr.frame_count   = 0;


    ssize_t written = write(fd, &hdr, sizeof(hdr));
    if (written != (ssize_t)sizeof(hdr)) {
        fprintf(stderr, "[shm-writer] start_capture: header write failed: %s\n",
                strerror(errno));
        close(fd);
        pthread_mutex_unlock(&w->mutex);
        return -1;
    }

    // Flush preroll frames from the ring: all valid slots with
    // capture_ns_wall >= start_ns, sorted by timestamp ascending.
    //
    // Sort algorithm: selection sort over ringbuf_capacity slots.
    // At 75 slots this is 75*75/2 = 2812 comparisons — trivial.
    // A heap-sort would be O(n log n) but not worth the code complexity
    // for a 75-element array run once per trigger.

    // Collect valid preroll slot indices.
    uint32_t preroll_indices[256];  // max capacity sanity cap
    uint32_t preroll_count = 0;
    uint32_t cap = w->ringbuf_capacity;
    if (cap > 256) cap = 256;

    for (uint32_t i = 0; i < cap; i++) {
        if (w->slots[i].valid &&
            w->slots[i].capture_ns_wall >= start_ns) {
            preroll_indices[preroll_count++] = i;
        }
    }

    // Sort by capture_ns_wall ascending (selection sort, trivial for ≤ 75 items).
    for (uint32_t i = 0; i < preroll_count; i++) {
        uint32_t min_j = i;
        for (uint32_t j = i + 1; j < preroll_count; j++) {
            if (w->slots[preroll_indices[j]].capture_ns_wall <
                w->slots[preroll_indices[min_j]].capture_ns_wall) {
                min_j = j;
            }
        }
        if (min_j != i) {
            uint32_t tmp = preroll_indices[i];
            preroll_indices[i] = preroll_indices[min_j];
            preroll_indices[min_j] = tmp;
        }
    }

    // Write sorted preroll frames.
    uint32_t frames_written = 0;
    for (uint32_t i = 0; i < preroll_count; i++) {
        uint32_t si = preroll_indices[i];
        if (write_frame_to_fd(w, fd, w->slots[si].rgb,
                              w->slots[si].capture_ns_wall,
                              FRAME_FLAG_PREROLL) == 0) {
            frames_written++;
        }
        // On error: skip this preroll frame, continue with the rest.
    }

    // Commit capture state.
    w->capture_fd          = fd;
    strncpy(w->capture_path, path, sizeof(w->capture_path) - 1);
    w->capture_path[sizeof(w->capture_path) - 1] = '\0';
    w->capture_frame_count = frames_written;
    w->capture_last_ns     = 0;  // reset so next push_frame writes immediately

    pthread_mutex_unlock(&w->mutex);

    fprintf(stderr, "[shm-writer] start_capture: %s preroll=%u start_ns=%llu\n",
            path, frames_written, (unsigned long long)start_ns);

    return 0;
}

// ---------------------------------------------------------------------------
// sev_shm_writer_finalize_capture
// ---------------------------------------------------------------------------

char* sev_shm_writer_finalize_capture(SEVShmWriter* w) {
    if (!w) return NULL;

    pthread_mutex_lock(&w->mutex);

    if (w->capture_fd < 0) {
        fprintf(stderr, "[shm-writer] finalize_capture: no active capture\n");
        pthread_mutex_unlock(&w->mutex);
        return NULL;
    }

    int fd                    = w->capture_fd;
    uint32_t frame_count      = w->capture_frame_count;
    char *path_copy           = strdup(w->capture_path);

    // Clear capture state BEFORE file ops so push_frame stops writing.
    w->capture_fd          = -1;
    w->capture_frame_count = 0;
    w->capture_last_ns     = 0;
    w->capture_path[0]     = '\0';

    pthread_mutex_unlock(&w->mutex);

    if (!path_copy) {
        close(fd);
        fprintf(stderr, "[shm-writer] finalize_capture: strdup failed\n");
        return NULL;
    }

    // Seek to frame_count field (offset 32 in the 36-byte header) and write.
    if (lseek(fd, (off_t)FRAME_COUNT_OFFSET, SEEK_SET) < 0) {
        fprintf(stderr, "[shm-writer] finalize_capture: lseek failed: %s\n",
                strerror(errno));
        close(fd);
        free(path_copy);
        return NULL;
    }

    ssize_t n = write(fd, &frame_count, sizeof(frame_count));
    if (n != (ssize_t)sizeof(frame_count)) {
        fprintf(stderr, "[shm-writer] finalize_capture: frame_count write failed: %s\n",
                strerror(errno));
        close(fd);
        free(path_copy);
        return NULL;
    }

    // fsync so the verifier sees a complete file on inotify IN_CLOSE_WRITE.
    if (fsync(fd) != 0) {
        fprintf(stderr, "[shm-writer] finalize_capture: fsync failed: %s\n",
                strerror(errno));
        // Non-fatal: close anyway.
    }

    close(fd);

    fprintf(stderr,
            "[shm-writer] finalize_capture: %s frames=%u\n",
            path_copy, frame_count);

    return path_copy;  // caller must free()
}
