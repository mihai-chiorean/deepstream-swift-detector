// sev_shm_writer.h
// Trigger-gated RAM ringbuf + per-trigger file writer (optional SHM ring).
//
// Architecture:
//
//   1. A plain-heap circular buffer stores the last `ringbuf_capacity` frames
//      of 1080p RGB data.  The writer always pushes incoming frames here.
//      No file I/O, no mmap — pure RAM.  At 75 frames × 5,961,600 B ≈ 447 MB.
//
//   2. On trigger, sev_shm_writer_start_capture():
//        a. Opens /dev/sev-shm/sev-frames-<uuid>.bin.
//        b. Writes the 36-byte file header (magic "WSHM", version 1, etc.)
//           with frame_count = 0 (filled at finalize).
//        c. Copies preroll frames where capture_ns_wall >= start_ns from the
//           ring to the file.
//        d. Sets a flag so subsequent push_frame calls also write sampled
//           frames to the file at ~5 fps (configurable via SHM_RING_SAMPLE_FPS).
//
//   3. On sev_shm_writer_finalize_capture():
//        a. Seeks back to byte 28 (frame_count field offset) and writes the
//           final count.
//        b. fsyncs and closes the file.
//        c. Returns the absolute file path (caller must free()).
//
// File format:
//
//   struct file_header {  // 36 bytes
//       char     magic[4];          // "WSHM"
//       uint16_t version;           // 1
//       uint16_t reserved;
//       uint8_t  trigger_uuid[16];  // big-endian UUID bytes
//       uint16_t width;             // 1920
//       uint16_t height;            // 1080
//       uint32_t format_fourcc;     // 'RGB ' = 0x20424752
//       uint32_t frame_count;       // 0 mid-stream; filled at finalize

//   };
//
//   struct frame_record {  // 16 + w*h*3 bytes
//       uint64_t capture_ns_wall;
//       uint32_t payload_bytes;     // always w*h*3 = 6,220,800 for 1080p
//       uint32_t flags;             // bit 0 = preroll; bit 1 = eof (unused here)
//       uint8_t  rgb_payload[w*h*3];
//   };
//
// Sampling rate during live capture:
//   After preroll flush, push_frame checks whether at least
//   (1_000_000_000 / sample_fps) ns have elapsed since the last written frame.
//   This gives ~5 fps at the default SHM_RING_SAMPLE_FPS=5.  The check uses
//   the frame's own capture_ns_wall timestamp rather than wall-clock time so
//   it is deterministic in unit tests.
//
// Threading contract:
//   push_frame / push_nv12_frame runs on the GStreamer streaming thread (one
//   per pipeline).  start_capture and finalize_capture are called from a Swift
//   actor task (TriggerEngine.fire()).  All three paths acquire the same
//   pthread_mutex on entry.  The mutex is uncontended at 25 fps → trivially fast.
//
//   Rationale for mutex vs. seqlock: the spec explicitly says "no seqlock
//   needed — per-trigger files have no concurrent access".  The mutex here
//   guards the capture-state fields (capture_fd, frame_count, etc.) against
//   the fire() task path.  A seqlock would be overkill.
//
// Error handling:
//   All file errors are logged to stderr (ASCII-only, < 120 chars, no heap).
//   start_capture returns -1 on failure; push_frame silently drops on error.
//   finalize_capture returns NULL on error; caller must check.
//
// Lifecycle:
//   sev_shm_writer_new() allocates and returns an opaque struct.
//   sev_shm_writer_destroy() frees all resources.  If a capture is in
//   progress, destroy() finalizes it first so the file is not left dangling.

#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Opaque context
// ---------------------------------------------------------------------------

typedef struct SEVShmWriter SEVShmWriter;

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Allocate a SEVShmWriter.
///
/// @param width             Frame width in pixels (typically 1920).
/// @param height            Frame height in pixels (typically 1080).
/// @param ringbuf_capacity  Number of frames to keep in the RAM ring.
///                          Recommended: 75 (= 3 s @ 25 fps).
/// @param output_dir        Directory for per-trigger output files (e.g.
///                          "/dev/sev-shm").  Must exist; not created.
/// @param sample_fps        Approximate write rate during live capture.
///                          Typically 5.  Must be >= 1.
/// @return Non-NULL on success; NULL on allocation failure.
SEVShmWriter* sev_shm_writer_new(
    uint32_t width,
    uint32_t height,
    uint32_t ringbuf_capacity,
    const char* output_dir,
    uint32_t sample_fps
);

/// Free all resources.  If a capture is in progress it is finalized first
/// (best-effort: any incomplete file is closed).
void sev_shm_writer_destroy(SEVShmWriter* w);

// ---------------------------------------------------------------------------
// Frame ingestion (streaming thread)
// ---------------------------------------------------------------------------

/// Push an RGB frame into the ring buffer and, if a capture is active, write
/// a sampled frame to the per-trigger file.
///
/// @param w               Writer instance.
/// @param rgb_data        Pointer to top-down RGB pixels (R,G,B interleaved,
///                        no row padding).  Must be width * height * 3 bytes.
/// @param rgb_len         Byte count of rgb_data.  Must equal w * h * 3.
/// @param capture_ns_wall Monotonic wall-clock timestamp in nanoseconds at
///                        the time the frame was captured.
///
/// Thread-safety: takes internal mutex.
void sev_shm_writer_push_frame(
    SEVShmWriter* w,
    const uint8_t* rgb_data,
    size_t rgb_len,
    uint64_t capture_ns_wall
);

/// Push an NV12 frame into the ring buffer, converting NV12→RGB inline.
///
/// NV12 (semi-planar 4:2:0 YUV) is the native output format of Tegra VIC.
/// This avoids a VIC RGB-conversion fallback that fails on L4T r36.5
/// (NvVicCompose Failed / RGB/BGR Format transformation is not supported by
/// VIC use GPU instead).  Conversion is done in software (BT.601 limited-range)
/// directly into the ring slot's RGB buffer — no extra heap allocation.
///
/// @param w               Writer instance.
/// @param y_plane         Pointer to the Y (luma) plane.
///                        Size: y_stride * height bytes (first y_stride*height
///                        bytes are valid; the plane may have padding).
/// @param uv_plane        Pointer to the interleaved UV (chroma) plane.
///                        Semi-planar: U at even byte offsets, V at odd.
///                        Size: uv_stride * (height/2) bytes.
/// @param y_stride        Bytes per row of the Y plane (>= width).
/// @param uv_stride       Bytes per row of the UV plane (>= width).
/// @param width           Frame width in pixels.  Must match writer config.
/// @param height          Frame height in pixels.  Must match writer config.
/// @param capture_ns_wall Wall-clock timestamp in nanoseconds (CLOCK_REALTIME).
///
/// Thread-safety: takes internal mutex.
void sev_shm_writer_push_nv12_frame(
    SEVShmWriter* w,
    const uint8_t* y_plane,
    const uint8_t* uv_plane,
    uint32_t y_stride,
    uint32_t uv_stride,
    uint32_t width,
    uint32_t height,
    uint64_t capture_ns_wall
);

// ---------------------------------------------------------------------------
// Trigger control (TriggerEngine actor task)
// ---------------------------------------------------------------------------

/// Begin a per-trigger capture session.
///
/// Opens output_dir/sev-frames-<trigger_uuid_str>.bin, writes the file
/// header, and copies preroll frames from the ring where
/// capture_ns_wall >= start_ns.  After this returns, subsequent push_frame
/// calls also write sampled frames to the file.
///
/// @param w                Writer instance.
/// @param trigger_uuid_str 36-character canonical UUID string
///                         (e.g. "550e8400-e29b-41d4-a716-446655440000").
/// @param start_ns         Only ring frames with capture_ns_wall >= start_ns
///                         are written as preroll.
/// @return 0 on success; negative on error (file open failure, etc.).
///
/// Thread-safety: takes internal mutex.
int sev_shm_writer_start_capture(
    SEVShmWriter* w,
    const char* trigger_uuid_str,
    uint64_t start_ns
);

/// Finalize the capture: seek back, write frame_count, fsync, close.
///
/// @param w  Writer instance (must have an active capture).
/// @return   Heap-allocated absolute file path on success; NULL on error.
///           Caller must free() the returned string.
///
/// Thread-safety: takes internal mutex.
char* sev_shm_writer_finalize_capture(SEVShmWriter* w);

#ifdef __cplusplus
}
#endif
