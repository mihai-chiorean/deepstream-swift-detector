// sev_shm_writer.h
// Trigger-gated RAM ring buffer plus per-trigger file writer.
//
// Every frame is copied into a heap ring of `ringbuf_capacity` RGB frames.
// sev_shm_writer_start_capture() opens /dev/sev-shm/sev-frames-<uuid>.bin,
// writes the header with frame_count = 0, copies ring frames with
// capture_ns_wall >= start_ns as preroll, and then writes live frames sampled
// at about sample_fps (measured on frame timestamps, not the clock).
// sev_shm_writer_finalize_capture() writes frame_count at offset 32, fsyncs,
// closes, and returns the malloc'd path.
//
// File format (packed, little-endian):
//
//   struct file_header {            // 40 bytes
//       char     magic[4];          // "WSHM"
//       uint16_t version;           // 1
//       uint16_t reserved;
//       uint8_t  trigger_uuid[16];  // big-endian UUID bytes
//       uint16_t width;
//       uint16_t height;
//       uint32_t format_fourcc;     // 'RGB ' = 0x20424752
//       uint32_t frame_count;       // written at finalize
//       uint32_t reserved2;
//   };
//
//   struct frame_record {           // 16 + w*h*3 bytes
//       uint64_t capture_ns_wall;
//       uint32_t payload_bytes;     // w*h*3
//       uint32_t flags;             // bit 0 = preroll, bit 1 = eof
//       uint8_t  rgb_payload[w*h*3];
//   };
//
// Threading: push_frame / push_nv12_frame run on the GStreamer streaming
// thread; start_capture and finalize_capture run from a Swift task. All take
// one pthread mutex.
//
// Errors go to stderr. start_capture returns -1, finalize_capture returns NULL,
// push_frame drops the frame. destroy() closes an in-progress capture without
// finalizing it, leaving frame_count = 0.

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
