// sev_motion_diff.h
// Appsink callback installer for the motion-diff EWMA pipeline (Epic 2.2).
//
// Design choice — scalar args vs struct:
//   We use a pointer-to-const SEVMotionEvent across the C/Swift ABI.
//   Reason: passing structs by value via @_cdecl relies on the C calling
//   convention for the target ABI (aarch64 AAPCS64). While the struct fits
//   in registers, pointer-to-const is unambiguous, matches the nvds_shim
//   pattern (SEVDetection *out), and avoids any future padding surprises
//   when fields are added.
//
// Threading contract:
//   motion_new_sample runs on the GStreamer streaming thread.
//   The callback must return quickly (target: < 2 ms unmeasured; benchmark
//   required before tuning). userData is an opaque pointer managed by the
//   Swift caller (Unmanaged.passRetained lifecycle). The pipeline MUST be
//   transitioned to GST_STATE_NULL before the caller releases userData to
//   ensure the streaming thread has exited before the pointer is freed.

#pragma once

#include <gst/app/gstappsink.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// SEVMotionEvent — flat struct. Passed by const pointer across C/Swift ABI.
//
// Coordinates are in SOURCE-FRAME pixel space (1920×1080) — the C shim
// rescales from the 320×180 tap before calling the Swift entry point.
// Only the largest foreground blob per frame is reported.
// ---------------------------------------------------------------------------

typedef struct {
    double   t_sec;          // CLOCK_REALTIME seconds since the Unix epoch at
                             // buffer-map time. TriggerEngine correlates this
                             // against CLOCK_REALTIME detection stamps; the
                             // scene-luma path receives a separate
                             // CLOCK_MONOTONIC timestamp.
    float    bbox_x;         // blob bounding box, top-left x (source-frame px)
    float    bbox_y;         // blob bounding box, top-left y (source-frame px)
    float    bbox_w;         // blob bounding box width  (source-frame px)
    float    bbox_h;         // blob bounding box height (source-frame px)
    int32_t  area_px;        // blob area in source-frame pixels (post-rescale)
    uint8_t  peak_intensity; // max |curr - bg| within bbox, clamped to 255
    int32_t  fg_count;       // total foreground pixels in the 320×180 tap frame
    int32_t  total_pixels;   // always MOTION_W * MOTION_H = 57 600
} SEVMotionEvent;

// ---------------------------------------------------------------------------
// sev_motion_appsink_entry (Swift @_cdecl export)
//
// Declared here so the C shim can call it without including Swift headers.
// The Swift side defines this with @_cdecl("sev_motion_appsink_entry").
// Pointer-to-const avoids struct-by-value ABI ambiguity.
// ---------------------------------------------------------------------------

void sev_motion_appsink_entry(const SEVMotionEvent *event, void *userData);

// Per-frame liveness heartbeat for the motion branch. Unlike
// sev_motion_appsink_entry, this fires for every valid NV12 frame and does
// not depend on a blob passing MOTION_MIN_BLOB_AREA.
void sev_motion_frame_entry(void *userData);

// Periodic owned-luma handoff for SceneValidityChecker. The Swift callback
// MUST copy width*height bytes before returning; `luma` is valid only while
// the GStreamer buffer remains mapped in motion_new_sample.
void sev_scene_luma_entry(
    const uint8_t *luma,
    int32_t width,
    int32_t height,
    double t_sec,
    int32_t foreground_count,
    int32_t total_pixels,
    void *userData
);

// Independent 15-second image-observability sample from the same luma tap.
// Keeping a separate callback preserves SceneValidityChecker's five-minute
// authority cadence while avoiding another decoder, converter, or appsink.
void sev_image_quality_luma_entry(
    const uint8_t *luma,
    int32_t width,
    int32_t height,
    double t_sec,
    int32_t foreground_count,
    int32_t total_pixels,
    const uint8_t *foreground_mask,
    int32_t foreground_mask_count,
    void *userData
);

// Request one additional scene-luma sample on the next motion frame. This is
// safe to call from a Swift concurrency task while the GStreamer streaming
// thread is running. Requests coalesce; periodic sampling remains unchanged.
void sev_scene_luma_request_sample(void);

// ---------------------------------------------------------------------------
// sev_motion_diff_install_callback
//
// Install the new-sample callback on `appsink`.
//
//   appsink  — result of gst_bin_get_by_name(pipeline, "motion_sink").
//              Caller still owns the ref; this function does NOT unref it.
//   userData — Unmanaged.passRetained(MotionStream).toOpaque() from Swift.
//              The streaming thread uses takeUnretainedValue(); caller releases
//              the retained ref only after gst_element_set_state(NULL) returns
//              (which guarantees the streaming thread has exited).
//
// Must be called before gst_element_set_state(PLAYING).
// ---------------------------------------------------------------------------

void sev_motion_diff_install_callback(GstElement *appsink, void *userData);
