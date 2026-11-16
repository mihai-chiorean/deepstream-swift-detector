// nvds_shim.h
// C shim for DeepStream NvDsBatchMeta pad-probe extraction.
//
// Exposes flat structs and two functions so Swift never touches GList,
// NvDsBatchMeta, NvDsFrameMeta, or NvDsObjectMeta directly.
//
// DeepStream headers (nvdsmeta.h, gstnvdsmeta.h) come from the
// DeepStream install ($DS_ROOT/sources/includes), passed with -Xcc -I at
// build time (see Dockerfile.jp721).

#pragma once

#include <gst/gst.h>
#include <nvdsmeta.h>
#include <gstnvdsmeta.h>
#include <stddef.h>
#include <stdint.h>
#include "rtp_identity_probe.h"
#include "tracker_shadow_walker.h"

// ---------------------------------------------------------------------------
// SEVDetection — flat struct that crosses the Swift/C boundary.
//
// Coordinates are in source-frame pixel space as reported by nvtracker.
// trackerId is UINT64_MAX when the object has not yet been assigned a
// tracker ID (can happen on the first frame a new object appears before
// nvtracker confirms it). NvDCF/NvSORT assign real IDs starting at 0, so 0
// is a valid ID and must NOT be treated as "untracked".
//
// Tracker-evidence object fields: nvtracker keeps the raw
// detector and tracker bboxes separately from rect_params, which carries the
// clipped display/legacy box. An all-zero detector bbox means there was no
// detector association this frame; it does not classify tracker state as
// ACTIVE or INACTIVE. detectedThisFrame flattens only that association bit.
// tracker_confidence is NvDCF's own state-estimation confidence — a different
// signal from detector confidence.
// ---------------------------------------------------------------------------

typedef struct {
    int      classId;
    float    confidence;
    float    left;        // source-frame pixel space (top-left origin)
    float    top;
    float    width;
    float    height;
    uint64_t trackerId;   // UINT64_MAX if not yet tracker-confirmed; IDs start at 0
    int      frameNum;
    float    trackerConfidence;  // NvDsObjectMeta.tracker_confidence (NvDCF state estimation)
    int      detectedThisFrame;  // 1 = detector bbox present this frame
    float    detLeft;     // raw detector bbox (detector_bbox_info.org_bbox_coords);
    float    detTop;      //   all-zero when detectedThisFrame == 0 — rect_params above
    float    detWidth;    //   then carries the tracker's predicted box instead
    float    detHeight;
    float    trackLeft;   // raw tracker bbox (tracker_bbox_info.org_bbox_coords)
    float    trackTop;
    float    trackWidth;
    float    trackHeight;
} SEVDetection;

// The Swift/C boundary is positional. Keep layout failures at compile time.
_Static_assert(sizeof(SEVDetection) == 80, "SEVDetection ABI drift");
_Static_assert(offsetof(SEVDetection, trackerId) == 24, "SEVDetection trackerId offset drift");
_Static_assert(offsetof(SEVDetection, detLeft) == 44, "SEVDetection detector bbox offset drift");
_Static_assert(offsetof(SEVDetection, trackLeft) == 60, "SEVDetection tracker bbox offset drift");

// ---------------------------------------------------------------------------
// SEVFrameTiming — per-frame component latency extracted from DeepStream's
// NVDS_LATENCY_MEASUREMENT_META user metas on the batch.
//
// Requires NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1 in the environment.
// Fields are 0.0 when the corresponding component did not emit a meta for
// this frame (e.g., NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT not set, or
// the component was skipped).
//
// Bucket mapping:
//   decode_ms      — nvv4l2decoder: decoder input → decoder output.
//                    Attached by nvstreammux when it reads the decoder's
//                    GstReferenceTimestampMeta.
//   streammux_ms   — nvstreammux only: mux enter → mux exit (buffer batching,
//                    waiting for batch to fill, pad synchronisation).
//   inference_ms   — nvinfer only: nvinfer enter → nvinfer exit (letterbox
//                    resize + YOLO26n forward pass + custom bbox-parser).
//   preprocess_ms  — nvstreammux + nvinfer sum (= streammux_ms + inference_ms).
//                    Kept for backwards compatibility; monitor.html reads this
//                    field for "Inference latency" until the new names are live.
//   postprocess_ms — nvtracker: tracker enter → tracker exit.
//                    The custom bbox parser .so runs inside nvinfer's
//                    postprocess step, but DS does not break that out as a
//                    separate component meta. nvtracker is the closest
//                    downstream component and captures the final association
//                    + track-management cost.
//   ptsNs          — GStreamer buffer PTS (presentation timestamp) in
//                    nanoseconds, as reported by GST_BUFFER_PTS(buf).
//                    GST_CLOCK_TIME_NONE (all bits set) means no PTS —
//                    reported as -1 so Swift can check ptsNs < 0.
//                    Retained as a legacy diagnostic only; it is not an
//                    authoritative source-video identity.
//   frameNum       — NvDsFrameMeta.frame_num of the (single-source) batch;
//                    -1 when no frame meta is attached. Carried at frame
//                    level so zero-detection frames still report a real
//                    frame number — the notifier uses gaps in this sequence
//                    to detect dropped frames.
//   bInferDone     — NvDsFrameMeta.bInferDone: 1 when nvinfer ran inference
//                    on this frame, 0 when it skipped (frame skipping via
//                    interval > 0). Constant 1 today at interval=0
//                    (nvinfer_config.txt); exported anyway as an
//                    evidence-quality guard. -1 when no
//                    frame meta is attached — evidence unavailable.
// ---------------------------------------------------------------------------

typedef struct {
    double  decode_ms;       // nvv4l2decoder latency (ms); 0 if unavailable
    double  streammux_ms;    // nvstreammux latency (ms); 0 if unavailable
    double  inference_ms;    // nvinfer latency (ms); 0 if unavailable
    double  preprocess_ms;   // nvstreammux + nvinfer sum (ms); kept for compat
    double  postprocess_ms;  // nvtracker latency (ms); 0 if unavailable
    int64_t ptsNs;           // buffer PTS in ns; -1 if GST_CLOCK_TIME_NONE
    int64_t frameNum;        // NvDsFrameMeta.frame_num; -1 if unavailable
    int32_t bInferDone;      // NvDsFrameMeta.bInferDone (0/1); -1 if unavailable
    // Raw RTP header data and the same-cycle relay epoch, atomically captured
    // before nvstreammux and carried through NvDsFrameMeta user metadata.
    SEVRawRTPFrameIdentity rawRTPIdentity;
} SEVFrameTiming;

_Static_assert(sizeof(SEVFrameTiming) == 136, "SEVFrameTiming ABI drift");
_Static_assert(offsetof(SEVFrameTiming, bInferDone) == 56, "SEVFrameTiming bInferDone offset drift");
_Static_assert(offsetof(SEVFrameTiming, rawRTPIdentity) == 60, "SEVFrameTiming raw RTP offset drift");

// ---------------------------------------------------------------------------
// sev_nvds_flatten
//
// Walk NvDsBatchMeta from a GstBuffer produced by the nvtracker src pad.
// Fill `out[0..count-1]` with one entry per object meta. Returns the number
// of detections written. Never calls gst_buffer_map. Thread-safe (reads only
// immutable GstMeta attached to the buffer).
//
// Typical max: 300 for YOLO26n (matches `max-objects` in nvinfer_config.txt).
// A stack buffer of 300 * sizeof(SEVDetection) = 300 × 80 B ≈ 24 KB is
// sufficient.
// ---------------------------------------------------------------------------

int sev_nvds_flatten(GstBuffer *buf, SEVDetection *out, int maxOut);

// ---------------------------------------------------------------------------
// sev_extract_frame_timing
//
// Walk the batch-level user meta list of the NvDsBatchMeta attached to `buf`
// and accumulate per-component latencies into `timing`. Requires the env var
// NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1; returns with all fields 0.0
// if the metas are absent (env not set or DS version does not support it).
//
// Also extracts GST_BUFFER_PTS(buf) and stores it as ptsNs. Returns -1 if
// the buffer has no PTS (GST_CLOCK_TIME_NONE).
//
// The function never calls gst_buffer_map and is safe to call from the
// GStreamer streaming thread alongside sev_nvds_flatten.
// ---------------------------------------------------------------------------

SEVFrameTiming sev_extract_frame_timing(
    GstBuffer *buf, int rawRTPCorrelationObserve);

// Locate exactly one DS7.1 NVDS_TRACKER_SHADOW_LIST_META block and flatten
// it for the single frame/source carried by this detector's batch. Missing
// metadata is distinct from malformed data and capacity truncation.
SEVShadowMetaResult sev_nvds_flatten_shadow(
    GstBuffer *buf, SEVShadowTrack *out, int32_t maxOut);

// ---------------------------------------------------------------------------
// SEVDetectionCallback
//
// Called from the GStreamer streaming thread — must NOT block and must NOT
// touch Swift actor state directly. Copy the detections into a Swift-owned
// value type before bouncing via Task.detached or continuation.yield.
//
// timing carries per-component latency data. All fields may be 0 if
// NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT is not set. timing.ptsNs is
// -1 if the buffer carried no PTS.
// ---------------------------------------------------------------------------

typedef void (*SEVDetectionCallback)(int count,
                                       const SEVDetection *dets,
                                       SEVShadowMetaResult shadowMeta,
                                       const SEVShadowTrack *shadowTracks,
                                       uint64_t frameLatencyNs,
                                       SEVFrameTiming timing,
                                       void *userData);

// ---------------------------------------------------------------------------
// sev_install_detection_probe
//
// Install a GST_PAD_PROBE_TYPE_BUFFER probe on `padName` of `element`.
// The probe calls `cb(count, dets, frameLatencyNs, timing, userData)` for
// every buffer that carries NvDsBatchMeta. Returns the probe ID (pass to
// gst_pad_remove_probe to uninstall). Returns 0 on failure (pad not found).
// ---------------------------------------------------------------------------

gulong sev_install_detection_probe(GstElement *element,
                                     const char *padName,
                                     int trackerEvidenceObserve,
                                     int rawRTPCorrelationObserve,
                                     SEVDetectionCallback cb,
                                     void *userData);
