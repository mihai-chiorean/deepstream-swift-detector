// tracker_shadow_walker.h
//
// Bounded, allocation-free flattening for DeepStream 7.1's
// NvDsTargetMiscDataBatch shadow-list metadata. This file deliberately has no
// GStreamer dependency so the pointer/count/frame/source contract can be
// exercised by a small host C fixture against the exact SDK header.

#pragma once

#include <nvds_tracker_meta.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    SEV_SHADOW_META_AVAILABLE = 0,
    SEV_SHADOW_META_MISSING = 1,
    SEV_SHADOW_META_MALFORMED = 2,
    SEV_SHADOW_META_TRUNCATED = 3,
} SEVShadowMetaStatus;

typedef struct {
    uint64_t trackerId;
    int32_t classId;
    int32_t trackerState;       // raw DeepStream 7.1 TRACKER_STATE value
    uint32_t frameNum;
    uint32_t sourceId;
    uint32_t totalAgeFrames;    // NvDsTargetMiscDataFrame.age; total track age
    float trackerConfidence;
    float left;
    float top;
    float width;
    float height;
    float borderVisibility;
    int32_t hasBorderVisibility;
} SEVShadowTrack;

typedef struct {
    int32_t status;             // SEVShadowMetaStatus
    int32_t count;              // zero unless status == AVAILABLE
} SEVShadowMetaResult;

_Static_assert(sizeof(SEVShadowTrack) == 56, "SEVShadowTrack ABI drift");
_Static_assert(offsetof(SEVShadowTrack, trackerState) == 12,
               "SEVShadowTrack trackerState offset drift");
_Static_assert(offsetof(SEVShadowTrack, left) == 32,
               "SEVShadowTrack bbox offset drift");
_Static_assert(offsetof(SEVShadowTrack, hasBorderVisibility) == 52,
               "SEVShadowTrack visibility offset drift");
_Static_assert(sizeof(SEVShadowMetaResult) == 8,
               "SEVShadowMetaResult ABI drift");

// Validate and flatten one single-source shadow-list batch. Any invalid
// pointer/count/frame/source/state/bbox makes the complete result MALFORMED;
// capacity exhaustion makes it TRUNCATED. Neither status exposes partial
// entries. An available batch with no shadow objects returns AVAILABLE/0.
SEVShadowMetaResult sev_shadow_meta_flatten_batch(
    const NvDsTargetMiscDataBatch *batch,
    uint32_t expectedFrameNum,
    uint32_t expectedSourceId,
    SEVShadowTrack *out,
    int32_t maxOut);
