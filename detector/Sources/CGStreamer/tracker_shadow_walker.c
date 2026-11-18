// tracker_shadow_walker.c

#include "tracker_shadow_walker.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

// These bounds are deliberately above the production configuration while
// preventing corrupt/version-skewed counts from driving unbounded walks.
#define SEV_MAX_SHADOW_STREAMS 16U
#define SEV_MAX_SHADOW_TARGETS_PER_STREAM 4096U

static SEVShadowMetaResult shadow_result(SEVShadowMetaStatus status, int32_t count) {
    SEVShadowMetaResult result;
    result.status = (int32_t)status;
    result.count = status == SEV_SHADOW_META_AVAILABLE ? count : 0;
    return result;
}

static bool tracker_state_is_known(TRACKER_STATE state) {
    return state == ACTIVE || state == INACTIVE || state == TENTATIVE || state == PROJECTED;
}

static bool bbox_is_valid(const NvOSD_RectParams *bbox) {
    return isfinite(bbox->left) && isfinite(bbox->top) &&
           isfinite(bbox->width) && isfinite(bbox->height) &&
           bbox->width > 0.0f && bbox->height > 0.0f;
}

static bool key_was_seen(
    const NvDsTargetMiscDataBatch *batch,
    uint32_t streamLimit,
    uint32_t objectLimit,
    uint16_t classId,
    uint64_t uniqueId)
{
    for (uint32_t si = 0; si <= streamLimit; si++) {
        const NvDsTargetMiscDataStream *stream = batch->list + si;
        uint32_t lastObject = si == streamLimit ? objectLimit : stream->numFilled;
        for (uint32_t oi = 0; oi < lastObject; oi++) {
            const NvDsTargetMiscDataObject *object = stream->list + oi;
            if (object->classId == classId && object->uniqueId == uniqueId) {
                return true;
            }
        }
    }
    return false;
}

SEVShadowMetaResult sev_shadow_meta_flatten_batch(
    const NvDsTargetMiscDataBatch *batch,
    uint32_t expectedFrameNum,
    uint32_t expectedSourceId,
    SEVShadowTrack *out,
    int32_t maxOut)
{
    if (!batch || maxOut < 0 || (maxOut > 0 && !out)) {
        return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
    }
    if (batch->numFilled > batch->numAllocated ||
        batch->numAllocated > SEV_MAX_SHADOW_STREAMS ||
        (batch->numFilled > 0 && !batch->list)) {
        return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
    }

    uint32_t total = 0;
    uint32_t matchingStreams = 0;
    for (uint32_t si = 0; si < batch->numFilled; si++) {
        const NvDsTargetMiscDataStream *stream = batch->list + si;
        if (stream->streamID != expectedSourceId) {
            return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
        }
        matchingStreams++;
        if (matchingStreams > 1 ||
            stream->numFilled > stream->numAllocated ||
            stream->numAllocated > SEV_MAX_SHADOW_TARGETS_PER_STREAM ||
            (stream->numFilled > 0 && !stream->list)) {
            return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
        }

        if (stream->numFilled > UINT32_MAX - total) {
            return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
        }
        total += stream->numFilled;
        if (total > (uint32_t)maxOut) {
            return shadow_result(SEV_SHADOW_META_TRUNCATED, 0);
        }

        for (uint32_t oi = 0; oi < stream->numFilled; oi++) {
            const NvDsTargetMiscDataObject *object = stream->list + oi;
            // DS7.1 allocates exactly one frame for each live shadow target.
            // numAllocated is not initialized by allocateShadowTracks(), so
            // numObj == 1 is the authoritative count contract here.
            if (object->numObj != 1 || !object->list ||
                object->uniqueId == UINT64_MAX ||
                key_was_seen(batch, si, oi, object->classId, object->uniqueId)) {
                return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
            }

            const NvDsTargetMiscDataFrame *frame = object->list;
            if (frame->frameNum != expectedFrameNum ||
                !tracker_state_is_known(frame->trackerState) ||
                !isfinite(frame->confidence) ||
                !bbox_is_valid(&frame->tBbox)) {
                return shadow_result(SEV_SHADOW_META_MALFORMED, 0);
            }
        }
    }

    int32_t count = 0;
    for (uint32_t si = 0; si < batch->numFilled; si++) {
        const NvDsTargetMiscDataStream *stream = batch->list + si;
        for (uint32_t oi = 0; oi < stream->numFilled; oi++) {
            const NvDsTargetMiscDataObject *object = stream->list + oi;
            const NvDsTargetMiscDataFrame *frame = object->list;
            SEVShadowTrack *entry = out + count++;
            entry->trackerId = object->uniqueId;
            entry->classId = (int32_t)object->classId;
            entry->trackerState = (int32_t)frame->trackerState;
            entry->frameNum = frame->frameNum;
            entry->sourceId = stream->streamID;
            entry->totalAgeFrames = frame->age;
            entry->trackerConfidence = frame->confidence;
            entry->left = frame->tBbox.left;
            entry->top = frame->tBbox.top;
            entry->width = frame->tBbox.width;
            entry->height = frame->tBbox.height;
            // This observer deliberately leaves outputVisibility disabled.
            // DS initializes the field to 0 in that mode, which is
            // indistinguishable from a real, fully clipped bbox. Do not
            // publish that sentinel as evidence. A future producer that
            // explicitly enables outputVisibility must also plumb that fact
            // into this walker before exposing the diagnostic.
            entry->hasBorderVisibility = 0;
            entry->borderVisibility = 0.0f;
        }
    }
    return shadow_result(SEV_SHADOW_META_AVAILABLE, count);
}
