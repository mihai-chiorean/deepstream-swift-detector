#include "tracker_shadow_walker.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

static NvDsTargetMiscDataBatch valid_batch(
    NvDsTargetMiscDataStream *stream,
    NvDsTargetMiscDataObject *object,
    NvDsTargetMiscDataFrame *frame)
{
    memset(frame, 0, sizeof(*frame));
    frame->frameNum = 42;
    frame->tBbox.left = 10.0f;
    frame->tBbox.top = 20.0f;
    frame->tBbox.width = 30.0f;
    frame->tBbox.height = 40.0f;
    frame->confidence = 0.75f;
    frame->age = 99;
    frame->trackerState = INACTIVE;
    frame->visibility = 0.9f;

    memset(object, 0, sizeof(*object));
    object->list = frame;
    object->numObj = 1;
    object->uniqueId = UINT64_C(9007199254740993);
    object->classId = 1;

    memset(stream, 0, sizeof(*stream));
    stream->list = object;
    stream->streamID = 0;
    stream->numAllocated = 1;
    stream->numFilled = 1;

    NvDsTargetMiscDataBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.list = stream;
    batch.numAllocated = 1;
    batch.numFilled = 1;
    return batch;
}

int main(void) {
    NvDsTargetMiscDataStream stream;
    NvDsTargetMiscDataObject object;
    NvDsTargetMiscDataFrame frame;
    NvDsTargetMiscDataBatch batch = valid_batch(&stream, &object, &frame);
    SEVShadowTrack out[2];

    SEVShadowMetaResult result =
        sev_shadow_meta_flatten_batch(NULL, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);

    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_AVAILABLE);
    assert(result.count == 1);
    assert(out[0].trackerId == UINT64_C(9007199254740993));
    assert(out[0].trackerState == INACTIVE);
    assert(out[0].totalAgeFrames == 99);
    // outputVisibility is disabled by the production observer. Even a
    // finite value in the struct may be DS's zero/default sentinel, so the
    // walker must not claim that visibility evidence is present.
    assert(out[0].hasBorderVisibility == 0);
    assert(out[0].borderVisibility == 0.0f);

    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 0);
    assert(result.status == SEV_SHADOW_META_TRUNCATED);
    assert(result.count == 0);

    frame.frameNum = 41;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    frame.frameNum = 42;

    stream.numFilled = 2;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    stream.numFilled = 1;

    stream.streamID = 3;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    stream.streamID = 0;

    object.numObj = 0;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    object.numObj = 1;

    frame.trackerState = EMPTY;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    frame.trackerState = INACTIVE;

    frame.tBbox.width = 0.0f;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    frame.tBbox.width = 30.0f;

    NvDsTargetMiscDataObject objects[2] = {object, object};
    NvDsTargetMiscDataFrame frames[2] = {frame, frame};
    objects[0].list = &frames[0];
    objects[1].list = &frames[1];
    stream.list = objects;
    stream.numAllocated = 2;
    stream.numFilled = 2;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    stream.list = &object;
    stream.numAllocated = 1;
    stream.numFilled = 1;

    stream.list = NULL;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_MALFORMED);
    stream.list = &object;

    batch.numFilled = 0;
    result = sev_shadow_meta_flatten_batch(&batch, 42, 0, out, 2);
    assert(result.status == SEV_SHADOW_META_AVAILABLE);
    assert(result.count == 0);
    return 0;
}
