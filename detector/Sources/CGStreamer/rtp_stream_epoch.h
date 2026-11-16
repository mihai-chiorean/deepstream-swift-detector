// Pure stream-epoch validation and one-cycle latch.

#pragma once

#include <stddef.h>
#include <stdint.h>

#define SEV_STREAM_EPOCH_TEXT_CAPACITY 37

typedef enum {
    SEV_STREAM_EPOCH_UNAVAILABLE = 0,
    SEV_STREAM_EPOCH_VALID = 1,
    SEV_STREAM_EPOCH_INVALID = 2,
} SEVStreamEpochStatus;

typedef enum {
    // Zero is deliberately the safe state for zero-initialized frame metadata.
    SEV_STREAM_EPOCH_REASON_MISSING = 0,
    SEV_STREAM_EPOCH_REASON_NONE = 1,
    SEV_STREAM_EPOCH_REASON_MALFORMED = 2,
    SEV_STREAM_EPOCH_REASON_MULTIPLE = 3,
    SEV_STREAM_EPOCH_REASON_CONFLICTING = 4,
    SEV_STREAM_EPOCH_REASON_UNSUPPORTED = 5,
} SEVStreamEpochReason;

typedef struct {
    int32_t status;
    int32_t reason;
    char value[SEV_STREAM_EPOCH_TEXT_CAPACITY];
} SEVStreamEpochBinding;

_Static_assert(
    sizeof(SEVStreamEpochBinding) == 48,
    "SEVStreamEpochBinding ABI drift");

typedef struct {
    int32_t observedSDP;
    SEVStreamEpochBinding binding;
} SEVStreamEpochLatch;

void sev_stream_epoch_latch_init(SEVStreamEpochLatch *latch);

// Observes all session-level x-sev-stream-epoch attribute values from
// one SDP. values may contain only the first value when count > 1 because the
// result is unconditionally invalid in that case.
void sev_stream_epoch_latch_observe(
    SEVStreamEpochLatch *latch,
    const char *const *values,
    size_t count);

SEVStreamEpochBinding sev_stream_epoch_latch_snapshot(
    const SEVStreamEpochLatch *latch);
