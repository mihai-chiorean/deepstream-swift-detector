#include "rtp_stream_epoch.h"

#include <string.h>

static SEVStreamEpochBinding binding_with(
    int32_t status, int32_t reason)
{
    SEVStreamEpochBinding binding;
    memset(&binding, 0, sizeof(binding));
    binding.status = status;
    binding.reason = reason;
    return binding;
}

static int is_hex(char value)
{
    return (value >= '0' && value <= '9') ||
        (value >= 'a' && value <= 'f') ||
        (value >= 'A' && value <= 'F');
}

static int is_uuid_v4(const char *value)
{
    if (!value || strlen(value) != 36) return 0;
    for (size_t i = 0; i < 36; i++) {
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (value[i] != '-') return 0;
        } else if (!is_hex(value[i])) {
            return 0;
        }
    }
    if (value[14] != '4') return 0;
    char variant = value[19];
    return variant == '8' || variant == '9' || variant == 'a' ||
        variant == 'A' || variant == 'b' || variant == 'B';
}

static SEVStreamEpochBinding binding_from_values(
    const char *const *values, size_t count)
{
    if (count == 0) {
        return binding_with(
            SEV_STREAM_EPOCH_UNAVAILABLE,
            SEV_STREAM_EPOCH_REASON_MISSING);
    }
    if (count > 1) {
        return binding_with(
            SEV_STREAM_EPOCH_INVALID,
            SEV_STREAM_EPOCH_REASON_MULTIPLE);
    }
    if (!values || !is_uuid_v4(values[0])) {
        return binding_with(
            SEV_STREAM_EPOCH_INVALID,
            SEV_STREAM_EPOCH_REASON_MALFORMED);
    }

    SEVStreamEpochBinding binding = binding_with(
        SEV_STREAM_EPOCH_VALID,
        SEV_STREAM_EPOCH_REASON_NONE);
    memcpy(binding.value, values[0], 36);
    binding.value[36] = '\0';
    return binding;
}

void sev_stream_epoch_latch_init(SEVStreamEpochLatch *latch)
{
    if (!latch) return;
    memset(latch, 0, sizeof(*latch));
    latch->binding = binding_with(
        SEV_STREAM_EPOCH_UNAVAILABLE,
        SEV_STREAM_EPOCH_REASON_MISSING);
}

void sev_stream_epoch_latch_observe(
    SEVStreamEpochLatch *latch,
    const char *const *values,
    size_t count)
{
    if (!latch) return;
    SEVStreamEpochBinding candidate = binding_from_values(values, count);
    if (!latch->observedSDP) {
        latch->observedSDP = 1;
        latch->binding = candidate;
        return;
    }

    // Once evidence is invalid it cannot recover inside the same pipeline
    // cycle. A fresh cycle creates a fresh latch.
    if (latch->binding.status == SEV_STREAM_EPOCH_INVALID) return;

    int sameValid =
        latch->binding.status == SEV_STREAM_EPOCH_VALID &&
        candidate.status == SEV_STREAM_EPOCH_VALID &&
        strcmp(latch->binding.value, candidate.value) == 0;
    int sameMissing =
        latch->binding.status == SEV_STREAM_EPOCH_UNAVAILABLE &&
        latch->binding.reason == SEV_STREAM_EPOCH_REASON_MISSING &&
        candidate.status == SEV_STREAM_EPOCH_UNAVAILABLE &&
        candidate.reason == SEV_STREAM_EPOCH_REASON_MISSING;
    if (sameValid || sameMissing) return;

    latch->binding = binding_with(
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_CONFLICTING);
}

SEVStreamEpochBinding sev_stream_epoch_latch_snapshot(
    const SEVStreamEpochLatch *latch)
{
    if (!latch) {
        return binding_with(
            SEV_STREAM_EPOCH_UNAVAILABLE,
            SEV_STREAM_EPOCH_REASON_UNSUPPORTED);
    }
    return latch->binding;
}
