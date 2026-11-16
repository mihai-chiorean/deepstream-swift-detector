#include "rtp_stream_epoch.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static const char *EPOCH_A = "3b12f1df-5232-4804-897e-917bf397618a";
static const char *EPOCH_B = "6ba7b810-9dad-41d1-80b4-00c04fd430c8";

static void assert_binding(
    SEVStreamEpochBinding binding,
    int32_t status,
    int32_t reason,
    const char *value)
{
    assert(binding.status == status);
    assert(binding.reason == reason);
    assert(strcmp(binding.value, value ? value : "") == 0);
}

static void test_bind_and_stable_repeat(void)
{
    SEVStreamEpochLatch latch;
    sev_stream_epoch_latch_init(&latch);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&latch),
        SEV_STREAM_EPOCH_UNAVAILABLE,
        SEV_STREAM_EPOCH_REASON_MISSING,
        NULL);

    const char *values[] = {EPOCH_A};
    sev_stream_epoch_latch_observe(&latch, values, 1);
    sev_stream_epoch_latch_observe(&latch, values, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&latch),
        SEV_STREAM_EPOCH_VALID,
        SEV_STREAM_EPOCH_REASON_NONE,
        EPOCH_A);
}

static void test_conflict_never_recovers(void)
{
    SEVStreamEpochLatch latch;
    sev_stream_epoch_latch_init(&latch);
    const char *first[] = {EPOCH_A};
    const char *second[] = {EPOCH_B};
    sev_stream_epoch_latch_observe(&latch, first, 1);
    sev_stream_epoch_latch_observe(&latch, second, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&latch),
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_CONFLICTING,
        NULL);
    sev_stream_epoch_latch_observe(&latch, first, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&latch),
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_CONFLICTING,
        NULL);
}

static void test_missing_malformed_and_multiple(void)
{
    SEVStreamEpochLatch missing;
    sev_stream_epoch_latch_init(&missing);
    sev_stream_epoch_latch_observe(&missing, NULL, 0);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&missing),
        SEV_STREAM_EPOCH_UNAVAILABLE,
        SEV_STREAM_EPOCH_REASON_MISSING,
        NULL);

    const char *valid[] = {EPOCH_A};
    sev_stream_epoch_latch_observe(&missing, valid, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&missing),
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_CONFLICTING,
        NULL);

    SEVStreamEpochLatch malformed;
    sev_stream_epoch_latch_init(&malformed);
    const char *bad[] = {"not-a-uuid"};
    sev_stream_epoch_latch_observe(&malformed, bad, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&malformed),
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_MALFORMED,
        NULL);

    SEVStreamEpochLatch multiple;
    sev_stream_epoch_latch_init(&multiple);
    const char *duplicates[] = {EPOCH_A, EPOCH_A};
    sev_stream_epoch_latch_observe(&multiple, duplicates, 2);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&multiple),
        SEV_STREAM_EPOCH_INVALID,
        SEV_STREAM_EPOCH_REASON_MULTIPLE,
        NULL);
}

static void test_pipeline_cycle_reset(void)
{
    SEVStreamEpochLatch firstCycle;
    sev_stream_epoch_latch_init(&firstCycle);
    const char *first[] = {EPOCH_A};
    sev_stream_epoch_latch_observe(&firstCycle, first, 1);

    SEVStreamEpochLatch nextCycle;
    sev_stream_epoch_latch_init(&nextCycle);
    const char *second[] = {EPOCH_B};
    sev_stream_epoch_latch_observe(&nextCycle, second, 1);
    assert_binding(
        sev_stream_epoch_latch_snapshot(&nextCycle),
        SEV_STREAM_EPOCH_VALID,
        SEV_STREAM_EPOCH_REASON_NONE,
        EPOCH_B);

    assert_binding(
        sev_stream_epoch_latch_snapshot(NULL),
        SEV_STREAM_EPOCH_UNAVAILABLE,
        SEV_STREAM_EPOCH_REASON_UNSUPPORTED,
        NULL);
}

int main(void)
{
    test_bind_and_stable_repeat();
    test_conflict_never_recovers();
    test_missing_malformed_and_multiple();
    test_pipeline_cycle_reset();
    puts("RTPStreamEpochTests: PASS");
    return 0;
}
