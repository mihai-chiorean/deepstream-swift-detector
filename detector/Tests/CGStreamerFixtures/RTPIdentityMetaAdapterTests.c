#include "rtp_frame_correlator.h"
#include "rtp_identity_meta_adapter.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const char *EPOCH = "3b12f1df-5232-4804-897e-917bf397618a";

static void set_epoch(SEVRawRTPFrameIdentity *identity)
{
    identity->streamEpoch.status = SEV_STREAM_EPOCH_VALID;
    identity->streamEpoch.reason = SEV_STREAM_EPOCH_REASON_NONE;
    memcpy(identity->streamEpoch.value, EPOCH, 37);
}

static void test_payload_callbacks(void)
{
    SEVRawRTPFrameIdentity original = {
        .status = SEV_RTP_CORRELATION_VALID,
        .reason = SEV_RTP_REASON_NONE,
        .timestamp90k = 123456,
        .ssrc = 42,
        .packetCount = 7,
        .markerSeen = 1,
    };
    set_epoch(&original);

    SEVRawRTPFrameIdentity *copy =
        sev_copy_rtp_identity_payload(&original, NULL);
    assert(copy != NULL);
    assert(copy != &original);
    assert(copy->timestamp90k == original.timestamp90k);
    assert(copy->ssrc == original.ssrc);
    assert(copy->packetCount == original.packetCount);
    assert(copy->streamEpoch.status == SEV_STREAM_EPOCH_VALID);
    assert(strcmp(copy->streamEpoch.value, EPOCH) == 0);
    sev_release_rtp_identity_payload(copy, NULL);
}

static void test_nvds_wrapper_callbacks_preserve_wrapper(void)
{
    NvDsUserMeta wrapper = {0};
    wrapper.base_meta.meta_type = (NvDsMetaType)0x1234;
    SEVRawRTPFrameIdentity *owned = g_new(SEVRawRTPFrameIdentity, 1);
    *owned = (SEVRawRTPFrameIdentity){
        .status = SEV_RTP_CORRELATION_VALID,
        .reason = SEV_RTP_REASON_NONE,
        .timestamp90k = 654321,
        .ssrc = 99,
        .packetCount = 3,
        .markerSeen = 0,
    };
    set_epoch(owned);
    wrapper.user_meta_data = owned;

    SEVRawRTPFrameIdentity *copy =
        sev_transform_rtp_identity_to_nvds(&wrapper, NULL);
    assert(copy != NULL);
    assert(copy != owned);
    assert(copy->timestamp90k == owned->timestamp90k);
    assert(copy->ssrc == owned->ssrc);
    assert(copy->streamEpoch.reason == SEV_STREAM_EPOCH_REASON_NONE);
    assert(strcmp(copy->streamEpoch.value, EPOCH) == 0);
    assert(wrapper.user_meta_data == owned);
    assert(wrapper.base_meta.meta_type == (NvDsMetaType)0x1234);
    g_free(copy);

    sev_release_rtp_identity_from_nvds(&wrapper, NULL);
    assert(wrapper.user_meta_data == NULL);
    assert(wrapper.base_meta.meta_type == (NvDsMetaType)0x1234);

    assert(sev_transform_rtp_identity_to_nvds(NULL, NULL) == NULL);
    sev_release_rtp_identity_from_nvds(NULL, NULL);
}

int main(void)
{
    test_payload_callbacks();
    test_nvds_wrapper_callbacks_preserve_wrapper();
    puts("RTPIdentityMetaAdapterTests: PASS");
    return 0;
}
