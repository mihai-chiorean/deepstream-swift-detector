#include "rtp_frame_correlator.h"

#include <assert.h>
#include <stdio.h>

static void packet(
    SEVRTPFrameCorrelator *c,
    uint64_t pts,
    uint32_t ts,
    uint32_t ssrc,
    uint16_t seq,
    int marker,
    int discont)
{
    sev_rtp_correlator_observe_packet(
        c, 1, 1, pts, ts, ssrc, seq, marker, discont);
}

static SEVRawRTPFrameIdentity decode(
    SEVRTPFrameCorrelator *c, uint64_t pts)
{
    (void)sev_rtp_correlator_confirm_access_unit(c, 1, pts, 1);
    return sev_rtp_correlator_match_decoded(c, 1, pts);
}

static void expect_valid(
    SEVRawRTPFrameIdentity identity,
    uint32_t timestamp,
    uint32_t ssrc,
    uint32_t packets,
    int marker)
{
    assert(identity.status == SEV_RTP_CORRELATION_VALID);
    assert(identity.reason == SEV_RTP_REASON_NONE);
    assert(identity.timestamp90k == timestamp);
    assert(identity.ssrc == ssrc);
    assert(identity.packetCount == packets);
    assert(identity.markerSeen == marker);
}

static void test_multi_packet_and_marker_optional(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    // The first access unit is intentionally unavailable: observation may
    // have begun in its middle. The next RTP timestamp proves a boundary.
    packet(&c, 1000, 90000, 7, 10, 0, 0);
    packet(&c, 1000, 90000, 7, 11, 1, 0);
    assert(decode(&c, 1000).reason == SEV_RTP_REASON_DISCONTINUITY);

    packet(&c, 2000, 94500, 7, 12, 0, 0);
    packet(&c, 2000, 94500, 7, 13, 1, 0);
    expect_valid(decode(&c, 2000), 94500, 7, 2, 1);

    // A marker is useful diagnostics but h264parse is the AU authority; a
    // valid, aligned access unit remains valid when the camera omits marker.
    packet(&c, 3000, 99000, 7, 14, 0, 0);
    expect_valid(decode(&c, 3000), 99000, 7, 1, 0);
}

static void test_sequence_and_timestamp_wrap(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 1000, 0xfffffff0u, 9, 65535, 1, 0);
    assert(decode(&c, 1000).reason == SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 2000, 0x00000020u, 9, 0, 1, 0);
    expect_valid(decode(&c, 2000), 0x00000020u, 9, 1, 1);
}

static void test_decoder_reorder_uses_exact_pts(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0); // establish a timestamp boundary
    (void)decode(&c, 500);
    packet(&c, 3000, 300, 5, 1, 1, 0);
    packet(&c, 1000, 100, 5, 2, 1, 0);
    packet(&c, 2000, 200, 5, 3, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 3000, 1);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000, 1);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 2000, 1);
    expect_valid(sev_rtp_correlator_match_decoded(&c, 1, 1000), 100, 5, 1, 1);
    expect_valid(sev_rtp_correlator_match_decoded(&c, 1, 2000), 200, 5, 1, 1);
    expect_valid(sev_rtp_correlator_match_decoded(&c, 1, 3000), 300, 5, 1, 1);
}

static void test_loss_invalidates_in_flight_only(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000, 1);
    packet(&c, 2000, 200, 5, 3, 1, 0); // sequence 2 was lost
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 2000, 1);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 1000).reason ==
           SEV_RTP_REASON_DISCONTINUITY);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 2000).reason ==
           SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 3000, 300, 5, 4, 1, 0);
    expect_valid(decode(&c, 3000), 300, 5, 1, 1);
}

static void test_ssrc_change_and_explicit_discontinuity_fail_closed(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000, 1);
    packet(&c, 2000, 200, 6, 2, 1, 0);
    assert(decode(&c, 2000).reason == SEV_RTP_REASON_DISCONTINUITY);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 1000).reason ==
           SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 3000, 300, 6, 3, 1, 1);
    assert(decode(&c, 3000).reason == SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 4000, 400, 6, 4, 1, 0);
    expect_valid(decode(&c, 4000), 400, 6, 1, 1);
}

static void test_ambiguity_never_chooses_latest(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 0, 0);
    packet(&c, 1000, 101, 5, 2, 1, 0);
    assert(decode(&c, 1000).reason == SEV_RTP_REASON_AMBIGUOUS);

    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 1, 0);
    packet(&c, 2000, 100, 5, 2, 1, 0);
    assert(decode(&c, 1000).reason == SEV_RTP_REASON_AMBIGUOUS);
    assert(decode(&c, 2000).reason == SEV_RTP_REASON_AMBIGUOUS);
}

static void test_missing_unaligned_duplicate_and_evicted_are_unavailable(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    assert(sev_rtp_correlator_confirm_access_unit(&c, 0, 0, 1).reason ==
           SEV_RTP_REASON_MISSING_PTS);
    assert(sev_rtp_correlator_match_decoded(&c, 0, 0).reason ==
           SEV_RTP_REASON_MISSING_PTS);

    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000, 0);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 1000).reason ==
           SEV_RTP_REASON_UNALIGNED_AU);

    packet(&c, 2000, 200, 5, 2, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 2000, 1);
    assert(sev_rtp_correlator_confirm_access_unit(&c, 1, 2000, 1).reason ==
           SEV_RTP_REASON_AMBIGUOUS);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 2000).reason ==
           SEV_RTP_REASON_AMBIGUOUS);

    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 65535, 1, 0);
    (void)decode(&c, 500);
    for (uint64_t i = 0; i <= SEV_RTP_CORRELATOR_CAPACITY; i++) {
        packet(&c, 1000 + i, 100 + (uint32_t)i, 5, (uint16_t)i, 1, 0);
        (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000 + i, 1);
    }
    assert(sev_rtp_correlator_match_decoded(&c, 1, 1000).status ==
           SEV_RTP_CORRELATION_UNAVAILABLE);
}

static void test_invalid_packet_and_missing_pts_require_resync(void)
{
    SEVRTPFrameCorrelator c;
    sev_rtp_correlator_reset(&c);
    packet(&c, 500, 50, 5, 0, 1, 0);
    (void)decode(&c, 500);
    packet(&c, 1000, 100, 5, 1, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 1000, 1);

    sev_rtp_correlator_observe_packet(&c, 0, 0, 0, 0, 0, 0, 0, 0);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 1000).reason ==
           SEV_RTP_REASON_INVALID_PACKET);
    packet(&c, 2000, 200, 5, 2, 1, 0);
    assert(decode(&c, 2000).reason == SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 3000, 300, 5, 3, 1, 0);
    expect_valid(decode(&c, 3000), 300, 5, 1, 1);

    packet(&c, 3500, 350, 5, 4, 1, 0);
    (void)sev_rtp_correlator_confirm_access_unit(&c, 1, 3500, 1);
    sev_rtp_correlator_observe_packet(&c, 1, 0, 0, 0, 5, 5, 1, 0);
    assert(sev_rtp_correlator_match_decoded(&c, 1, 3500).reason ==
           SEV_RTP_REASON_MISSING_PTS);
    packet(&c, 4000, 400, 5, 6, 1, 0);
    assert(decode(&c, 4000).reason == SEV_RTP_REASON_DISCONTINUITY);
    packet(&c, 5000, 500, 5, 7, 1, 0);
    expect_valid(decode(&c, 5000), 500, 5, 1, 1);
}

int main(void)
{
    test_multi_packet_and_marker_optional();
    test_sequence_and_timestamp_wrap();
    test_decoder_reorder_uses_exact_pts();
    test_loss_invalidates_in_flight_only();
    test_ssrc_change_and_explicit_discontinuity_fail_closed();
    test_ambiguity_never_chooses_latest();
    test_missing_unaligned_duplicate_and_evicted_are_unavailable();
    test_invalid_packet_and_missing_pts_require_resync();
    puts("RTPFrameCorrelatorTests: PASS");
    return 0;
}
