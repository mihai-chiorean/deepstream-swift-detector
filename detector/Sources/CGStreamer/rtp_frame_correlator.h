// Pure bounded RTP access-unit -> decoded-frame correlator.
//
// This header deliberately has no GStreamer or DeepStream dependency so the
// fail-closed state machine can be exercised natively on the build host. The
// GStreamer adapter lives in rtp_identity_probe.c.

#pragma once

#include <stdint.h>

#include "rtp_stream_epoch.h"

#define SEV_RTP_CORRELATOR_CAPACITY 64

typedef enum {
    SEV_RTP_CORRELATION_UNAVAILABLE = 0,
    SEV_RTP_CORRELATION_VALID = 1,
} SEVRTPCorrelationStatus;

typedef enum {
    SEV_RTP_REASON_NONE = 0,
    SEV_RTP_REASON_DISABLED = 1,
    SEV_RTP_REASON_MISSING_PACKET = 2,
    SEV_RTP_REASON_INVALID_PACKET = 3,
    SEV_RTP_REASON_MISSING_PTS = 4,
    SEV_RTP_REASON_AMBIGUOUS = 5,
    SEV_RTP_REASON_DISCONTINUITY = 6,
    SEV_RTP_REASON_UNALIGNED_AU = 7,
} SEVRTPCorrelationReason;

typedef struct {
    int32_t status;
    int32_t reason;
    uint32_t timestamp90k;
    uint32_t ssrc;
    uint32_t packetCount;
    int32_t markerSeen;
    // Snapshotted at decoder output from this RTSP pipeline cycle's SDP latch.
    // It travels in the same DeepStream user meta as the raw RTP fields so a
    // queued old frame can never be paired with a later mutable epoch value.
    SEVStreamEpochBinding streamEpoch;
} SEVRawRTPFrameIdentity;

_Static_assert(
    sizeof(SEVRawRTPFrameIdentity) == 72,
    "SEVRawRTPFrameIdentity ABI drift");

typedef struct {
    int used;
    uint64_t ptsNs;
    uint64_t order;
    SEVRawRTPFrameIdentity identity;
} SEVRTPFrameSlot;

typedef struct {
    SEVRTPFrameSlot packetSlots[SEV_RTP_CORRELATOR_CAPACITY];
    SEVRTPFrameSlot parsedSlots[SEV_RTP_CORRELATOR_CAPACITY];
    uint64_t nextOrder;
    uint32_t lastSSRC;
    uint16_t lastSequence;
    int hasSequence;
    int hasObservedPacket;
} SEVRTPFrameCorrelator;

SEVRawRTPFrameIdentity sev_rtp_identity_unavailable(int32_t reason);
void sev_rtp_correlator_reset(SEVRTPFrameCorrelator *correlator);

// Observe one video RTP packet before depayloading. ptsValid must reflect
// GST_CLOCK_TIME_IS_VALID; packetValid reflects successful RTP parsing.
void sev_rtp_correlator_observe_packet(
    SEVRTPFrameCorrelator *correlator,
    int packetValid,
    int ptsValid,
    uint64_t ptsNs,
    uint32_t timestamp90k,
    uint32_t ssrc,
    uint16_t sequence,
    int marker,
    int discontinuity);

// Confirm that h264parse produced exactly one access-unit-aligned buffer for
// ptsNs. The returned value is diagnostic; the same identity is retained for
// the decoder-output lookup.
SEVRawRTPFrameIdentity sev_rtp_correlator_confirm_access_unit(
    SEVRTPFrameCorrelator *correlator,
    int ptsValid,
    uint64_t ptsNs,
    int accessUnitAligned);

// Consume the exact parsed-AU identity for one decoded buffer. No nearest or
// latest fallback exists; a miss is explicitly unavailable.
SEVRawRTPFrameIdentity sev_rtp_correlator_match_decoded(
    SEVRTPFrameCorrelator *correlator,
    int ptsValid,
    uint64_t ptsNs);
