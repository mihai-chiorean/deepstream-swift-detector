#include "rtp_frame_correlator.h"

#include <stddef.h>
#include <string.h>

static SEVRTPFrameSlot *find_pts(
    SEVRTPFrameSlot *slots, uint64_t ptsNs)
{
    for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
        if (slots[i].used && slots[i].ptsNs == ptsNs) return &slots[i];
    }
    return NULL;
}

static SEVRTPFrameSlot *allocate_slot(SEVRTPFrameSlot *slots)
{
    SEVRTPFrameSlot *oldest = &slots[0];
    for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
        if (!slots[i].used) return &slots[i];
        if (slots[i].order < oldest->order) oldest = &slots[i];
    }
    memset(oldest, 0, sizeof(*oldest));
    return oldest;
}

static void mark_duplicate_timestamp_ambiguous(
    SEVRTPFrameSlot *slots,
    uint64_t ptsNs,
    uint32_t timestamp90k,
    uint32_t ssrc)
{
    for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
        SEVRTPFrameSlot *slot = &slots[i];
        if (!slot->used || slot->ptsNs == ptsNs) continue;
        if (slot->identity.timestamp90k != timestamp90k ||
            slot->identity.ssrc != ssrc) continue;
        slot->identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        slot->identity.reason = SEV_RTP_REASON_AMBIGUOUS;
    }
}

static void invalidate_all(SEVRTPFrameSlot *slots, int32_t reason)
{
    for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
        if (!slots[i].used) continue;
        slots[i].identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        slots[i].identity.reason = reason;
    }
}

static void lose_packet_boundary(
    SEVRTPFrameCorrelator *correlator, int32_t reason)
{
    invalidate_all(correlator->packetSlots, reason);
    invalidate_all(correlator->parsedSlots, reason);
    // The next packet may be in the middle of an access unit. Do not restore
    // validity until a subsequent RTP-timestamp boundary is observed.
    correlator->hasSequence = 0;
    correlator->hasObservedPacket = 0;
}

SEVRawRTPFrameIdentity sev_rtp_identity_unavailable(int32_t reason)
{
    SEVRawRTPFrameIdentity identity;
    memset(&identity, 0, sizeof(identity));
    identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
    identity.reason = reason;
    return identity;
}

void sev_rtp_correlator_reset(SEVRTPFrameCorrelator *correlator)
{
    if (!correlator) return;
    memset(correlator, 0, sizeof(*correlator));
}

void sev_rtp_correlator_observe_packet(
    SEVRTPFrameCorrelator *correlator,
    int packetValid,
    int ptsValid,
    uint64_t ptsNs,
    uint32_t timestamp90k,
    uint32_t ssrc,
    uint16_t sequence,
    int marker,
    int discontinuity)
{
    if (!correlator) return;
    if (!packetValid) {
        lose_packet_boundary(correlator, SEV_RTP_REASON_INVALID_PACKET);
        return;
    }
    if (!ptsValid) {
        lose_packet_boundary(correlator, SEV_RTP_REASON_MISSING_PTS);
        return;
    }

    int sequenceBreak = 0;
    if (correlator->hasSequence) {
        uint16_t expected = (uint16_t)(correlator->lastSequence + 1);
        sequenceBreak = correlator->lastSSRC != ssrc || expected != sequence;
    }
    if (discontinuity || sequenceBreak) {
        // A discontinuity can invalidate decoded frames still in flight. Keep
        // the slots long enough for exact PTS matches, but make every result
        // unavailable rather than letting a pre-gap identity escape.
        invalidate_all(correlator->packetSlots, SEV_RTP_REASON_DISCONTINUITY);
        invalidate_all(correlator->parsedSlots, SEV_RTP_REASON_DISCONTINUITY);
        correlator->hasObservedPacket = 0;
    }

    int firstWithoutBoundary = !correlator->hasObservedPacket;
    correlator->lastSSRC = ssrc;
    correlator->lastSequence = sequence;
    correlator->hasSequence = 1;
    correlator->hasObservedPacket = 1;

    SEVRTPFrameSlot *slot = find_pts(correlator->packetSlots, ptsNs);
    if (!slot) {
        slot = allocate_slot(correlator->packetSlots);
        memset(slot, 0, sizeof(*slot));
        slot->used = 1;
        slot->ptsNs = ptsNs;
        slot->order = ++correlator->nextOrder;
        slot->identity.status = (discontinuity || sequenceBreak || firstWithoutBoundary)
            ? SEV_RTP_CORRELATION_UNAVAILABLE
            : SEV_RTP_CORRELATION_VALID;
        slot->identity.reason = (discontinuity || sequenceBreak || firstWithoutBoundary)
            ? SEV_RTP_REASON_DISCONTINUITY
            : SEV_RTP_REASON_NONE;
        slot->identity.timestamp90k = timestamp90k;
        slot->identity.ssrc = ssrc;
    } else if (slot->identity.timestamp90k != timestamp90k ||
               slot->identity.ssrc != ssrc) {
        slot->identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        slot->identity.reason = SEV_RTP_REASON_AMBIGUOUS;
    }

    slot->identity.packetCount++;
    if (marker) slot->identity.markerSeen = 1;

    // Two in-flight AUs with the same (SSRC, RTP timestamp) cannot be keyed
    // uniquely by the proposed identity tuple. Suppress every ambiguity that is
    // observable before either frame leaves this bounded correlator.
    mark_duplicate_timestamp_ambiguous(
        correlator->packetSlots, ptsNs, timestamp90k, ssrc);
    mark_duplicate_timestamp_ambiguous(
        correlator->parsedSlots, ptsNs, timestamp90k, ssrc);
    if (slot->identity.reason != SEV_RTP_REASON_AMBIGUOUS) {
        for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
            SEVRTPFrameSlot *other = &correlator->packetSlots[i];
            if (other == slot || !other->used || other->ptsNs == ptsNs) continue;
            if (other->identity.timestamp90k == timestamp90k &&
                other->identity.ssrc == ssrc) {
                slot->identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
                slot->identity.reason = SEV_RTP_REASON_AMBIGUOUS;
                break;
            }
        }
        for (size_t i = 0; i < SEV_RTP_CORRELATOR_CAPACITY; i++) {
            SEVRTPFrameSlot *other = &correlator->parsedSlots[i];
            if (!other->used || other->ptsNs == ptsNs) continue;
            if (other->identity.timestamp90k == timestamp90k &&
                other->identity.ssrc == ssrc) {
                slot->identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
                slot->identity.reason = SEV_RTP_REASON_AMBIGUOUS;
                break;
            }
        }
    }
}

SEVRawRTPFrameIdentity sev_rtp_correlator_confirm_access_unit(
    SEVRTPFrameCorrelator *correlator,
    int ptsValid,
    uint64_t ptsNs,
    int accessUnitAligned)
{
    if (!correlator) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_DISABLED);
    }
    if (!ptsValid) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PTS);
    }

    SEVRTPFrameSlot *packet = find_pts(correlator->packetSlots, ptsNs);
    SEVRawRTPFrameIdentity identity = packet
        ? packet->identity
        : sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PACKET);
    if (packet) memset(packet, 0, sizeof(*packet));

    if (!accessUnitAligned) {
        identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        identity.reason = SEV_RTP_REASON_UNALIGNED_AU;
    }

    SEVRTPFrameSlot *parsed = find_pts(correlator->parsedSlots, ptsNs);
    if (parsed) {
        parsed->identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        parsed->identity.reason = SEV_RTP_REASON_AMBIGUOUS;
        identity.status = SEV_RTP_CORRELATION_UNAVAILABLE;
        identity.reason = SEV_RTP_REASON_AMBIGUOUS;
        return identity;
    }

    parsed = allocate_slot(correlator->parsedSlots);
    memset(parsed, 0, sizeof(*parsed));
    parsed->used = 1;
    parsed->ptsNs = ptsNs;
    parsed->order = ++correlator->nextOrder;
    parsed->identity = identity;
    return identity;
}

SEVRawRTPFrameIdentity sev_rtp_correlator_match_decoded(
    SEVRTPFrameCorrelator *correlator,
    int ptsValid,
    uint64_t ptsNs)
{
    if (!correlator) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_DISABLED);
    }
    if (!ptsValid) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PTS);
    }
    SEVRTPFrameSlot *parsed = find_pts(correlator->parsedSlots, ptsNs);
    if (!parsed) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PACKET);
    }
    SEVRawRTPFrameIdentity identity = parsed->identity;
    memset(parsed, 0, sizeof(*parsed));
    return identity;
}
