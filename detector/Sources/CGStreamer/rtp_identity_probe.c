#include "rtp_identity_probe.h"

#include "rtp_identity_meta_adapter.h"

#include <gst/rtp/gstrtpbuffer.h>
#include <gst/sdp/gstsdpmessage.h>
#include <gstnvdsmeta.h>

#include <string.h>

#define RAW_RTP_META_DESCRIPTOR "SEV.RAW_RTP_FRAME_IDENTITY"
#define STREAM_EPOCH_ATTRIBUTE "x-sev-stream-epoch"

typedef struct {
    gint refCount;
    GMutex mutex;
    SEVRTPFrameCorrelator correlator;
    SEVStreamEpochLatch epochLatch;
    GstElement *rtspSource;
    GstPad *rtpPad;
    GstPad *parserPad;
    GstPad *decoderPad;
    gulong rtpProbeID;
    gulong parserProbeID;
    gulong decoderProbeID;
    gulong sdpSignalID;
} SEVRawRTPProbeHandle;

static SEVRawRTPProbeHandle *handle_ref(SEVRawRTPProbeHandle *handle)
{
    g_atomic_int_inc(&handle->refCount);
    return handle;
}

static void handle_unref(gpointer data)
{
    SEVRawRTPProbeHandle *handle = data;
    if (!handle || !g_atomic_int_dec_and_test(&handle->refCount)) return;
    g_mutex_clear(&handle->mutex);
    g_free(handle);
}

static void handle_closure_unref(gpointer data, GClosure *closure)
{
    (void)closure;
    handle_unref(data);
}

static void on_sdp(
    GstElement *source, GstSDPMessage *message, gpointer userData)
{
    (void)source;
    SEVRawRTPProbeHandle *handle = userData;
    if (!handle || !message) return;

    const char *firstValue = NULL;
    size_t matchingCount = 0;
    guint attributeCount = gst_sdp_message_attributes_len(message);
    for (guint index = 0; index < attributeCount; index++) {
        const GstSDPAttribute *attribute =
            gst_sdp_message_get_attribute(message, index);
        if (!attribute || !attribute->key ||
            g_ascii_strcasecmp(attribute->key, STREAM_EPOCH_ATTRIBUTE) != 0) {
            continue;
        }
        if (matchingCount == 0) firstValue = attribute->value;
        matchingCount++;
    }

    const char *values[1] = {firstValue};
    g_mutex_lock(&handle->mutex);
    sev_stream_epoch_latch_observe(
        &handle->epochLatch,
        matchingCount > 0 ? values : NULL,
        matchingCount);
    g_mutex_unlock(&handle->mutex);
}

static NvDsMetaType raw_rtp_meta_type(void)
{
    static gsize once = 0;
    if (g_once_init_enter(&once)) {
        NvDsMetaType type = nvds_get_user_meta_type(
            (gchar *)RAW_RTP_META_DESCRIPTOR);
        g_once_init_leave(&once, (gsize)type);
    }
    return (NvDsMetaType)once;
}

static GstPadProbeReturn rtp_packet_probe(
    GstPad *pad, GstPadProbeInfo *info, gpointer userData)
{
    (void)pad;
    SEVRawRTPProbeHandle *handle = userData;
    GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!handle || !buffer) return GST_PAD_PROBE_OK;

    GstRTPBuffer rtp = GST_RTP_BUFFER_INIT;
    int packetValid = gst_rtp_buffer_map(buffer, GST_MAP_READ, &rtp);
    if (!packetValid) {
        g_mutex_lock(&handle->mutex);
        sev_rtp_correlator_observe_packet(
            &handle->correlator, 0, 0, 0, 0, 0, 0, 0, 0);
        g_mutex_unlock(&handle->mutex);
        return GST_PAD_PROBE_OK;
    }

    GstClockTime pts = GST_BUFFER_PTS(buffer);
    uint32_t timestamp = gst_rtp_buffer_get_timestamp(&rtp);
    uint32_t ssrc = gst_rtp_buffer_get_ssrc(&rtp);
    uint16_t sequence = gst_rtp_buffer_get_seq(&rtp);
    int marker = gst_rtp_buffer_get_marker(&rtp);
    gst_rtp_buffer_unmap(&rtp);

    g_mutex_lock(&handle->mutex);
    sev_rtp_correlator_observe_packet(
        &handle->correlator,
        1,
        GST_CLOCK_TIME_IS_VALID(pts),
        GST_CLOCK_TIME_IS_VALID(pts) ? (uint64_t)pts : 0,
        timestamp,
        ssrc,
        sequence,
        marker,
        GST_BUFFER_IS_DISCONT(buffer));
    g_mutex_unlock(&handle->mutex);
    return GST_PAD_PROBE_OK;
}

static int parser_is_access_unit_aligned(GstPad *pad)
{
    GstCaps *caps = gst_pad_get_current_caps(pad);
    if (!caps || gst_caps_is_empty(caps)) {
        if (caps) gst_caps_unref(caps);
        return 0;
    }
    const GstStructure *structure = gst_caps_get_structure(caps, 0);
    const gchar *alignment = structure
        ? gst_structure_get_string(structure, "alignment")
        : NULL;
    int aligned = alignment && strcmp(alignment, "au") == 0;
    gst_caps_unref(caps);
    return aligned;
}

static GstPadProbeReturn parsed_access_unit_probe(
    GstPad *pad, GstPadProbeInfo *info, gpointer userData)
{
    SEVRawRTPProbeHandle *handle = userData;
    GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!handle || !buffer) return GST_PAD_PROBE_OK;
    GstClockTime pts = GST_BUFFER_PTS(buffer);
    int aligned = parser_is_access_unit_aligned(pad);

    g_mutex_lock(&handle->mutex);
    (void)sev_rtp_correlator_confirm_access_unit(
        &handle->correlator,
        GST_CLOCK_TIME_IS_VALID(pts),
        GST_CLOCK_TIME_IS_VALID(pts) ? (uint64_t)pts : 0,
        aligned);
    g_mutex_unlock(&handle->mutex);
    return GST_PAD_PROBE_OK;
}

static GstPadProbeReturn decoded_frame_probe(
    GstPad *pad, GstPadProbeInfo *info, gpointer userData)
{
    (void)pad;
    SEVRawRTPProbeHandle *handle = userData;
    GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!handle || !buffer) return GST_PAD_PROBE_OK;
    GstClockTime pts = GST_BUFFER_PTS(buffer);

    g_mutex_lock(&handle->mutex);
    SEVRawRTPFrameIdentity identity = sev_rtp_correlator_match_decoded(
        &handle->correlator,
        GST_CLOCK_TIME_IS_VALID(pts),
        GST_CLOCK_TIME_IS_VALID(pts) ? (uint64_t)pts : 0);
    // Snapshot the producer epoch beside the raw RTP timestamp before
    // nvstreammux. Broadcasters must never consult the mutable cycle latch.
    identity.streamEpoch = sev_stream_epoch_latch_snapshot(
        &handle->epochLatch);
    g_mutex_unlock(&handle->mutex);

    // A pad probe may replace its buffer with a writable shallow copy. The
    // NVMM memory stays referenced; only metadata is added.
    GstBuffer *writable = gst_buffer_make_writable(buffer);
    if (!writable) return GST_PAD_PROBE_OK;
    GST_PAD_PROBE_INFO_DATA(info) = writable;

    SEVRawRTPFrameIdentity *owned = g_new(SEVRawRTPFrameIdentity, 1);
    *owned = identity;
    NvDsMeta *meta = gst_buffer_add_nvds_meta(
        writable, owned, NULL,
        sev_copy_rtp_identity_payload,
        sev_release_rtp_identity_payload);
    if (!meta) {
        g_free(owned);
        return GST_PAD_PROBE_OK;
    }
    meta->meta_type = raw_rtp_meta_type();
    meta->gst_to_nvds_meta_transform_func = sev_transform_rtp_identity_to_nvds;
    meta->gst_to_nvds_meta_release_func = sev_release_rtp_identity_from_nvds;
    return GST_PAD_PROBE_OK;
}

static void remove_probe(GstPad **pad, gulong *probeID)
{
    if (*pad && *probeID != 0) gst_pad_remove_probe(*pad, *probeID);
    *probeID = 0;
    if (*pad) gst_object_unref(*pad);
    *pad = NULL;
}

static void remove_epoch_signal(SEVRawRTPProbeHandle *handle)
{
    if (handle->rtspSource && handle->sdpSignalID != 0) {
        g_signal_handler_disconnect(handle->rtspSource, handle->sdpSignalID);
    }
    handle->sdpSignalID = 0;
    if (handle->rtspSource) gst_object_unref(handle->rtspSource);
    handle->rtspSource = NULL;
}

void *sev_install_raw_rtp_identity_probes(GstElement *pipeline)
{
    if (!pipeline || !GST_IS_BIN(pipeline)) return NULL;
    GstBin *bin = GST_BIN(pipeline);
    GstElement *source = gst_bin_get_by_name(bin, "raw_rtp_source");
    GstElement *depay = gst_bin_get_by_name(bin, "raw_rtp_depay");
    GstElement *parser = gst_bin_get_by_name(bin, "au_parser");
    GstElement *decoder = gst_bin_get_by_name(bin, "dec");
    if (!source || !depay || !parser || !decoder) {
        if (source) gst_object_unref(source);
        if (depay) gst_object_unref(depay);
        if (parser) gst_object_unref(parser);
        if (decoder) gst_object_unref(decoder);
        return NULL;
    }

    SEVRawRTPProbeHandle *handle = g_new0(SEVRawRTPProbeHandle, 1);
    handle->refCount = 1;
    g_mutex_init(&handle->mutex);
    sev_rtp_correlator_reset(&handle->correlator);
    sev_stream_epoch_latch_init(&handle->epochLatch);
    handle->rtspSource = source;
    handle->rtpPad = gst_element_get_static_pad(depay, "sink");
    handle->parserPad = gst_element_get_static_pad(parser, "src");
    handle->decoderPad = gst_element_get_static_pad(decoder, "src");
    gst_object_unref(depay);
    gst_object_unref(parser);
    gst_object_unref(decoder);

    handle->sdpSignalID = g_signal_connect_data(
        handle->rtspSource,
        "on-sdp",
        G_CALLBACK(on_sdp),
        handle_ref(handle),
        handle_closure_unref,
        0);

    if (!handle->sdpSignalID || !handle->rtpPad || !handle->parserPad ||
        !handle->decoderPad) {
        sev_remove_raw_rtp_identity_probes(handle);
        return NULL;
    }
    handle->rtpProbeID = gst_pad_add_probe(
        handle->rtpPad, GST_PAD_PROBE_TYPE_BUFFER,
        rtp_packet_probe, handle_ref(handle), handle_unref);
    handle->parserProbeID = gst_pad_add_probe(
        handle->parserPad, GST_PAD_PROBE_TYPE_BUFFER,
        parsed_access_unit_probe, handle_ref(handle), handle_unref);
    handle->decoderProbeID = gst_pad_add_probe(
        handle->decoderPad, GST_PAD_PROBE_TYPE_BUFFER,
        decoded_frame_probe, handle_ref(handle), handle_unref);
    if (!handle->rtpProbeID || !handle->parserProbeID || !handle->decoderProbeID) {
        sev_remove_raw_rtp_identity_probes(handle);
        return NULL;
    }
    return handle;
}

void sev_remove_raw_rtp_identity_probes(void *opaqueHandle)
{
    SEVRawRTPProbeHandle *handle = opaqueHandle;
    if (!handle) return;
    // Stop new epoch observations and downstream consumption first, then
    // prevent new AUs/packets.
    remove_epoch_signal(handle);
    remove_probe(&handle->decoderPad, &handle->decoderProbeID);
    remove_probe(&handle->parserPad, &handle->parserProbeID);
    remove_probe(&handle->rtpPad, &handle->rtpProbeID);
    handle_unref(handle);
}

SEVRawRTPFrameIdentity sev_extract_raw_rtp_identity(
    const NvDsFrameMeta *frameMeta)
{
    if (!frameMeta) {
        return sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PACKET);
    }
    const SEVRawRTPFrameIdentity *found = NULL;
    for (NvDsMetaList *node = frameMeta->frame_user_meta_list;
         node != NULL;
         node = node->next) {
        NvDsUserMeta *meta = (NvDsUserMeta *)node->data;
        if (!meta || meta->base_meta.meta_type != raw_rtp_meta_type()) continue;
        if (found || !meta->user_meta_data) {
            return sev_rtp_identity_unavailable(SEV_RTP_REASON_AMBIGUOUS);
        }
        found = (const SEVRawRTPFrameIdentity *)meta->user_meta_data;
    }
    return found
        ? *found
        : sev_rtp_identity_unavailable(SEV_RTP_REASON_MISSING_PACKET);
}
