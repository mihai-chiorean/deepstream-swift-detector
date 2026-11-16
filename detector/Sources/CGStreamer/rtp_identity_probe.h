// GStreamer/DeepStream adapter for the bounded raw-RTP frame correlator.

#pragma once

#include <gst/gst.h>
#include <nvdsmeta.h>

#include "rtp_frame_correlator.h"

// Installs probes on the named legacy source elements:
//   raw_rtp_source:on-sdp + raw_rtp_depay:sink -> au_parser:src -> dec:src
// Returns an opaque handle, or NULL when the legacy elements are unavailable.
// The caller must remove the probes before setting the pipeline to NULL.
void *sev_install_raw_rtp_identity_probes(GstElement *pipeline);
void sev_remove_raw_rtp_identity_probes(void *opaqueHandle);

// Reads exactly one transformed identity meta from a DeepStream frame. A
// missing or duplicate meta is unavailable; raw fields are meaningful only
// when status == SEV_RTP_CORRELATION_VALID.
SEVRawRTPFrameIdentity sev_extract_raw_rtp_identity(
    const NvDsFrameMeta *frameMeta);
