// DeepStream metadata ownership adapters for raw-RTP frame identity.

#pragma once

#include <glib.h>
#include <nvdsmeta.h>

gpointer sev_copy_rtp_identity_payload(gpointer data, gpointer userData);
void sev_release_rtp_identity_payload(gpointer data, gpointer userData);

// nvstreammux passes an NvDsUserMeta wrapper to these callbacks. They must
// copy/release user_meta_data without taking ownership of the pooled wrapper.
gpointer sev_transform_rtp_identity_to_nvds(gpointer data, gpointer userData);
void sev_release_rtp_identity_from_nvds(gpointer data, gpointer userData);
