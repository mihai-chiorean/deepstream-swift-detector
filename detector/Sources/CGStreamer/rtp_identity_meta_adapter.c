#include "rtp_identity_meta_adapter.h"

#include "rtp_frame_correlator.h"

gpointer sev_copy_rtp_identity_payload(gpointer data, gpointer userData)
{
    (void)userData;
    if (!data) return NULL;
    SEVRawRTPFrameIdentity *copy = g_new(SEVRawRTPFrameIdentity, 1);
    *copy = *(const SEVRawRTPFrameIdentity *)data;
    return copy;
}

void sev_release_rtp_identity_payload(gpointer data, gpointer userData)
{
    (void)userData;
    g_free(data);
}

gpointer sev_transform_rtp_identity_to_nvds(gpointer data, gpointer userData)
{
    NvDsUserMeta *userMeta = (NvDsUserMeta *)data;
    return sev_copy_rtp_identity_payload(
        userMeta ? userMeta->user_meta_data : NULL,
        userData);
}

void sev_release_rtp_identity_from_nvds(gpointer data, gpointer userData)
{
    NvDsUserMeta *userMeta = (NvDsUserMeta *)data;
    if (!userMeta) return;
    sev_release_rtp_identity_payload(userMeta->user_meta_data, userData);
    userMeta->user_meta_data = NULL;
}
