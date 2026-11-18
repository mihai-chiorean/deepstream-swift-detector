// Minimal host-test stand-in for the DeepStream 7.1 ownership contract.
// The production cross-build compiles against NVIDIA's real nvdsmeta.h.

#pragma once

#include <glib.h>

typedef guint32 NvDsMetaType;

typedef struct {
    NvDsMetaType meta_type;
} NvDsBaseMeta;

typedef struct {
    NvDsBaseMeta base_meta;
    gpointer user_meta_data;
} NvDsUserMeta;
