// sev_shm_sink.c
// GStreamer appsink callback for the shm_sink NV12 tap.
// See sev_shm_sink.h for the design contract.
//
// NV12 → RGB conversion rationale:
//   The original caps used format=RGB, which requires nvvideoconvert to
//   produce RGB output.  On L4T r36.5, VIC (Video Image Compositor) does not
//   support RGB/BGR conversion and the GPU compute fallback fails with:
//     NvVicCompose Failed
//     RGB/BGR Format transformation is not supported by VIC use GPU instead
//     [error] Internal data stream error: streaming stopped, reason error (-5)
//   This crashes the entire pipeline because shm_sink shares the mdtee tee
//   with the inference and motion-diff branches.
//
//   Fix: request NV12 (VIC-native 4:2:0 YUV semi-planar) from GStreamer and
//   do NV12→RGB conversion in software inside this callback via
//   sev_shm_writer_push_nv12_frame.  The ring buffer and per-trigger file
//   format remain RGB (no spec change, no reader change).
//
// GStreamer caps for the shm_sink branch (in MotionDiffReader.swift):
//   ! capsfilter caps=video/x-raw,format=NV12,width=1920,height=1080
//
// Buffer layout for NV12 from nvvideoconvert (no alignment padding):
//   Y plane:  y_stride * height bytes,  y_stride  = width = 1920
//   UV plane: uv_stride * (height/2) bytes, uv_stride = width = 1920
//   Total: 1920 * 1080 * 3/2 = 3,110,400 bytes
//
//   Tegra nvvideoconvert with nvbuf-memory-type=0 produces packed NV12 when
//   the explicit capsfilter enforces width=1920,height=1080 — no stride
//   padding is inserted.  If future hardware or GStreamer versions add padding,
//   we read the width/height from the caps and compute strides accordingly
//   (assuming width-aligned strides, which is standard for NV12).
//
// gst/video/video.h (libgstvideo) is intentionally NOT used here because
// libgstvideo is not linked into the CGStreamer target in Package.swift.
// Width/height are read directly from the GstCaps GstStructure using
// gst_structure_get_int() from gst/gst.h (part of libgstreamer-1.0, which
// IS linked).

#include "sev_shm_sink.h"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// new-sample callback
// ---------------------------------------------------------------------------

static GstFlowReturn shm_new_sample(GstAppSink *sink, gpointer user_data) {
    SEVShmWriter *writer = (SEVShmWriter *)user_data;
    if (!writer) return GST_FLOW_OK;

    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_OK;

    GstBuffer *buf = gst_sample_get_buffer(sample);
    if (!buf) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // Determine width and height from caps.
    // Default to 1920×1080 (the value enforced by the capsfilter in
    // MotionDiffReader.buildPipelineString).  Reading from caps is a
    // defensive measure against misconfiguration.
    uint32_t width  = 1920;
    uint32_t height = 1080;
    GstCaps *caps = gst_sample_get_caps(sample);
    if (caps) {
        GstStructure *s = gst_caps_get_structure(caps, 0);
        if (s) {
            gint w = 0, h = 0;
            if (gst_structure_get_int(s, "width", &w)  && w > 0) width  = (uint32_t)w;
            if (gst_structure_get_int(s, "height", &h) && h > 0) height = (uint32_t)h;
        }
    }

    // NV12 strides: nvvideoconvert with nvbuf-memory-type=0 produces packed
    // NV12 with y_stride = uv_stride = width (no row padding for standard
    // resolutions like 1920×1080).
    uint32_t y_stride  = width;
    uint32_t uv_stride = width;

    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_READ)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // Wall-clock timestamp for the frame record (CLOCK_REALTIME, nanoseconds).
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t capture_ns_wall =
        (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;

    // NV12 plane layout:
    //   Y plane starts at map.data + 0
    //   UV plane starts at map.data + y_stride * height
    const uint8_t *y_plane  = map.data;
    const uint8_t *uv_plane = map.data + (size_t)y_stride * height;

    sev_shm_writer_push_nv12_frame(
        writer,
        y_plane, uv_plane,
        y_stride, uv_stride,
        width, height,
        capture_ns_wall
    );

    gst_buffer_unmap(buf, &map);
    gst_sample_unref(sample);

    return GST_FLOW_OK;
}

// ---------------------------------------------------------------------------
// sev_shm_sink_install_callback
// ---------------------------------------------------------------------------

void sev_shm_sink_install_callback(GstElement *appsink, SEVShmWriter *writer) {
    if (!appsink || !writer) return;

    GstAppSink *app_sink = GST_APP_SINK(appsink);

    GstAppSinkCallbacks cbs = {
        .eos         = NULL,
        .new_preroll = NULL,
        .new_sample  = shm_new_sample,
    };

    // userData is the SEVShmWriter* directly — no Swift retain/release
    // lifecycle here.  The caller (MotionDiffReader.startPipeline) owns the
    // writer and must ensure it outlives the pipeline.
    gst_app_sink_set_callbacks(app_sink, &cbs, writer, NULL);
}
