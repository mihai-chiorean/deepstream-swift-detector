#include <gst/app/gstappsrc.h>
#include <gst/gst.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sev_motion_diff.h"

typedef struct {
    int frame_heartbeats;
    int motion_events;
    int last_foreground_count;
    int scene_samples;
    int quality_samples;
    int quality_mask_nonnull;
    int quality_mask_count;
} TestState;

void sev_motion_frame_entry(void *user_data) {
    TestState *state = user_data;
    state->frame_heartbeats++;
}

void sev_motion_appsink_entry(
    const SEVMotionEvent *event,
    void *user_data
) {
    (void)event;
    TestState *state = user_data;
    state->motion_events++;
    state->last_foreground_count = event->fg_count;
}

void sev_scene_luma_entry(
    const uint8_t *luma,
    int32_t width,
    int32_t height,
    double t_sec,
    int32_t foreground_count,
    int32_t total_pixels,
    void *user_data
) {
    (void)luma;
    (void)width;
    (void)height;
    (void)t_sec;
    (void)foreground_count;
    (void)total_pixels;
    TestState *state = user_data;
    state->scene_samples++;
}

void sev_image_quality_luma_entry(
    const uint8_t *luma,
    int32_t width,
    int32_t height,
    double t_sec,
    int32_t foreground_count,
    int32_t total_pixels,
    const uint8_t *foreground_mask,
    int32_t foreground_mask_count,
    void *user_data
) {
    (void)luma;
    (void)width;
    (void)height;
    (void)t_sec;
    (void)foreground_count;
    TestState *state = user_data;
    state->quality_samples++;
    state->quality_mask_nonnull = foreground_mask != NULL;
    state->quality_mask_count = foreground_mask_count;
    if (foreground_mask != NULL && foreground_mask_count == total_pixels) {
        for (int32_t i = 0; i < foreground_mask_count; i++) {
            if (foreground_mask[i] > 1) {
                state->quality_mask_nonnull = 0;
                break;
            }
        }
    }
}

static int fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

int main(int argc, char **argv) {
    setenv("MOTION_MIN_BLOB_AREA", "5000", 1);
    gst_init(&argc, &argv);

    GError *error = NULL;
    GstElement *pipeline = gst_parse_launch(
        "appsrc name=source is-live=false format=time "
        "! video/x-raw,format=NV12,width=320,height=180,framerate=30/1 "
        "! appsink name=motion_sink sync=false",
        &error
    );
    if (pipeline == NULL) {
        if (error != NULL) {
            fprintf(stderr, "pipeline creation failed: %s\n", error->message);
            g_error_free(error);
        }
        return fail("could not create GStreamer test pipeline");
    }

    GstElement *source = gst_bin_get_by_name(GST_BIN(pipeline), "source");
    GstElement *sink = gst_bin_get_by_name(GST_BIN(pipeline), "motion_sink");
    if (source == NULL || sink == NULL) {
        if (source != NULL) gst_object_unref(source);
        if (sink != NULL) gst_object_unref(sink);
        gst_object_unref(pipeline);
        return fail("test pipeline elements were not found");
    }

    TestState state = {0};
    sev_motion_diff_install_callback(sink, &state);

    GstStateChangeReturn state_result = gst_element_set_state(pipeline, GST_STATE_PLAYING);
    if (state_result == GST_STATE_CHANGE_FAILURE) {
        gst_object_unref(source);
        gst_object_unref(sink);
        gst_object_unref(pipeline);
        return fail("test pipeline did not enter PLAYING");
    }

    const gsize nv12_bytes = 320u * 180u * 3u / 2u;
    GstBuffer *buffer = gst_buffer_new_allocate(NULL, nv12_bytes, NULL);
    GstMapInfo map;
    if (buffer == NULL || !gst_buffer_map(buffer, &map, GST_MAP_WRITE)) {
        if (buffer != NULL) gst_buffer_unref(buffer);
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(source);
        gst_object_unref(sink);
        gst_object_unref(pipeline);
        return fail("could not allocate quiet NV12 frame");
    }
    memset(map.data, 128, map.size);
    gst_buffer_unmap(buffer, &map);
    GST_BUFFER_PTS(buffer) = 0;
    GST_BUFFER_DURATION(buffer) = GST_SECOND / 30;

    GstFlowReturn push_result = gst_app_src_push_buffer(GST_APP_SRC(source), buffer);
    GstBuffer *changed_buffer = gst_buffer_new_allocate(NULL, nv12_bytes, NULL);
    if (changed_buffer == NULL || !gst_buffer_map(changed_buffer, &map, GST_MAP_WRITE)) {
        if (changed_buffer != NULL) gst_buffer_unref(changed_buffer);
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(source);
        gst_object_unref(sink);
        gst_object_unref(pipeline);
        return fail("could not allocate changed NV12 frame");
    }
    memset(map.data, 255, map.size);
    gst_buffer_unmap(changed_buffer, &map);
    GST_BUFFER_PTS(changed_buffer) = GST_SECOND / 30;
    GST_BUFFER_DURATION(changed_buffer) = GST_SECOND / 30;
    GstFlowReturn changed_push_result = gst_app_src_push_buffer(
        GST_APP_SRC(source), changed_buffer
    );
    GstFlowReturn eos_result = gst_app_src_end_of_stream(GST_APP_SRC(source));
    GstBus *bus = gst_element_get_bus(pipeline);
    GstMessage *message = gst_bus_timed_pop_filtered(
        bus,
        5 * GST_SECOND,
        GST_MESSAGE_ERROR | GST_MESSAGE_EOS
    );

    int result = 0;
    if (push_result != GST_FLOW_OK || changed_push_result != GST_FLOW_OK
        || eos_result != GST_FLOW_OK) {
        result = fail("test frames did not traverse appsrc");
    } else if (message == NULL) {
        result = fail("test pipeline timed out");
    } else if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
        result = fail("test pipeline emitted an error");
    } else if (state.frame_heartbeats != 2) {
        result = fail("valid frames did not emit exactly two heartbeats");
    } else if (state.motion_events != 1) {
        result = fail("changed frame did not emit exactly one semantic motion event");
    } else if (state.last_foreground_count != 320 * 180) {
        result = fail("motion event did not preserve the full foreground count");
    } else if (state.scene_samples != 1 || state.quality_samples != 1) {
        result = fail("quiet seed frame did not feed both independent luma observers");
    } else if (!state.quality_mask_nonnull
        || state.quality_mask_count != 320 * 180) {
        result = fail("image-quality callback did not receive an exact-sized binary mask");
    } else {
        puts("PASS: observers sampled the quiet seed with an exact image-quality mask");
    }

    if (message != NULL) gst_message_unref(message);
    gst_object_unref(bus);
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(source);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
    return result;
}
