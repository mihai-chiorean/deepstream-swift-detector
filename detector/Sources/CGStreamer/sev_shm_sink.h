// sev_shm_sink.h
// GStreamer appsink callback installer for the shm_sink branch.
//
// The shm_sink branch taps full-resolution 1080p RGB off mdtee and feeds each
// frame into SEVShmWriter's ring buffer.  This shim mirrors
// sev_motion_diff_install_callback in its callback-installation pattern:
//   - userData is a retained SEVShmWriter* (not a Swift object this time).
//   - The streaming thread calls gst_app_sink_pull_sample, maps the buffer,
//     stamps the frame with CLOCK_REALTIME, and calls
//     sev_shm_writer_push_frame.
//   - No Swift object is involved at all: the C shim speaks directly to the
//     C writer, avoiding any Swift/C ABI boundary on the hot path.
//
// Threading contract:
//   new_sample runs on the GStreamer streaming thread.  SEVShmWriter's
//   push_frame is mutex-guarded internally.  The caller must not destroy the
//   writer until gst_element_set_state(NULL) has returned (which drains the
//   streaming thread).

#pragma once

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include "sev_shm_writer.h"

// Install the new-sample callback on the shm_sink appsink element.
//
//   appsink  — result of gst_bin_get_by_name(pipeline, "shm_sink").
//              Caller still owns the ref.
//   writer   — SEVShmWriter* created by sev_shm_writer_new().
//              Must remain valid until gst_element_set_state(NULL) returns.
//
// Must be called before gst_element_set_state(PLAYING).
void sev_shm_sink_install_callback(GstElement *appsink, SEVShmWriter *writer);
