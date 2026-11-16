// CGStreamer/shim.h
// C helper functions for the parts of GStreamer that don't import to Swift cleanly:
//   - GLib's GST_BIN/GST_APP_SINK casts (macros + void* casts)
//   - GstSample/GstBuffer extraction (returns through out-params for ergonomic Swift)
//
// Swift can call gst_init, gst_parse_launch, gst_element_set_state, etc. directly
// via the imported GStreamer headers — this shim only fills the gaps.

#pragma once

#include <gst/gst.h>
#include <gst/app/gstappsink.h>

// Cast helpers — GStreamer's GST_BIN(x), GST_APP_SINK(x) etc. are C macros
// that expand to G_TYPE_CHECK_INSTANCE_CAST which Swift can't import.

static inline GstBin *sev_gst_bin_cast(GstElement *element) {
    return GST_BIN(element);
}

static inline GstAppSink *sev_gst_app_sink_cast(GstElement *element) {
    return GST_APP_SINK(element);
}

static inline GstElement *sev_gst_app_sink_to_element(GstAppSink *sink) {
    return GST_ELEMENT(sink);
}

// Add an extra directory to the GStreamer plugin registry and immediately scan
// it for plugins.  Call this after gst_init() to ensure plugins installed in
// non-default paths (e.g. Ubuntu aarch64 packages) are discovered alongside the
// JetPack/deepstream plugins that the container runtime injects via GST_PLUGIN_PATH.
//
// Returns the number of plugins found in `path` (may be 0 if already cached).
static inline gint sev_gst_registry_scan_path(const gchar *path) {
    GstRegistry *registry = gst_registry_get();
    return gst_registry_scan_path(registry, path);
}

// Returns 1 if the element factory named `name` exists in the GStreamer registry,
// 0 otherwise. Use this at startup to probe optional elements and pick a fallback.
static inline int sev_gst_element_exists(const gchar *name) {
    GstElementFactory *factory = gst_element_factory_find(name);
    if (!factory) return 0;
    gst_object_unref(factory);
    return 1;
}

// Pull a sample, extract its raw byte buffer, and return it through out-params.
//
// On success returns 1 and fills `out_data`, `out_size`. The caller must call
// `sev_gst_release_sample` with the returned `out_sample` handle to free it.
// On EOS or error returns 0; out-params are zeroed.
//
// The returned data pointer is only valid until `sev_gst_release_sample` is
// called — copy the bytes into Swift-owned memory before releasing.
static inline int sev_gst_pull_sample(
    GstAppSink *sink,
    void **out_sample,
    void **out_data,
    size_t *out_size
) {
    *out_sample = NULL;
    *out_data = NULL;
    *out_size = 0;

    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (!sample) return 0;

    GstBuffer *buffer = gst_sample_get_buffer(sample);
    if (!buffer) {
        gst_sample_unref(sample);
        return 0;
    }

    // Map the buffer for reading. Allocate a small struct to hold the
    // GstSample + GstMapInfo until release.
    typedef struct {
        GstSample *sample;
        GstMapInfo map;
    } SampleHandle;

    SampleHandle *handle = (SampleHandle *)g_malloc(sizeof(SampleHandle));
    handle->sample = sample;

    if (!gst_buffer_map(buffer, &handle->map, GST_MAP_READ)) {
        gst_sample_unref(sample);
        g_free(handle);
        return 0;
    }

    *out_sample = handle;
    *out_data = handle->map.data;
    *out_size = handle->map.size;
    return 1;
}

// Timed variant: waits at most `timeout_ns` nanoseconds for a sample.
//
// Returns:
//   1  — sample available; fills out_sample / out_data / out_size.
//   0  — EOS or pipeline in NULL/READY state.
//  -1  — timeout expired without a sample (caller should retry or check bus).
//
// Caller must release with sev_gst_release_sample on return value 1.
static inline int sev_gst_try_pull_sample(
    GstAppSink *sink,
    GstClockTime timeout_ns,
    void **out_sample,
    void **out_data,
    size_t *out_size
) {
    *out_sample = NULL;
    *out_data = NULL;
    *out_size = 0;

    GstSample *sample = gst_app_sink_try_pull_sample(sink, timeout_ns);
    if (!sample) {
        // EOS returns NULL here too; distinguish via eos flag.
        if (gst_app_sink_is_eos(sink)) return 0;
        return -1;  // timeout
    }

    GstBuffer *buffer = gst_sample_get_buffer(sample);
    if (!buffer) {
        gst_sample_unref(sample);
        return 0;
    }

    typedef struct {
        GstSample *sample;
        GstMapInfo map;
    } SampleHandle;

    SampleHandle *handle = (SampleHandle *)g_malloc(sizeof(SampleHandle));
    handle->sample = sample;

    if (!gst_buffer_map(buffer, &handle->map, GST_MAP_READ)) {
        gst_sample_unref(sample);
        g_free(handle);
        return 0;
    }

    *out_sample = handle;
    *out_data = handle->map.data;
    *out_size = handle->map.size;
    return 1;
}

// Release a sample handle returned by sev_gst_pull_sample.
static inline void sev_gst_release_sample(void *sample_handle) {
    if (!sample_handle) return;
    typedef struct {
        GstSample *sample;
        GstMapInfo map;
    } SampleHandle;

    SampleHandle *handle = (SampleHandle *)sample_handle;
    GstBuffer *buffer = gst_sample_get_buffer(handle->sample);
    gst_buffer_unmap(buffer, &handle->map);
    gst_sample_unref(handle->sample);
    g_free(handle);
}

// Check the GStreamer bus for an error or EOS message (non-blocking).
//
// Returns:
//   0  — no pending error/EOS message.
//   1  — error message found; fills out_message (caller must g_free it).
//   2  — EOS message found; out_message is NULL.
//
// out_message is a g_strdup'd copy of "domain: message". Caller must g_free.
static inline int sev_gst_bus_pop_error(
    GstElement *pipeline,
    char **out_message
) {
    *out_message = NULL;
    GstBus *bus = gst_element_get_bus(pipeline);
    if (!bus) return 0;

    GstMessage *msg = gst_bus_pop_filtered(
        bus,
        GST_MESSAGE_ERROR | GST_MESSAGE_EOS
    );
    gst_object_unref(bus);
    if (!msg) return 0;

    if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
        gst_message_unref(msg);
        return 2;
    }

    // Error message.
    GError *err = NULL;
    gchar *dbg = NULL;
    gst_message_parse_error(msg, &err, &dbg);
    gst_message_unref(msg);

    if (err) {
        gchar *combined = g_strdup_printf("%s: %s", err->message, dbg ? dbg : "");
        g_error_free(err);
        g_free(dbg);
        *out_message = combined;
    }
    return 1;
}

typedef struct {
    GstElement *pipeline;
    GstClockTime state_timeout_ns;
    GMutex mutex;
    GCond condition;
    gboolean done;
    gboolean success;
} SEVNullTransition;

static gpointer sev_gst_null_transition_worker(gpointer opaque) {
    SEVNullTransition *transition = (SEVNullTransition *)opaque;
    GstStateChangeReturn requested = gst_element_set_state(
        transition->pipeline,
        GST_STATE_NULL
    );
    gboolean success = FALSE;
    if (requested != GST_STATE_CHANGE_FAILURE) {
        GstState current = GST_STATE_VOID_PENDING;
        GstState pending = GST_STATE_VOID_PENDING;
        GstStateChangeReturn observed = gst_element_get_state(
            transition->pipeline,
            &current,
            &pending,
            transition->state_timeout_ns
        );
        success = observed != GST_STATE_CHANGE_FAILURE &&
                  current == GST_STATE_NULL &&
                  pending == GST_STATE_VOID_PENDING;
    }

    g_mutex_lock(&transition->mutex);
    transition->success = success;
    transition->done = TRUE;
    g_cond_signal(&transition->condition);
    g_mutex_unlock(&transition->mutex);
    return NULL;
}

// Transition a pipeline to NULL and prove that the transition completed
// within timeout_ns. The complete transition runs on a worker because
// gst_element_set_state(NULL) itself may block while joining streaming tasks.
// Callers must retain every pad-probe context and element reference when this
// returns 0; releasing them while that worker or a streaming callback may
// still be active would be a use-after-free. The timed-out worker context is
// intentionally leaked until process exit for the same reason.
static inline int sev_gst_set_null_and_wait(
    GstElement *pipeline,
    guint64 timeout_ns
) {
    if (!pipeline) return 1;
    SEVNullTransition *transition = g_new0(SEVNullTransition, 1);
    transition->pipeline = pipeline;
    transition->state_timeout_ns = (GstClockTime)timeout_ns;
    g_mutex_init(&transition->mutex);
    g_cond_init(&transition->condition);

    GThread *worker = g_thread_new(
        "sev-gst-null",
        sev_gst_null_transition_worker,
        transition
    );
    if (!worker) {
        g_cond_clear(&transition->condition);
        g_mutex_clear(&transition->mutex);
        g_free(transition);
        return 0;
    }

    gint64 timeout_us = (gint64)(timeout_ns / 1000U);
    if (timeout_us < 1) timeout_us = 1;
    gint64 deadline = g_get_monotonic_time() + timeout_us;
    g_mutex_lock(&transition->mutex);
    while (!transition->done &&
           g_cond_wait_until(&transition->condition, &transition->mutex, deadline)) {}
    gboolean completed = transition->done;
    gboolean success = transition->success;
    g_mutex_unlock(&transition->mutex);

    if (!completed) {
        g_thread_unref(worker);
        return 0;
    }
    g_thread_join(worker);
    g_cond_clear(&transition->condition);
    g_mutex_clear(&transition->mutex);
    g_free(transition);
    return success ? 1 : 0;
}

// Get the negotiated caps width/height from a sample.
//
// Returns 1 on success, 0 if caps are missing or malformed.
static inline int sev_gst_get_sample_dimensions(
    GstAppSink *sink,
    int *out_width,
    int *out_height
) {
    *out_width = 0;
    *out_height = 0;

    GstCaps *caps = gst_app_sink_get_caps(sink);
    if (!caps) return 0;
    if (gst_caps_get_size(caps) == 0) {
        gst_caps_unref(caps);
        return 0;
    }

    GstStructure *structure = gst_caps_get_structure(caps, 0);
    int width = 0, height = 0;
    gboolean okw = gst_structure_get_int(structure, "width", &width);
    gboolean okh = gst_structure_get_int(structure, "height", &height);

    gst_caps_unref(caps);

    if (!okw || !okh) return 0;
    *out_width = width;
    *out_height = height;
    return 1;
}

// Set a gboolean property on any GstElement via g_object_set.
//
// Used to toggle valve's "drop" property at runtime without requiring Swift to
// call g_object_set directly (which is a variadic C function Swift cannot call).
// Thread-safe on a PLAYING pipeline — GStreamer's object property machinery
// uses its own locking.
//
// Example: sev_gst_set_bool_property(valve, "drop", 0) to open the valve.
//          sev_gst_set_bool_property(valve, "drop", 1) to close it.
static inline void sev_gst_set_bool_property(
    GstElement *element,
    const gchar *name,
    gboolean value
) {
    g_object_set(G_OBJECT(element), name, value, NULL);
}
