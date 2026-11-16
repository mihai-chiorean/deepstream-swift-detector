// sev_motion_diff.c
// EWMA background subtraction + connected-component blob detection.
// Called from the GStreamer streaming thread via the appsink new-sample callback.
//
// Frame contract:
//   Resolution: 320×180 NV12 (enforced by capsfilter in pipeline string).
//   Memory: system memory only (nvbuf-memory-type=0 on nvvideoconvert).
//   Luma plane: first W*H = 57 600 bytes of the mapped buffer (NV12 layout).
//
// Algorithm: EWMA background subtraction on the luma plane.
//   mean[i] = (1-α) * mean[i] + α * curr[i]    (per-pixel float, static array)
//   diff[i] = |curr[i] - mean[i]|
//   foreground mask: diff[i] > MOTION_LUMA_THRESHOLD
//   Connected components: two-pass union-find on the binary mask (4-connectivity).
//   Emit SEVMotionEvent for the largest component if area >= MOTION_MIN_BLOB_AREA.
//
// Performance note: target < 2 ms per 320×180 frame on Jetson Orin Nano CPU
//   (unmeasured v1; benchmark required before tuning).
//   EWMA + diff + threshold: ~4 ops/pixel × 57 600 = ~230 K ops.
//   Union-find labelling: ~2–3 passes ≈ 345 K comparisons.
//   No heap allocations per frame. All state in static arrays.
//
// Threading: the callback runs on a single GStreamer streaming thread per
//   appsink. Static state is safe for one-camera setups. Do not add a second
//   camera without making this state per-context.
//
// No NEON intrinsics in v1; measure first.

#include "sev_motion_diff.h"
#include "scene_sample_cadence.h"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>

#include <stdlib.h>
#include <stdio.h>    // fprintf for diagnostic instrumentation
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <limits.h>   // INT32_MAX
#include <stdatomic.h>

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

#define MOTION_W        320
#define MOTION_H        180
#define MOTION_PIXELS   (MOTION_W * MOTION_H)   /* 57 600 */

// Source-frame dimensions for rescaling bbox (1920×1080 default).
// These match a typical 1080p RTSP camera stream.
#define SRC_W           1920.0f
#define SRC_H           1080.0f

// Scale factors: source / tap
#define SCALE_X         (SRC_W / (float)MOTION_W)
#define SCALE_Y         (SRC_H / (float)MOTION_H)

// ---------------------------------------------------------------------------
// Static EWMA state (initialised lazily on first frame)
// ---------------------------------------------------------------------------

// 57 600 floats = 225 KB.  Static allocation; zero-initialised at process start.
static float   s_mean[MOTION_PIXELS];
static uint8_t s_fg[MOTION_PIXELS];    // binary foreground mask (0/1)
static int32_t s_label[MOTION_PIXELS]; // per-pixel label assignment (1..n_labels-1; 0 = background)

// Initialised flag: set to 1 after first frame seeds s_mean.
static int s_initialised = 0;

// Last seen dimensions for defensive reset on resolution change.
static int s_last_w = 0;
static int s_last_h = 0;

// Runtime config: read from env at first callback, then cached.
static float   s_alpha     = 0.05f;
static int32_t s_threshold = 20;
static int32_t s_min_area  = 500;
static float   s_rate_cap  = 5.0f;
static int     s_config_loaded = 0;

// Rate limiting.
static double s_last_event_sec = 0.0;
static SEVSceneSampleCadence s_scene_sample_cadence = {
    .interval_seconds = 300.0,
    .last_periodic_seconds = 0.0,
};
static SEVSceneSampleCadence s_image_quality_sample_cadence = {
    .interval_seconds = 15.0,
    .last_periodic_seconds = 0.0,
};
// Set by Swift after an ambiguous/suspect registration result. The streaming
// thread consumes it on the next frame. Atomic exchange coalesces duplicate
// requests without changing the normal periodic interval.
static atomic_int s_scene_sample_requested = 0;

void sev_scene_luma_request_sample(void) {
    atomic_store_explicit(&s_scene_sample_requested, 1, memory_order_release);
}

// ---------------------------------------------------------------------------
// Config loader (called once, on the streaming thread)
// ---------------------------------------------------------------------------

static void load_config_once(void) {
    if (s_config_loaded) return;
    s_config_loaded = 1;

    const char *alpha_str = getenv("MOTION_EWMA_ALPHA");
    if (alpha_str) {
        float v = strtof(alpha_str, NULL);
        if (v > 0.0f && v < 1.0f) s_alpha = v;
    }

    const char *thresh_str = getenv("MOTION_LUMA_THRESHOLD");
    if (thresh_str) {
        long v = strtol(thresh_str, NULL, 10);
        if (v > 0 && v < 256) s_threshold = (int32_t)v;
    }

    const char *area_str = getenv("MOTION_MIN_BLOB_AREA");
    if (area_str) {
        long v = strtol(area_str, NULL, 10);
        // Guard overflow: long may be 64-bit; cap to INT32_MAX.
        if (v > 0 && v <= INT32_MAX) s_min_area = (int32_t)v;
    }

    const char *rate_str = getenv("MOTION_MAX_EVENTS_PER_SECOND");
    if (rate_str) {
        float v = strtof(rate_str, NULL);
        if (v > 0.0f) s_rate_cap = v;
    }

    const char *scene_interval_str = getenv("SCENE_VALIDITY_INTERVAL_SECONDS");
    if (scene_interval_str) {
        double v = strtod(scene_interval_str, NULL);
        if (v >= 1.0) s_scene_sample_cadence.interval_seconds = v;
    }

    const char *quality_interval_str = getenv("IMAGE_QUALITY_INTERVAL_SECONDS");
    if (quality_interval_str) {
        double v = strtod(quality_interval_str, NULL);
        if (v >= 1.0) s_image_quality_sample_cadence.interval_seconds = v;
    }
}

// ---------------------------------------------------------------------------
// Union-find helpers (path-compressed, iterative)
//
// IMPORTANT: union-find operates on LABEL ids, not pixel indices. The label
// space (1..MAX_LABELS-1) is disjoint from the pixel-index space, so a
// SEPARATE parent table is required. The original implementation reused
// s_label[] for both, which produced garbage roots whenever label IDs and
// pixel indices collided — the symptom was every component coming back
// with area=0 in pass 2 (uf_find returned a "root" that was actually
// some unrelated pixel's label, and the area-accumulation step indexed
// into the wrong slot).
// ---------------------------------------------------------------------------

#define MAX_LABELS  (MOTION_PIXELS / 4 + 1)

static int32_t s_parent[MAX_LABELS];   // union-find parent table per LABEL

static int32_t uf_find(int32_t i) {
    int32_t root = i;
    while (s_parent[root] != root) root = s_parent[root];
    while (s_parent[i] != root) {
        int32_t next = s_parent[i];
        s_parent[i] = root;
        i = next;
    }
    return root;
}

static void uf_union(int32_t a, int32_t b) {
    a = uf_find(a);
    b = uf_find(b);
    if (a != b) s_parent[a] = b;
}

// ---------------------------------------------------------------------------
// EWMA update + foreground mask
// ---------------------------------------------------------------------------

static void ewma_update(const uint8_t *luma, float alpha, int32_t threshold) {
    float one_minus_alpha = 1.0f - alpha;
    for (int i = 0; i < MOTION_PIXELS; i++) {
        float cur = (float)luma[i];
        float bg  = s_mean[i];
        s_mean[i] = one_minus_alpha * bg + alpha * cur;
        float diff = cur - bg;
        if (diff < 0.0f) diff = -diff;
        s_fg[i] = (diff > (float)threshold) ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// Connected-component labelling (two-pass, 4-connectivity)
//
// Returns: next_label (1 + number of distinct provisional components).
// Fills s_label[i] with root label for each foreground pixel.
//
// MAX_LABELS: worst case for 4-connectivity is a checkerboard, which can
// produce MOTION_PIXELS/2 labels. We cap at MOTION_PIXELS/4 + 1 because
// realistic scenes rarely exceed a few thousand components; overflow pixels
// are merged into the last slot rather than crashing. This produces a bogus
// inflated component for degenerate checkerboard input — acceptable since
// real video never looks like a checkerboard at 320×180.
// ---------------------------------------------------------------------------

// MAX_LABELS defined above with s_parent.

// Global static stats arrays (would be ~1.4 MB on the stack — use static).
static int32_t s_comp_area[MAX_LABELS];
static int32_t s_comp_min_x[MAX_LABELS];
static int32_t s_comp_min_y[MAX_LABELS];
static int32_t s_comp_max_x[MAX_LABELS];
static int32_t s_comp_max_y[MAX_LABELS];
static uint8_t s_comp_peak[MAX_LABELS];

static int32_t two_pass_label(const uint8_t *luma, int32_t threshold) {
    (void)threshold; // used by ewma_update; kept here for context only
    int32_t next_label = 1; // 0 = background
    s_parent[0] = 0;        // background is its own root (never used as foreground)

    for (int y = 0; y < MOTION_H; y++) {
        for (int x = 0; x < MOTION_W; x++) {
            int i = y * MOTION_W + x;
            if (!s_fg[i]) {
                s_label[i] = 0;
                continue;
            }

            int32_t left  = (x > 0 && s_fg[i - 1])       ? s_label[i - 1]       : 0;
            int32_t above = (y > 0 && s_fg[i - MOTION_W]) ? s_label[i - MOTION_W] : 0;

            if (left == 0 && above == 0) {
                if (next_label < MAX_LABELS) {
                    s_label[i] = next_label;
                    s_parent[next_label] = next_label;  // self-parent: new singleton
                    next_label++;
                } else {
                    // Overflow: merge into last slot. Bogus for checkerboard;
                    // never happens on real video at 320×180.
                    s_label[i] = MAX_LABELS - 1;
                }
            } else if (left != 0 && above == 0) {
                s_label[i] = left;
            } else if (left == 0 && above != 0) {
                s_label[i] = above;
            } else {
                uf_union(left, above);
                s_label[i] = uf_find(left);
            }
        }
    }

    // Initialise per-component stat arrays.
    for (int l = 0; l < next_label; l++) {
        s_comp_area[l]  = 0;
        s_comp_min_x[l] = MOTION_W;
        s_comp_min_y[l] = MOTION_H;
        s_comp_max_x[l] = -1;
        s_comp_max_y[l] = -1;
        s_comp_peak[l]  = 0;
    }

    // Pass 2: accumulate per-component stats.
    for (int y = 0; y < MOTION_H; y++) {
        for (int x = 0; x < MOTION_W; x++) {
            int i = y * MOTION_W + x;
            if (!s_fg[i]) continue;

            int32_t root = uf_find(s_label[i]);
            s_label[i] = root;

            if (root >= next_label) continue; // defensive bounds

            s_comp_area[root]++;
            if (x < s_comp_min_x[root]) s_comp_min_x[root] = x;
            if (y < s_comp_min_y[root]) s_comp_min_y[root] = y;
            if (x > s_comp_max_x[root]) s_comp_max_x[root] = x;
            if (y > s_comp_max_y[root]) s_comp_max_y[root] = y;

            float diff = (float)luma[i] - s_mean[i];
            if (diff < 0.0f) diff = -diff;
            uint8_t d8 = (diff > 255.0f) ? 255 : (uint8_t)diff;
            if (d8 > s_comp_peak[root]) s_comp_peak[root] = d8;
        }
    }

    return next_label;
}

// ---------------------------------------------------------------------------
// new-sample callback
// ---------------------------------------------------------------------------

static GstFlowReturn motion_new_sample(GstAppSink *sink, gpointer user_data) {
    load_config_once();

    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_OK;

    GstBuffer *buf = gst_sample_get_buffer(sample);
    if (!buf) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_READ)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // Validate: NV12 320×180 = 57 600 luma + 28 800 chroma = 86 400 bytes.
    if (map.size < (gsize)MOTION_PIXELS) {
        gst_buffer_unmap(buf, &map);
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // Liveness belongs to decoded frames, not semantic motion events. A quiet
    // scene legitimately produces no event after MOTION_MIN_BLOB_AREA, but the
    // branch is still healthy and must keep its watchdog alive.
    sev_motion_frame_entry(user_data);

    // Check caps for dimension change (defensive — pipeline string is fixed).
    GstCaps *caps = gst_sample_get_caps(sample);
    if (caps) {
        GstStructure *st = gst_caps_get_structure(caps, 0);
        int w = 0, h = 0;
        gst_structure_get_int(st, "width",  &w);
        gst_structure_get_int(st, "height", &h);
        if ((w > 0 && w != s_last_w) || (h > 0 && h != s_last_h)) {
            memset(s_mean, 0, sizeof(s_mean));
            s_initialised = 0;
            s_last_w = w;
            s_last_h = h;
        }
    }

    const uint8_t *luma = map.data; // NV12 luma plane: offset 0

    // Two clock domains, deliberately:
    //   t_sec (CLOCK_MONOTONIC)  — scene-sample cadence and the event rate cap.
    //     Scene registration samples are emitted even when there is no motion
    //     blob; camera validity must not depend on activity, and cadence must
    //     not jump with NTP steps.
    //   t_wall_sec (CLOCK_REALTIME) — the emitted SEVMotionEvent timestamp.
    //     TriggerEngine correlates motion events against detection stamps
    //     taken with CLOCK_REALTIME; stamping the event with monotonic time
    //     put it ~55 years away from every detection and silently disabled
    //     motion-YOLO correlation.
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    double t_sec = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    struct timespec ts_wall;
    clock_gettime(CLOCK_REALTIME, &ts_wall);
    double t_wall_sec = (double)ts_wall.tv_sec + (double)ts_wall.tv_nsec * 1e-9;

    int scene_sample_requested = atomic_exchange_explicit(
        &s_scene_sample_requested, 0, memory_order_acq_rel
    );
    SEVSceneSampleDecision scene_sample = sev_scene_sample_decide(
        &s_scene_sample_cadence, t_sec, scene_sample_requested
    );
    SEVSceneSampleDecision image_quality_sample = sev_scene_sample_decide(
        &s_image_quality_sample_cadence, t_sec, 0
    );

    // Seed EWMA from the first frame; no event on seed frame.
    if (!s_initialised) {
        for (int i = 0; i < MOTION_PIXELS; i++) {
            s_mean[i] = (float)luma[i];
        }
        memset(s_fg, 0, sizeof(s_fg));
        s_initialised = 1;
        if (scene_sample.should_sample) {
            sev_scene_luma_entry(
                luma, MOTION_W, MOTION_H, t_sec, 0, MOTION_PIXELS, user_data
            );
        }
        if (image_quality_sample.should_sample) {
            sev_image_quality_luma_entry(
                luma, MOTION_W, MOTION_H, t_sec, 0, MOTION_PIXELS,
                s_fg, MOTION_PIXELS, user_data
            );
        }
        gst_buffer_unmap(buf, &map);
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // EWMA update + foreground mask.
    ewma_update(luma, s_alpha, s_threshold);

    int sampled_fg_count = 0;
    if (scene_sample.should_sample || image_quality_sample.should_sample) {
        for (int i = 0; i < MOTION_PIXELS; i++) {
            sampled_fg_count += (int)s_fg[i];
        }
    }
    if (scene_sample.should_sample) {
        sev_scene_luma_entry(
            luma, MOTION_W, MOTION_H, t_sec, sampled_fg_count, MOTION_PIXELS, user_data
        );
    }
    if (image_quality_sample.should_sample) {
        sev_image_quality_luma_entry(
            luma, MOTION_W, MOTION_H, t_sec, sampled_fg_count, MOTION_PIXELS,
            s_fg, MOTION_PIXELS, user_data
        );
    }

    // Connected-component labelling.
    int32_t n_labels = two_pass_label(luma, s_threshold);

    // Find the largest component (skip label 0 = background).
    int32_t best_label = -1;
    int32_t best_area  = 0;
    for (int32_t l = 1; l < n_labels; l++) {
        if (s_comp_area[l] > best_area) {
            best_area  = s_comp_area[l];
            best_label = l;
        }
    }

    // Diagnostic: print per-frame stats every ~1 second (30 frames @ 30 fps).
    // Tells us if the EWMA is producing foreground at all, and how big the
    // largest component is in tap-space pixels. Strip once motion-diff is
    // tuned and trusted.
    static int s_diag_frame = 0;
    s_diag_frame++;
    if (s_diag_frame % 30 == 0) {
        int diagnostic_fg_count = 0;
        int max_diff = 0;
        for (int i = 0; i < MOTION_PIXELS; i++) {
            diagnostic_fg_count += (int)s_fg[i];
            int d = (int)((float)luma[i] - s_mean[i]);
            if (d < 0) d = -d;
            if (d > max_diff) max_diff = d;
        }
        fprintf(stderr,
                "[motion-diff] frame=%d fg=%d/%d max_diff=%d threshold=%d "
                "n_labels=%d best_area_tap=%d (src=%d) min_area=%d alpha=%.3f\n",
                s_diag_frame, diagnostic_fg_count, MOTION_PIXELS, max_diff, s_threshold,
                n_labels, best_area,
                (int)((float)best_area * SCALE_X * SCALE_Y), s_min_area, s_alpha);
        fflush(stderr);
    }

    gst_buffer_unmap(buf, &map);
    gst_sample_unref(sample);
    // buf is owned by sample; sample is unreffed above. Do not touch buf after this.

    // Area gate: scale tap-space area to source-frame pixels.
    float src_area = (float)best_area * SCALE_X * SCALE_Y;
    if (best_label < 0 || (int32_t)src_area < s_min_area) {
        return GST_FLOW_OK;
    }

    // Rate cap.
    if (s_rate_cap > 0.0f) {
        double min_interval = 1.0 / (double)s_rate_cap;
        if ((t_sec - s_last_event_sec) < min_interval) {
            return GST_FLOW_OK;
        }
    }
    s_last_event_sec = t_sec;

    // Build event; rescale bbox from tap coords to source-frame coords.
    int32_t min_x = s_comp_min_x[best_label];
    int32_t min_y = s_comp_min_y[best_label];
    int32_t max_x = s_comp_max_x[best_label];
    int32_t max_y = s_comp_max_y[best_label];

    int event_fg_count = sampled_fg_count;
    if (!scene_sample.should_sample && !image_quality_sample.should_sample) {
        for (int i = 0; i < MOTION_PIXELS; i++) {
            event_fg_count += (int)s_fg[i];
        }
    }

    SEVMotionEvent ev;
    ev.t_sec          = t_wall_sec;
    ev.bbox_x         = (float)min_x * SCALE_X;
    ev.bbox_y         = (float)min_y * SCALE_Y;
    ev.bbox_w         = (float)(max_x - min_x + 1) * SCALE_X;
    ev.bbox_h         = (float)(max_y - min_y + 1) * SCALE_Y;
    ev.area_px        = (int32_t)src_area;
    ev.peak_intensity = s_comp_peak[best_label];
    ev.fg_count       = (int32_t)event_fg_count;
    ev.total_pixels   = MOTION_PIXELS;

    // Call Swift entry point. Pass by pointer for unambiguous ABI alignment.
    sev_motion_appsink_entry(&ev, user_data);

    return GST_FLOW_OK;
}

// ---------------------------------------------------------------------------
// sev_motion_diff_install_callback
//
// Must be called before gst_element_set_state(PLAYING). The GDestroyNotify
// is NULL because userData lifetime is controlled by the Swift caller via
// Unmanaged.passRetained / release in teardownPipeline(). The pipeline is
// transitioned to GST_STATE_NULL (which drains the streaming thread) before
// the Swift caller releases the userData pointer.
// ---------------------------------------------------------------------------

void sev_motion_diff_install_callback(GstElement *appsink, void *userData) {
    if (!appsink || !userData) return;

    GstAppSink *app_sink = GST_APP_SINK(appsink);

    GstAppSinkCallbacks cbs = {
        .eos         = NULL,
        .new_preroll = NULL,
        .new_sample  = motion_new_sample,
    };

    gst_app_sink_set_callbacks(app_sink, &cbs, userData, NULL);
}
