#pragma once

typedef struct {
    double interval_seconds;
    double last_periodic_seconds;
} SEVSceneSampleCadence;

typedef struct {
    int should_sample;
    int periodic_due;
} SEVSceneSampleDecision;

// Decide whether the current frame should be copied for scene registration.
// Requested samples do not move last_periodic_seconds; a request therefore
// cannot postpone the next normal periodic sample.
SEVSceneSampleDecision sev_scene_sample_decide(
    SEVSceneSampleCadence *cadence,
    double now_seconds,
    int requested
);
