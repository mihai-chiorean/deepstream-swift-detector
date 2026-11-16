#include "scene_sample_cadence.h"

SEVSceneSampleDecision sev_scene_sample_decide(
    SEVSceneSampleCadence *cadence,
    double now_seconds,
    int requested
) {
    int periodic_due = cadence->last_periodic_seconds == 0.0
        || (now_seconds - cadence->last_periodic_seconds) >= cadence->interval_seconds;
    if (periodic_due) {
        cadence->last_periodic_seconds = now_seconds;
    }
    SEVSceneSampleDecision decision = {
        .should_sample = requested || periodic_due,
        .periodic_due = periodic_due,
    };
    return decision;
}
