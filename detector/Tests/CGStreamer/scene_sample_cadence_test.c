#include "scene_sample_cadence.h"

#include <stdio.h>

static int require(int condition, const char *message) {
    if (condition) return 0;
    fprintf(stderr, "scene cadence test failed: %s\n", message);
    return 1;
}

int main(void) {
    SEVSceneSampleCadence cadence = {
        .interval_seconds = 300.0,
        .last_periodic_seconds = 0.0,
    };

    SEVSceneSampleDecision first =
        sev_scene_sample_decide(&cadence, 100.0, 0);
    if (require(first.should_sample && first.periodic_due, "first frame is periodic")) return 1;
    if (require(cadence.last_periodic_seconds == 100.0, "first periodic timestamp recorded")) return 1;

    SEVSceneSampleDecision requested =
        sev_scene_sample_decide(&cadence, 200.0, 1);
    if (require(requested.should_sample && !requested.periodic_due, "request samples before cadence")) return 1;
    if (require(cadence.last_periodic_seconds == 100.0, "request preserves periodic timestamp")) return 1;

    SEVSceneSampleDecision early =
        sev_scene_sample_decide(&cadence, 399.0, 0);
    if (require(!early.should_sample && !early.periodic_due, "normal sample remains not due")) return 1;

    SEVSceneSampleDecision due =
        sev_scene_sample_decide(&cadence, 400.0, 0);
    if (require(due.should_sample && due.periodic_due, "normal cadence remains due at original deadline")) return 1;
    if (require(cadence.last_periodic_seconds == 400.0, "periodic sample advances timestamp")) return 1;

    return 0;
}
