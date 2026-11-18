package temporal

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

type machineConfig struct {
	EMAAlpha         float64 `json:"ema_alpha"`
	EMATimeConstantN int64   `json:"ema_time_constant_ns"`
	EnterThreshold   float64 `json:"enter_threshold"`
	ExitThreshold    float64 `json:"exit_threshold"`
	DwellN           int64   `json:"dwell_ns"`
	RateLimitN       int64   `json:"rate_limit_ns"`
}

type interactionConfig struct {
	NearGap                 float64 `json:"near_gap"`
	NearContinuityGapN      int64   `json:"near_continuity_gap_ns"`
	MinimumNearN            int64   `json:"minimum_near_ns"`
	MinimumNearSamples      int     `json:"minimum_near_samples"`
	MinimumClassSamples     int     `json:"minimum_class_samples"`
	PostProximityWindowN    int64   `json:"post_proximity_window_ns"`
	DepartureHoldN          int64   `json:"departure_hold_ns"`
	MinimumBaselineSamples  int     `json:"minimum_baseline_samples"`
	LocalChangeIoU          float64 `json:"local_change_iou"`
	LocalChangeAreaFraction float64 `json:"local_change_area_fraction"`
	MotionFraction          float64 `json:"motion_fraction"`
	StrongMotionFraction    float64 `json:"strong_motion_fraction"`
	BentHW                  float64 `json:"bent_h_w"`
	DecisionCooldownN       int64   `json:"decision_cooldown_ns"`
}

type productionConfig struct {
	Bike              machineConfig     `json:"bike"`
	Interaction       interactionConfig `json:"interaction"`
	LightningCooldown int64             `json:"lightning_cooldown_ns"`
	Person            machineConfig     `json:"person"`
	Runtime           runtimeConfig     `json:"runtime"`
}

type runtimeConfig struct {
	ConfidenceMin               float64 `json:"confidence_min"`
	FeedDownAfterN              int64   `json:"feed_down_after_ns"`
	CheckpointEveryN            int64   `json:"checkpoint_interval_ns"`
	CheckpointMaxAgeN           int64   `json:"checkpoint_max_age_ns"`
	MotorcycleObservationMode   string  `json:"motorcycle_observation_mode,omitempty"`
	BikeAbsencePolicy           string  `json:"bike_absence_policy,omitempty"`
	ObservationClassifierSHA256 string  `json:"observation_classifier_sha256,omitempty"`
}

type RuntimeSemantics struct {
	ConfidenceMin               float64
	FeedDownAfter               time.Duration
	CheckpointInterval          time.Duration
	CheckpointMaxAge            time.Duration
	MotorcycleObservationMode   string
	BikeAbsencePolicy           string
	ObservationClassifierSHA256 string
}

func DefaultRuntimeSemantics() RuntimeSemantics {
	return RuntimeSemantics{
		// The detector owns per-class confidence admission. A zero notifier
		// floor preserves every non-negative detection that survived inference.
		ConfidenceMin: 0.0, FeedDownAfter: 30 * time.Second,
		CheckpointInterval: 500 * time.Millisecond, CheckpointMaxAge: 15 * time.Second,
	}
}

// ProductionConfigSHA256 binds traces to the exact shared production
// presence thresholds and interaction-engine defaults used by this binary.
func ProductionConfigSHA256() string {
	return ProductionConfigSHA256For(DefaultRuntimeSemantics())
}

// ProductionConfigSHA256For also binds effective runtime inputs that change
// temporal state or restart admission.
func ProductionConfigSHA256For(runtime RuntimeSemantics) string {
	bike, person, inter := presence.BikeConfig(), presence.PersonConfig(), interaction.DefaultConfig()
	payload, err := json.Marshal(productionConfig{
		Bike: machineConfig{
			EMAAlpha: bike.EMAAlpha, EMATimeConstantN: int64(bike.EMATimeConstant),
			EnterThreshold: bike.EnterThreshold, ExitThreshold: bike.ExitThreshold,
			DwellN: int64(bike.DwellBeforeGone), RateLimitN: int64(bike.RateLimit),
		},
		Person: machineConfig{
			EMAAlpha: person.EMAAlpha, EMATimeConstantN: int64(person.EMATimeConstant),
			EnterThreshold: person.EnterThreshold, ExitThreshold: person.ExitThreshold,
			DwellN: int64(person.DwellBeforeGone), RateLimitN: int64(person.RateLimit),
		},
		Interaction: interactionConfig{
			NearGap: inter.NearGap, NearContinuityGapN: int64(inter.NearContinuityGap),
			MinimumNearN: int64(inter.MinimumNear), MinimumNearSamples: inter.MinimumNearSamples,
			MinimumClassSamples: inter.MinimumClassSamples, PostProximityWindowN: int64(inter.PostProximityWindow),
			DepartureHoldN: int64(inter.DepartureHold), MinimumBaselineSamples: inter.MinimumBaselineSamples,
			LocalChangeIoU: inter.LocalChangeIoU, LocalChangeAreaFraction: inter.LocalChangeAreaFraction,
			MotionFraction: inter.MotionFraction, StrongMotionFraction: inter.StrongMotionFraction,
			BentHW: inter.BentHW, DecisionCooldownN: int64(inter.DecisionCooldown),
		},
		LightningCooldown: int64(interaction.LightningCooldown),
		Runtime: runtimeConfig{
			ConfidenceMin: runtime.ConfidenceMin, FeedDownAfterN: int64(runtime.FeedDownAfter),
			CheckpointEveryN: int64(runtime.CheckpointInterval), CheckpointMaxAgeN: int64(runtime.CheckpointMaxAge),
			MotorcycleObservationMode:   runtime.MotorcycleObservationMode,
			BikeAbsencePolicy:           runtime.BikeAbsencePolicy,
			ObservationClassifierSHA256: runtime.ObservationClassifierSHA256,
		},
	})
	if err != nil {
		panic(err)
	}
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:])
}
