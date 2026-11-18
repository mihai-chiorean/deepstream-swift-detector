// Package interaction implements the versioned, deterministic person-bike
// interaction evidence contract shared by the live notifier and corpus replay.
package interaction

import "time"

const (
	SchemaV1                    = "swift-edge-vision.interaction-evidence/v1"
	VerifierSchemaV1            = "swift-edge-vision.interaction-verifier/v1"
	CandidatePersonBike         = "person_bike_interaction"
	DecisionInteractionObserved = "interaction_observed"
	// LightningCooldown is shared by live alert gating and temporal replay.
	// A global-change frame freezes all spatial inputs for this duration.
	LightningCooldown = 2 * time.Second
)

// Rect is an axis-aligned detector box in one consistent coordinate space.
type Rect struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	W float64 `json:"w"`
	H float64 `json:"h"`
}

// Object is the detector observation needed by the evidence engine.
type Object struct {
	Class      string  `json:"class"`
	Confidence float64 `json:"confidence"`
	Box        Rect    `json:"box"`
}

// Observation is one timestamped, registered scene observation. A nil Person
// or Bike means that class was not observed in the relevant zone on this frame.
type Observation struct {
	At        time.Time
	Person    *Object
	Bike      *Object
	PostureHW float64
}

type EpisodeEvidence struct {
	StartedAt       time.Time `json:"started_at"`
	DecidedAt       time.Time `json:"decided_at"`
	DurationSeconds float64   `json:"duration_seconds"`
}

type ProximityEvidence struct {
	Observed             bool    `json:"observed"`
	MinimumNormalizedGap float64 `json:"minimum_normalized_gap"`
	SampleCount          int     `json:"sample_count"`
}

type TemporalEvidence struct {
	MinimumSatisfied bool    `json:"minimum_satisfied"`
	NearSeconds      float64 `json:"near_seconds"`
	PersonTrackLost  bool    `json:"person_track_lost"`
}

type LocalChangeEvidence struct {
	Observed          bool    `json:"observed"`
	ClassBefore       string  `json:"class_before"`
	ClassAfter        string  `json:"class_after"`
	MinimumIoU        float64 `json:"minimum_iou"`
	MaximumAreaChange float64 `json:"maximum_area_change"`
}

type MotionDepartureEvidence struct {
	MotionObserved        bool    `json:"motion_observed"`
	Departed              bool    `json:"departed"`
	MaximumNormalizedMove float64 `json:"maximum_normalized_move"`
}

// SupportingEvidence is explicitly non-decisive. Posture and track loss are
// retained for review and debugging but can never satisfy the outcome gate.
type SupportingEvidence struct {
	MinimumPostureHW float64 `json:"minimum_posture_h_w"`
	BentObserved     bool    `json:"bent_observed"`
}

// VerifierEvidence is populated as pending on the real-time decision and may
// be amended later by the structured VLM verifier.
type VerifierEvidence struct {
	Schema                    string            `json:"schema"`
	Status                    string            `json:"status"`
	Evidence                  string            `json:"evidence,omitempty"`
	Likelihood                *float64          `json:"likelihood,omitempty"`
	Model                     string            `json:"model,omitempty"`
	Provenance                map[string]string `json:"provenance,omitempty"`
	Effect                    string            `json:"effect"`
	OriginalDecisionUnchanged bool              `json:"original_decision_unchanged"`

	// Verdict-confidence block, present only on results from a verifier that
	// reports it (the Qwen3.5-4B video request). Absent on older records.
	PDirect           *float64  `json:"p_direct,omitempty"`
	Escalated         *bool     `json:"escalated,omitempty"`
	AttemptFrames     []int     `json:"attempt_frames,omitempty"`
	AttemptPDirect    []float64 `json:"attempt_p_direct,omitempty"`
	VerdictConfidence string    `json:"verdict_confidence,omitempty"`
}

// EvidenceV1 is the stable wire payload stored under interaction.evidence.
// Its decision is based only on the explicitly listed observable signals.
type EvidenceV1 struct {
	Schema            string                  `json:"schema"`
	Candidate         string                  `json:"candidate"`
	CandidateObserved bool                    `json:"candidate_observed"`
	Decision          string                  `json:"decision"`
	DecisionBasis     []string                `json:"decision_basis"`
	Episode           EpisodeEvidence         `json:"episode"`
	Proximity         ProximityEvidence       `json:"proximity"`
	Temporal          TemporalEvidence        `json:"temporal"`
	LocalChange       LocalChangeEvidence     `json:"local_bike_or_cover_change"`
	MotionDeparture   MotionDepartureEvidence `json:"motion_or_departure"`
	Supporting        SupportingEvidence      `json:"supporting_only"`
	Verifier          VerifierEvidence        `json:"verifier"`
}
