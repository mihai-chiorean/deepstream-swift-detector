package interaction

import (
	"fmt"
	"math"
	"time"
)

// Config contains the conservative v1 decision thresholds. A decision needs
// sustained proximity plus either a covered/uncovered class transition, or a
// shape change accompanied by bike motion, or motion followed by departure.
type Config struct {
	NearGap                 float64
	NearContinuityGap       time.Duration
	MinimumNear             time.Duration
	MinimumNearSamples      int
	MinimumClassSamples     int
	PostProximityWindow     time.Duration
	DepartureHold           time.Duration
	MinimumBaselineSamples  int
	LocalChangeIoU          float64
	LocalChangeAreaFraction float64
	MotionFraction          float64
	StrongMotionFraction    float64
	BentHW                  float64
	DecisionCooldown        time.Duration
}

func DefaultConfig() Config {
	return Config{
		NearGap:                 0.60,
		NearContinuityGap:       2 * time.Second,
		MinimumNear:             2 * time.Second,
		MinimumNearSamples:      3,
		MinimumClassSamples:     2,
		PostProximityWindow:     45 * time.Second,
		DepartureHold:           5 * time.Second,
		MinimumBaselineSamples:  2,
		LocalChangeIoU:          0.60,
		LocalChangeAreaFraction: 0.20,
		MotionFraction:          0.18,
		StrongMotionFraction:    0.40,
		BentHW:                  1.90,
		DecisionCooldown:        5 * time.Minute,
	}
}

type Engine struct {
	cfg Config

	baseline        *Object
	baselineSamples int
	active          bool
	startedAt       time.Time
	lastNearAt      time.Time
	nearRunStarted  time.Time
	lastBikeAt      time.Time
	nearSamples     int
	nearRunSamples  int
	maxNearFor      time.Duration
	temporalOK      bool
	minGap          float64
	minPosture      float64
	minIoU          float64
	maxAreaChange   float64
	maxMove         float64
	classAfter      string
	classCandidate  string
	classSamples    int
	classChanged    bool
	trackLost       bool
	lastDecision    time.Time
}

// Snapshot is the complete process-local interaction state required to resume
// the deterministic v1 engine without losing or inventing an active episode.
// Config is bound by the outer notifier checkpoint and is intentionally not
// duplicated here.
type Snapshot struct {
	Baseline        *Object       `json:"baseline,omitempty"`
	BaselineSamples int           `json:"baseline_samples"`
	Active          bool          `json:"active"`
	StartedAt       time.Time     `json:"started_at,omitempty"`
	LastNearAt      time.Time     `json:"last_near_at,omitempty"`
	NearRunStarted  time.Time     `json:"near_run_started,omitempty"`
	LastBikeAt      time.Time     `json:"last_bike_at,omitempty"`
	NearSamples     int           `json:"near_samples"`
	NearRunSamples  int           `json:"near_run_samples"`
	MaxNearFor      time.Duration `json:"max_near_for_ns"`
	TemporalOK      bool          `json:"temporal_ok"`
	MinGap          float64       `json:"min_gap"`
	MinPosture      float64       `json:"min_posture"`
	MinIoU          float64       `json:"min_iou"`
	MaxAreaChange   float64       `json:"max_area_change"`
	MaxMove         float64       `json:"max_move"`
	ClassAfter      string        `json:"class_after,omitempty"`
	ClassCandidate  string        `json:"class_candidate,omitempty"`
	ClassSamples    int           `json:"class_samples"`
	ClassChanged    bool          `json:"class_changed"`
	TrackLost       bool          `json:"track_lost"`
	LastDecision    time.Time     `json:"last_decision,omitempty"`
}

type BaselineStatus string

const (
	BaselineUnknown    BaselineStatus = "unknown"
	BaselineBaselining BaselineStatus = "baselining"
	BaselineKnown      BaselineStatus = "known"
)

type outcomeBasis uint8

const (
	outcomeNone outcomeBasis = iota
	outcomeClassTransition
	outcomeLocalChangeAndMotion
	outcomeMotionAndDeparture
)

func NewEngine(cfg Config) *Engine {
	if cfg.NearGap <= 0 {
		cfg = DefaultConfig()
	}
	return &Engine{cfg: cfg}
}

// CandidateActive reports whether proximity has opened an undecided episode.
// It is intentionally process-local state, not part of restart persistence.
func (e *Engine) CandidateActive() bool { return e.active }

// BaselineStatus reports the actual interaction engine readiness used to
// admit a person-bike episode. It is unknown until a quiet bike observation
// exists, baselining until enough same-class quiet samples have accumulated,
// and known only when Update would accept that baseline for proximity.
func (e *Engine) BaselineStatus() BaselineStatus {
	if e.baseline == nil {
		return BaselineUnknown
	}
	if e.baselineSamples < e.cfg.MinimumBaselineSamples {
		return BaselineBaselining
	}
	return BaselineKnown
}

func (e *Engine) Reset() {
	lastDecision := e.lastDecision
	cfg := e.cfg
	*e = Engine{cfg: cfg, lastDecision: lastDecision}
}

// StateSnapshot captures an independent copy of the engine state.
func (e *Engine) StateSnapshot() Snapshot {
	return Snapshot{
		Baseline: cloneObject(e.baseline), BaselineSamples: e.baselineSamples,
		Active: e.active, StartedAt: e.startedAt, LastNearAt: e.lastNearAt,
		NearRunStarted: e.nearRunStarted, LastBikeAt: e.lastBikeAt,
		NearSamples: e.nearSamples, NearRunSamples: e.nearRunSamples,
		MaxNearFor: e.maxNearFor, TemporalOK: e.temporalOK, MinGap: e.minGap,
		MinPosture: e.minPosture, MinIoU: e.minIoU,
		MaxAreaChange: e.maxAreaChange, MaxMove: e.maxMove,
		ClassAfter: e.classAfter, ClassCandidate: e.classCandidate,
		ClassSamples: e.classSamples, ClassChanged: e.classChanged,
		TrackLost: e.trackLost, LastDecision: e.lastDecision,
	}
}

// RestoreSnapshot replaces the engine's process-local state after the outer
// checkpoint has verified integrity, freshness, configuration, and ZoneSpec.
func (e *Engine) RestoreSnapshot(snapshot Snapshot) error {
	if snapshot.BaselineSamples < 0 || snapshot.NearSamples < 0 || snapshot.NearRunSamples < 0 || snapshot.ClassSamples < 0 ||
		snapshot.MaxNearFor < 0 || snapshot.MinPosture < 0 || snapshot.MinIoU < 0 || snapshot.MaxAreaChange < 0 || snapshot.MaxMove < 0 ||
		math.IsNaN(snapshot.MinGap) || math.IsNaN(snapshot.MinPosture) || math.IsNaN(snapshot.MinIoU) ||
		math.IsNaN(snapshot.MaxAreaChange) || math.IsNaN(snapshot.MaxMove) {
		return fmt.Errorf("interaction: invalid snapshot counters or numeric state")
	}
	if snapshot.Baseline == nil && snapshot.BaselineSamples != 0 {
		return fmt.Errorf("interaction: baseline samples without baseline")
	}
	if snapshot.Baseline != nil && (snapshot.Baseline.Box.W <= 0 || snapshot.Baseline.Box.H <= 0) {
		return fmt.Errorf("interaction: invalid baseline box")
	}
	if snapshot.Active && (snapshot.Baseline == nil || snapshot.StartedAt.IsZero()) {
		return fmt.Errorf("interaction: active snapshot lacks baseline or start")
	}
	if snapshot.Active && (snapshot.LastNearAt.IsZero() || snapshot.NearRunStarted.IsZero() || snapshot.NearSamples <= 0 || snapshot.NearRunSamples <= 0) {
		return fmt.Errorf("interaction: active snapshot lacks proximity history")
	}
	cfg := e.cfg
	*e = Engine{
		cfg: cfg, baseline: cloneObject(snapshot.Baseline), baselineSamples: snapshot.BaselineSamples,
		active: snapshot.Active, startedAt: snapshot.StartedAt, lastNearAt: snapshot.LastNearAt,
		nearRunStarted: snapshot.NearRunStarted, lastBikeAt: snapshot.LastBikeAt,
		nearSamples: snapshot.NearSamples, nearRunSamples: snapshot.NearRunSamples,
		maxNearFor: snapshot.MaxNearFor, temporalOK: snapshot.TemporalOK,
		minGap: snapshot.MinGap, minPosture: snapshot.MinPosture, minIoU: snapshot.MinIoU,
		maxAreaChange: snapshot.MaxAreaChange, maxMove: snapshot.MaxMove,
		classAfter: snapshot.ClassAfter, classCandidate: snapshot.ClassCandidate,
		classSamples: snapshot.ClassSamples, classChanged: snapshot.ClassChanged,
		trackLost: snapshot.TrackLost, lastDecision: snapshot.LastDecision,
	}
	return nil
}

func cloneObject(in *Object) *Object {
	if in == nil {
		return nil
	}
	out := *in
	return &out
}

func (e *Engine) seedBaseline(bike *Object) {
	if bike == nil || bike.Box.W <= 0 || bike.Box.H <= 0 {
		return
	}
	if e.baseline == nil || e.baseline.Class != bike.Class {
		e.baseline = cloneObject(bike)
		e.baselineSamples = 1
		return
	}
	// Slowly average quiet observations so detector jitter does not become a
	// false movement while still following normal day-to-day framing drift.
	n := math.Min(float64(e.baselineSamples), 20)
	e.baseline.Box.X = (e.baseline.Box.X*n + bike.Box.X) / (n + 1)
	e.baseline.Box.Y = (e.baseline.Box.Y*n + bike.Box.Y) / (n + 1)
	e.baseline.Box.W = (e.baseline.Box.W*n + bike.Box.W) / (n + 1)
	e.baseline.Box.H = (e.baseline.Box.H*n + bike.Box.H) / (n + 1)
	e.baseline.Confidence = bike.Confidence
	e.baselineSamples++
}

// Update consumes one registered observation and returns a decision at most
// once per cooldown window. It is deterministic for a fixed observation trace.
func (e *Engine) Update(o Observation) *EvidenceV1 {
	// A nearby person often occludes the motorcycle detector exactly while
	// handling the tarp. The quiet before-state box may establish proximity in
	// that case; missing bike observations never establish a change or departure
	// by themselves.
	proximityBike := o.Bike
	if proximityBike == nil {
		proximityBike = e.baseline
	}
	near, gap := objectsNear(o.Person, proximityBike, e.cfg.NearGap)
	if !e.active {
		if !near {
			e.seedBaseline(o.Bike)
			return nil
		}
		if e.baseline == nil || e.baselineSamples < e.cfg.MinimumBaselineSamples {
			// The first nearby frame cannot establish both the quiet before-state
			// and interaction evidence. Fail closed until a baseline exists.
			return nil
		}
		e.begin(o.At)
	}

	if near {
		if e.lastNearAt.IsZero() || o.At.Sub(e.lastNearAt) > e.cfg.NearContinuityGap {
			e.nearRunStarted = o.At
			e.nearRunSamples = 0
		}
		e.lastNearAt = o.At
		e.nearSamples++
		e.nearRunSamples++
		nearFor := o.At.Sub(e.nearRunStarted)
		if nearFor > e.maxNearFor {
			e.maxNearFor = nearFor
		}
		if nearFor >= e.cfg.MinimumNear && e.nearRunSamples >= e.cfg.MinimumNearSamples {
			e.temporalOK = true
		}
		if gap < e.minGap {
			e.minGap = gap
		}
	} else if o.Person == nil && !e.lastNearAt.IsZero() {
		e.trackLost = true
	}

	if o.PostureHW > 0 && (e.minPosture == 0 || o.PostureHW < e.minPosture) {
		e.minPosture = o.PostureHW
	}

	if o.Bike != nil {
		e.lastBikeAt = o.At
		e.observeBike(o.Bike)
	}

	if !e.lastNearAt.IsZero() && o.At.Sub(e.lastNearAt) > e.cfg.PostProximityWindow {
		e.finishWithoutDecision(o.Bike)
		return nil
	}

	departed := o.Bike == nil && !e.lastBikeAt.IsZero() && o.At.Sub(e.lastBikeAt) >= e.cfg.DepartureHold && e.maxMove >= e.cfg.MotionFraction
	classChanged := e.classChanged
	localChanged := e.minIoU <= e.cfg.LocalChangeIoU && e.maxAreaChange >= e.cfg.LocalChangeAreaFraction
	motion := e.maxMove >= e.cfg.MotionFraction
	strongMotion := e.maxMove >= e.cfg.StrongMotionFraction
	outcome := outcomeNone
	switch {
	case classChanged:
		outcome = outcomeClassTransition
	case localChanged && strongMotion:
		outcome = outcomeLocalChangeAndMotion
	case departed && motion:
		outcome = outcomeMotionAndDeparture
	}
	if !e.temporalOK || outcome == outcomeNone {
		return nil
	}
	if e.cfg.DecisionCooldown > 0 && !e.lastDecision.IsZero() && o.At.Sub(e.lastDecision) < e.cfg.DecisionCooldown {
		return nil
	}

	e.lastDecision = o.At
	ev := e.evidence(o.At, e.maxNearFor, localChanged || classChanged, motion, departed, outcome)
	// A decision frame is not quiet baseline material: a person can still be
	// touching or occluding the bike. Re-establish the baseline only after the
	// interaction has ended.
	e.finishWithoutDecision(nil)
	return ev
}

func (e *Engine) begin(at time.Time) {
	e.active = true
	e.startedAt = at
	e.minGap = math.Inf(1)
	e.minIoU = 1
	if e.baseline != nil {
		e.classAfter = e.baseline.Class
	}
}

func (e *Engine) observeBike(bike *Object) {
	if e.baseline == nil {
		return
	}
	if bike.Class != e.baseline.Class {
		if bike.Class == e.classCandidate {
			e.classSamples++
		} else {
			e.classCandidate = bike.Class
			e.classSamples = 1
		}
		if e.classSamples >= e.cfg.MinimumClassSamples {
			e.classAfter = bike.Class
			e.classChanged = true
		}
	} else {
		e.classCandidate = ""
		e.classSamples = 0
	}
	currentIoU := iou(e.baseline.Box, bike.Box)
	if currentIoU < e.minIoU {
		e.minIoU = currentIoU
	}
	areaBefore := area(e.baseline.Box)
	if areaBefore > 0 {
		change := math.Abs(area(bike.Box)-areaBefore) / areaBefore
		if change > e.maxAreaChange {
			e.maxAreaChange = change
		}
	}
	diag := math.Hypot(e.baseline.Box.W, e.baseline.Box.H)
	if diag > 0 {
		bx, by := center(e.baseline.Box)
		cx, cy := center(bike.Box)
		move := math.Hypot(cx-bx, cy-by) / diag
		if move > e.maxMove {
			e.maxMove = move
		}
	}
}

func (e *Engine) evidence(at time.Time, nearFor time.Duration, changed, motion, departed bool, outcome outcomeBasis) *EvidenceV1 {
	before, after := "", e.classAfter
	if e.baseline != nil {
		before = e.baseline.Class
	}
	return &EvidenceV1{
		Schema:            SchemaV1,
		Candidate:         CandidatePersonBike,
		CandidateObserved: true,
		Decision:          DecisionInteractionObserved,
		DecisionBasis:     decisionBasis(outcome),
		Episode:           EpisodeEvidence{StartedAt: e.startedAt, DecidedAt: at, DurationSeconds: at.Sub(e.startedAt).Seconds()},
		Proximity:         ProximityEvidence{Observed: true, MinimumNormalizedGap: e.minGap, SampleCount: e.nearSamples},
		Temporal:          TemporalEvidence{MinimumSatisfied: true, NearSeconds: nearFor.Seconds(), PersonTrackLost: e.trackLost},
		LocalChange:       LocalChangeEvidence{Observed: changed, ClassBefore: before, ClassAfter: after, MinimumIoU: e.minIoU, MaximumAreaChange: e.maxAreaChange},
		MotionDeparture:   MotionDepartureEvidence{MotionObserved: motion, Departed: departed, MaximumNormalizedMove: e.maxMove},
		Supporting:        SupportingEvidence{MinimumPostureHW: e.minPosture, BentObserved: e.minPosture > 0 && e.minPosture < e.cfg.BentHW},
		Verifier: VerifierEvidence{
			Schema: VerifierSchemaV1, Status: "pending",
			Effect: "post_alert_annotation_only", OriginalDecisionUnchanged: true,
		},
	}
}

func decisionBasis(outcome outcomeBasis) []string {
	basis := []string{"proximity", "temporal_relation"}
	switch outcome {
	case outcomeClassTransition:
		basis = append(basis, "local_bike_or_cover_change")
	case outcomeLocalChangeAndMotion:
		basis = append(basis, "local_bike_or_cover_change", "bike_motion")
	case outcomeMotionAndDeparture:
		basis = append(basis, "bike_motion", "bike_departure")
	}
	return basis
}

func (e *Engine) finishWithoutDecision(currentBike *Object) {
	lastDecision := e.lastDecision
	cfg := e.cfg
	*e = Engine{cfg: cfg, lastDecision: lastDecision}
	e.seedBaseline(currentBike)
}

func objectsNear(person, bike *Object, threshold float64) (bool, float64) {
	if person == nil || bike == nil || person.Box.W <= 0 || person.Box.H <= 0 || bike.Box.W <= 0 || bike.Box.H <= 0 {
		return false, math.Inf(1)
	}
	dx := math.Max(math.Max(bike.Box.X-(person.Box.X+person.Box.W), person.Box.X-(bike.Box.X+bike.Box.W)), 0)
	dy := math.Max(math.Max(bike.Box.Y-(person.Box.Y+person.Box.H), person.Box.Y-(bike.Box.Y+bike.Box.H)), 0)
	diag := math.Hypot(bike.Box.W, bike.Box.H)
	gap := math.Hypot(dx, dy) / diag
	return gap <= threshold, gap
}

func area(r Rect) float64              { return math.Max(r.W, 0) * math.Max(r.H, 0) }
func center(r Rect) (float64, float64) { return r.X + r.W/2, r.Y + r.H/2 }

func iou(a, b Rect) float64 {
	x1, y1 := math.Max(a.X, b.X), math.Max(a.Y, b.Y)
	x2, y2 := math.Min(a.X+a.W, b.X+b.W), math.Min(a.Y+a.H, b.Y+b.H)
	intersection := math.Max(x2-x1, 0) * math.Max(y2-y1, 0)
	union := area(a) + area(b) - intersection
	if union <= 0 {
		return 0
	}
	return intersection / union
}
