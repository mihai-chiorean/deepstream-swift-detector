// Package observation classifies raw detector/tracker evidence into a bounded
// motorcycle-presence observation. It is deliberately independent of network,
// persistence, and dwellfsm so live and replay callers use the same decision
// path.
package observation

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"sort"
)

// Validity is the only semantic distinction handed to dwellfsm. Reason is
// diagnostic and must never change temporal behavior.
type Validity uint8

const (
	Known Validity = iota
	Unknown
)

func (v Validity) String() string {
	if v == Known {
		return "known"
	}
	return "unknown"
}

// Reason is a closed, low-cardinality diagnostic vocabulary.
type Reason uint8

const (
	ReasonVisible Reason = iota
	ReasonVisibleLowConfidence
	ReasonTrackerPrediction
	ReasonClearDeparture
	ReasonClearAbsent
	ReasonOccluded
	ReasonUnobservable
	ReasonMetadataMissing
	ReasonInferenceSkipped
	ReasonDiscontinuity
	ReasonMalformed
	reasonCount
)

// ReasonCount lets fixed-cardinality metrics allocate without duplicating the
// vocabulary size. Adding a reason is therefore a deliberate schema change.
const ReasonCount = int(reasonCount)

var reasonNames = [...]string{
	"visible",
	"visible_low_confidence",
	"tracker_prediction",
	"clear_departure",
	"clear_absent",
	"occluded",
	"unobservable",
	"metadata_missing",
	"inference_skipped",
	"discontinuity",
	"malformed",
}

func (r Reason) String() string {
	if r >= reasonCount {
		return "malformed"
	}
	return reasonNames[r]
}

func (r Reason) Validity() Validity {
	switch r {
	case ReasonVisible, ReasonVisibleLowConfidence, ReasonTrackerPrediction, ReasonClearDeparture, ReasonClearAbsent:
		return Known
	default:
		return Unknown
	}
}

func Reasons() []Reason {
	reasons := make([]Reason, reasonCount)
	for i := range reasons {
		reasons[i] = Reason(i)
	}
	return reasons
}

type Decision struct {
	Validity  Validity
	Indicator float64
	Reason    Reason
	// TrustReset is true only when this observation invalidated previously
	// trusted motorcycle identity/geometry. It is diagnostic: dwellfsm still
	// receives only Validity and Indicator.
	TrustReset bool
}

type BBox struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	W float64 `json:"w"`
	H float64 `json:"h"`
}

func (b BBox) valid() bool {
	return finite(b.X) && finite(b.Y) && finite(b.W) && finite(b.H) && b.W > 0 && b.H > 0
}

type Object struct {
	TrackID            string
	ClassID            int
	DetectorConfidence float64
	TrackerConfidence  float64
	DetectedThisFrame  bool
	TrackerBBox        BBox
	DetectorBBox       *BBox
}

type ShadowTrack struct {
	TrackID                   string
	ClassID                   int
	State                     string
	RawState                  int32
	TrackerConfidence         float64
	ConsecutiveInactiveFrames uint32
	BBox                      BBox
}

type Frame struct {
	FrameNum          int64
	PTSNS             int64
	InferenceRan      *bool
	MetadataAvailable bool
	MetadataMalformed bool
	Objects           []Object
	ShadowAvailable   bool
	ShadowTracks      []ShadowTrack
	Zone              [][2]float64
}

// Config contains provisional classifier tuning. These values are not a
// production-policy decision; promotion remains gated on labelled replay.
type Config struct {
	BikeClasses                map[int]struct{}
	OccluderClasses            map[int]struct{}
	LowConfidenceBoundary      float64
	MinTrackerConfidence       float64
	MinDetectorTrackerBBoxIoU  float64
	MinOccluderIntersection    float64
	MaxTrackerPredictionFrames int64
	ClearViewFrames            int
}

func DefaultConfig() Config {
	return Config{
		BikeClasses:                classSet(0, 1),
		OccluderClasses:            classSet(3, 4, 5, 7, 8),
		LowConfidenceBoundary:      0.30,
		MinTrackerConfidence:       0.40,
		MinDetectorTrackerBBoxIoU:  0.50,
		MinOccluderIntersection:    0.15,
		MaxTrackerPredictionFrames: 10,
		// Calibrated two seconds at the production 20 FPS contract over
		// the false-occlusion incident, two full-tail departures, and the
		// uncover/pedestrian negative. Shadow expiry alone remains insufficient:
		// every frame in this window must also be inference-complete,
		// metadata-complete, and free of the trusted shadow and an occluder.
		ClearViewFrames: 40,
	}
}

// ConfigSHA256 returns a stable provenance digest for every classifier input
// that can change a Known/Unknown decision. Maps are sorted before encoding so
// the digest is independent of Go map iteration order.
func ConfigSHA256(cfg Config) string {
	type digestConfig struct {
		Schema                     string  `json:"schema"`
		BikeClasses                []int   `json:"bike_classes"`
		OccluderClasses            []int   `json:"occluder_classes"`
		LowConfidenceBoundary      float64 `json:"low_confidence_boundary"`
		MinTrackerConfidence       float64 `json:"min_tracker_confidence"`
		MinDetectorTrackerBBoxIoU  float64 `json:"min_detector_tracker_bbox_iou"`
		MinOccluderIntersection    float64 `json:"min_occluder_intersection"`
		MaxTrackerPredictionFrames int64   `json:"max_tracker_prediction_frames"`
		ClearViewFrames            int     `json:"clear_view_frames"`
	}
	payload, err := json.Marshal(digestConfig{
		Schema:                     "swift-edge-vision.motorcycle-observation-classifier/v1",
		BikeClasses:                sortedClasses(cfg.BikeClasses),
		OccluderClasses:            sortedClasses(cfg.OccluderClasses),
		LowConfidenceBoundary:      cfg.LowConfidenceBoundary,
		MinTrackerConfidence:       cfg.MinTrackerConfidence,
		MinDetectorTrackerBBoxIoU:  cfg.MinDetectorTrackerBBoxIoU,
		MinOccluderIntersection:    cfg.MinOccluderIntersection,
		MaxTrackerPredictionFrames: cfg.MaxTrackerPredictionFrames,
		ClearViewFrames:            cfg.ClearViewFrames,
	})
	if err != nil {
		panic(err)
	}
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:])
}

func sortedClasses(classes map[int]struct{}) []int {
	result := make([]int, 0, len(classes))
	for classID := range classes {
		result = append(result, classID)
	}
	sort.Ints(result)
	return result
}

func classSet(values ...int) map[int]struct{} {
	result := make(map[int]struct{}, len(values))
	for _, value := range values {
		result[value] = struct{}{}
	}
	return result
}

type Classifier struct {
	cfg Config

	haveSequence bool
	lastFrame    int64
	lastPTSNS    int64

	haveTrusted        bool
	trustedTrackID     string
	trustedBBox        BBox
	trustedIndicator   float64
	trustedFrame       int64
	clearViewFrames    int
	trustedSeenInZone  bool
	departureConfirmed bool
}

func NewClassifier(cfg Config) *Classifier {
	if len(cfg.BikeClasses) == 0 {
		cfg.BikeClasses = classSet(0, 1)
	}
	if len(cfg.OccluderClasses) == 0 {
		cfg.OccluderClasses = classSet(3, 4, 5, 7, 8)
	}
	if !finite(cfg.LowConfidenceBoundary) || cfg.LowConfidenceBoundary < 0 || cfg.LowConfidenceBoundary > 1 {
		cfg.LowConfidenceBoundary = 0.30
	}
	if !finite(cfg.MinTrackerConfidence) || cfg.MinTrackerConfidence < 0 || cfg.MinTrackerConfidence > 1 {
		cfg.MinTrackerConfidence = 0.40
	}
	if !finite(cfg.MinDetectorTrackerBBoxIoU) || cfg.MinDetectorTrackerBBoxIoU < 0 || cfg.MinDetectorTrackerBBoxIoU > 1 {
		cfg.MinDetectorTrackerBBoxIoU = 0.50
	}
	if !finite(cfg.MinOccluderIntersection) || cfg.MinOccluderIntersection < 0 || cfg.MinOccluderIntersection > 1 {
		cfg.MinOccluderIntersection = 0.15
	}
	if cfg.MaxTrackerPredictionFrames < 0 {
		cfg.MaxTrackerPredictionFrames = 0
	}
	if cfg.ClearViewFrames < 0 {
		cfg.ClearViewFrames = 0
	}
	return &Classifier{cfg: cfg}
}

func (c *Classifier) Reset() {
	*c = Classifier{cfg: c.cfg}
}

func (c *Classifier) Classify(frame Frame) Decision {
	if frame.FrameNum < 0 || frame.PTSNS < 0 {
		return c.breakContinuity(frame, ReasonMetadataMissing)
	}
	if frame.MetadataMalformed {
		return c.breakContinuity(frame, ReasonMalformed)
	}
	if !frame.MetadataAvailable || frame.InferenceRan == nil || !frame.ShadowAvailable {
		return c.breakContinuity(frame, ReasonMetadataMissing)
	}
	if !*frame.InferenceRan {
		return c.breakContinuity(frame, ReasonInferenceSkipped)
	}
	if len(frame.Zone) < 3 || !validPolygon(frame.Zone) {
		return c.breakContinuity(frame, ReasonMalformed)
	}
	if c.haveSequence && (frame.FrameNum != c.lastFrame+1 || frame.PTSNS <= c.lastPTSNS) {
		return c.breakContinuity(frame, ReasonDiscontinuity)
	}
	c.rememberSequence(frame)

	objects, malformed := validateObjects(frame.Objects)
	shadows, shadowMalformed := validateShadows(frame.ShadowTracks)
	if malformed || shadowMalformed {
		c.clearViewFrames = 0
		return unknown(ReasonMalformed)
	}

	if candidate, ok := c.bestDetectedBike(objects, frame.Zone); ok {
		return c.acceptDetectedBike(candidate, frame)
	}

	if prediction, ok := c.boundedTrackerPrediction(objects, shadows, frame.Zone, frame.FrameNum); ok {
		c.clearViewFrames = 0
		return Decision{Validity: Known, Indicator: prediction, Reason: ReasonTrackerPrediction}
	}

	if c.haveTrusted {
		if c.departureConfirmed {
			return Decision{Validity: Known, Indicator: 0, Reason: ReasonClearDeparture}
		}
		if shadow, ok := c.matchingShadow(shadows); ok {
			c.clearViewFrames = 0
			if shadow.State == "inactive" && occluderOverlaps(objects, c.trustedBBox, c.cfg) {
				return unknown(ReasonOccluded)
			}
			return unknown(ReasonUnobservable)
		}
		if occluderOverlaps(objects, c.trustedBBox, c.cfg) {
			c.clearViewFrames = 0
			return unknown(ReasonOccluded)
		}
	}
	if !c.haveTrusted || !c.trustedSeenInZone {
		c.clearViewFrames = 0
		return unknown(ReasonUnobservable)
	}

	// Shadow expiry alone is not absence. A bounded run of inference-complete,
	// metadata-complete, unobstructed frames supplies the independent clear-view
	// evidence. This threshold remains provisional until departure replay.
	c.clearViewFrames++
	if c.cfg.ClearViewFrames == 0 {
		return unknown(ReasonUnobservable)
	}
	if c.clearViewFrames < c.cfg.ClearViewFrames {
		return unknown(ReasonUnobservable)
	}
	return Decision{Validity: Known, Indicator: 0, Reason: ReasonClearAbsent}
}

type bikeCandidate struct {
	object    Object
	indicator float64
}

func (c *Classifier) bestDetectedBike(objects []Object, zone [][2]float64) (bikeCandidate, bool) {
	var best bikeCandidate
	found := false
	for _, object := range objects {
		if _, ok := c.cfg.BikeClasses[object.ClassID]; !ok || !object.DetectedThisFrame || object.DetectorBBox == nil {
			continue
		}
		indicator := intersectionOverZone(object.TrackerBBox, zone)
		if !found || indicator > best.indicator || (indicator == best.indicator && object.DetectorConfidence > best.object.DetectorConfidence) {
			best = bikeCandidate{object: object, indicator: indicator}
			found = true
		}
	}
	return best, found
}

func (c *Classifier) acceptDetectedBike(candidate bikeCandidate, frame Frame) Decision {
	object := candidate.object
	wasTrusted := c.haveTrusted
	priorTrackID := c.trustedTrackID
	seenInZone := c.trustedSeenInZone
	if object.TrackID == "" || !finite(object.DetectorConfidence) || object.DetectorConfidence < 0 ||
		!finite(object.TrackerConfidence) || object.TrackerConfidence < 0 {
		c.clearViewFrames = 0
		return unknown(ReasonMalformed)
	}
	// An outside-zone track is departure evidence only when it is the same
	// identity that was previously trusted in-zone. A different outside track
	// must not overwrite that identity or inherit its in-zone history.
	if candidate.indicator <= 0 && (!wasTrusted || priorTrackID != object.TrackID || !seenInZone) {
		c.clearViewFrames = 0
		return unknown(ReasonUnobservable)
	}
	lowConfidence := object.DetectorConfidence < c.cfg.LowConfidenceBoundary
	if lowConfidence {
		if object.TrackerConfidence < c.cfg.MinTrackerConfidence ||
			bboxIoU(*object.DetectorBBox, object.TrackerBBox) < c.cfg.MinDetectorTrackerBBoxIoU {
			c.clearViewFrames = 0
			return unknown(ReasonUnobservable)
		}
	}

	// Re-use of one tracker ID at an implausibly unrelated location fails closed.
	if c.haveTrusted && object.TrackID == c.trustedTrackID && bboxIoU(c.trustedBBox, object.TrackerBBox) == 0 {
		if centerDistance(c.trustedBBox, object.TrackerBBox) > 2*math.Max(c.trustedBBox.W, c.trustedBBox.H) {
			c.clearViewFrames = 0
			return unknown(ReasonDiscontinuity)
		}
	}

	c.haveTrusted = true
	c.trustedTrackID = object.TrackID
	c.trustedBBox = object.TrackerBBox
	c.trustedIndicator = candidate.indicator
	c.trustedFrame = frame.FrameNum
	c.clearViewFrames = 0
	if candidate.indicator > 0 {
		c.trustedSeenInZone = true
		c.departureConfirmed = false
	}
	if candidate.indicator <= 0 {
		c.departureConfirmed = true
		return Decision{Validity: Known, Indicator: 0, Reason: ReasonClearDeparture}
	}
	reason := ReasonVisible
	if lowConfidence {
		reason = ReasonVisibleLowConfidence
	}
	return Decision{Validity: Known, Indicator: clamp01(candidate.indicator), Reason: reason}
}

func (c *Classifier) boundedTrackerPrediction(objects []Object, shadows []ShadowTrack, zone [][2]float64, frameNum int64) (float64, bool) {
	if !c.haveTrusted || frameNum-c.trustedFrame > c.cfg.MaxTrackerPredictionFrames {
		return 0, false
	}
	for _, object := range objects {
		if object.DetectedThisFrame || object.TrackID != c.trustedTrackID {
			continue
		}
		if _, bikeClass := c.cfg.BikeClasses[object.ClassID]; !bikeClass {
			continue
		}
		for _, shadow := range shadows {
			_, bikeClass := c.cfg.BikeClasses[shadow.ClassID]
			if shadow.TrackID == object.TrackID && bikeClass && shadow.State == "inactive" {
				return 0, false
			}
		}
		if object.TrackerConfidence < c.cfg.MinTrackerConfidence || bboxIoU(c.trustedBBox, object.TrackerBBox) < c.cfg.MinDetectorTrackerBBoxIoU {
			return 0, false
		}
		c.trustedBBox = object.TrackerBBox
		c.trustedIndicator = intersectionOverZone(object.TrackerBBox, zone)
		return clamp01(c.trustedIndicator), true
	}
	return 0, false
}

func (c *Classifier) matchingShadow(shadows []ShadowTrack) (ShadowTrack, bool) {
	for _, shadow := range shadows {
		_, bikeClass := c.cfg.BikeClasses[shadow.ClassID]
		if shadow.TrackID == c.trustedTrackID && bikeClass {
			return shadow, true
		}
	}
	return ShadowTrack{}, false
}

func (c *Classifier) breakContinuity(frame Frame, reason Reason) Decision {
	hadTrust := c.haveTrusted
	c.haveSequence = false
	c.lastFrame = 0
	c.lastPTSNS = 0
	c.haveTrusted = false
	c.trustedTrackID = ""
	c.trustedBBox = BBox{}
	c.trustedIndicator = 0
	c.trustedFrame = 0
	c.clearViewFrames = 0
	c.trustedSeenInZone = false
	c.departureConfirmed = false
	if frame.FrameNum >= 0 && frame.PTSNS >= 0 {
		c.rememberSequence(frame)
	}
	decision := unknown(reason)
	decision.TrustReset = hadTrust
	return decision
}

func (c *Classifier) rememberSequence(frame Frame) {
	c.haveSequence = true
	c.lastFrame = frame.FrameNum
	c.lastPTSNS = frame.PTSNS
}

func validateObjects(objects []Object) ([]Object, bool) {
	for _, object := range objects {
		if !object.TrackerBBox.valid() || !finite(object.DetectorConfidence) || !finite(object.TrackerConfidence) {
			return nil, true
		}
		if object.DetectorBBox != nil && !object.DetectorBBox.valid() {
			return nil, true
		}
		if object.DetectedThisFrame != (object.DetectorBBox != nil) {
			return nil, true
		}
	}
	return objects, false
}

func validateShadows(shadows []ShadowTrack) ([]ShadowTrack, bool) {
	for _, shadow := range shadows {
		if shadow.TrackID == "" || !shadow.BBox.valid() || !finite(shadow.TrackerConfidence) {
			return nil, true
		}
		expectedRawState := int32(0)
		switch shadow.State {
		case "active":
			expectedRawState = 1
		case "inactive":
			expectedRawState = 2
		case "tentative":
			expectedRawState = 3
		case "projected":
			expectedRawState = 4
		default:
			return nil, true
		}
		if shadow.RawState != expectedRawState {
			return nil, true
		}
	}
	return shadows, false
}

func occluderOverlaps(objects []Object, bike BBox, cfg Config) bool {
	for _, object := range objects {
		if _, ok := cfg.OccluderClasses[object.ClassID]; !ok || !object.DetectedThisFrame {
			continue
		}
		if intersectionOverBox(object.TrackerBBox, bike) >= cfg.MinOccluderIntersection {
			return true
		}
	}
	return false
}

func unknown(reason Reason) Decision {
	return Decision{Validity: Unknown, Reason: reason}
}

func finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func clamp01(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

func bboxIoU(a, b BBox) float64 {
	intersection := intersectionArea(a, b)
	union := a.W*a.H + b.W*b.H - intersection
	if union <= 0 {
		return 0
	}
	return intersection / union
}

func intersectionOverBox(candidate, target BBox) float64 {
	area := target.W * target.H
	if area <= 0 {
		return 0
	}
	return intersectionArea(candidate, target) / area
}

func intersectionArea(a, b BBox) float64 {
	x1 := math.Max(a.X, b.X)
	y1 := math.Max(a.Y, b.Y)
	x2 := math.Min(a.X+a.W, b.X+b.W)
	y2 := math.Min(a.Y+a.H, b.Y+b.H)
	if x2 <= x1 || y2 <= y1 {
		return 0
	}
	return (x2 - x1) * (y2 - y1)
}

func centerDistance(a, b BBox) float64 {
	dx := (a.X + a.W/2) - (b.X + b.W/2)
	dy := (a.Y + a.H/2) - (b.Y + b.H/2)
	return math.Hypot(dx, dy)
}

func validPolygon(polygon [][2]float64) bool {
	for _, point := range polygon {
		if !finite(point[0]) || !finite(point[1]) {
			return false
		}
	}
	return polygonArea(polygon) > 0
}

func polygonArea(polygon [][2]float64) float64 {
	var area float64
	for i, point := range polygon {
		next := polygon[(i+1)%len(polygon)]
		area += point[0]*next[1] - next[0]*point[1]
	}
	return math.Abs(area) / 2
}

func intersectionOverZone(box BBox, polygon [][2]float64) float64 {
	zoneArea := polygonArea(polygon)
	if zoneArea <= 0 {
		return 0
	}
	clipped := polygon
	clipped = clipPolygon(clipped, 0, box.X, true)
	clipped = clipPolygon(clipped, 0, box.X+box.W, false)
	clipped = clipPolygon(clipped, 1, box.Y, true)
	clipped = clipPolygon(clipped, 1, box.Y+box.H, false)
	return clamp01(polygonArea(clipped) / zoneArea)
}

// ZoneIndicator is the production motorcycle-zone scalar used by the replay
// baseline. It is exported so the evaluator does not carry a second geometry
// implementation.
func ZoneIndicator(box BBox, polygon [][2]float64) float64 {
	if !box.valid() || !validPolygon(polygon) {
		return 0
	}
	return intersectionOverZone(box, polygon)
}

func clipPolygon(polygon [][2]float64, axis int, limit float64, keepGreater bool) [][2]float64 {
	if len(polygon) == 0 {
		return nil
	}
	inside := func(point [2]float64) bool {
		if keepGreater {
			return point[axis] >= limit
		}
		return point[axis] <= limit
	}
	intersect := func(a, b [2]float64) [2]float64 {
		delta := b[axis] - a[axis]
		if delta == 0 {
			return a
		}
		t := (limit - a[axis]) / delta
		return [2]float64{a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])}
	}
	result := make([][2]float64, 0, len(polygon))
	previous := polygon[len(polygon)-1]
	previousInside := inside(previous)
	for _, current := range polygon {
		currentInside := inside(current)
		switch {
		case previousInside && currentInside:
			result = append(result, current)
		case previousInside && !currentInside:
			result = append(result, intersect(previous, current))
		case !previousInside && currentInside:
			result = append(result, intersect(previous, current), current)
		}
		previous = current
		previousInside = currentInside
	}
	return result
}
