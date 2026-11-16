// detections.go — the detections SSE wire shape.
//
// DetectionFrame is the JSON shape emitted on GET /api/detections/stream, one
// `data: <json>\n\n` per frame. It carries the per-frame bounding boxes plus the
// presentation timestamps that let the browser overlay sync boxes to the WebRTC
// video frame via requestVideoFrameCallback against the 90 kHz RTP clock.
//
// DRIFT RISK — READ BEFORE EDITING.
//
// The authoritative PRODUCER of this shape is a Swift detector elsewhere
// (DetectionBroadcaster.swift in the detector). This Go struct
// is a DOCUMENTATION + CONSUMER-SIDE view, not the emitter. The JSON field names
// and types here MUST match the detector's output exactly; there is no shared
// schema enforcing that today. If you change a tag here, you have NOT changed
// the wire — you have only changed this consumer's expectation, and may have
// introduced a silent mismatch with the Swift emitter.
//
// The agreed mitigation (deferred, not implemented here) is a shared golden JSON
// fixture both the Swift emitter and this Go consumer test against; a full fix
// (codegen from one schema) is out of scope for the extraction. See
// docs/streaming-substrate-extraction.md risk #7.
//
// This stream is the OPTIONAL half of the DATA contract: a pipeline with no live
// video (e.g. a still-frame VLM) omits it entirely.

package protocol

// Detection is one detected object in a frame. Coordinates are in the model's
// image space (pixels); the browser overlay remaps them onto the rendered video.
type Detection struct {
	ClassID    int     `json:"classId"`
	Confidence float64 `json:"confidence"`
	X          int     `json:"x"`
	Y          int     `json:"y"`
	W          int     `json:"w"`
	H          int     `json:"h"`
	TrackID    int     `json:"trackId"`
}

// DetectionFrame is one frame's worth of detections plus its sync timestamps.
//
//	frameNum         monotonic frame counter from the detector.
//	ptsNs            presentation timestamp in nanoseconds — load-bearing: the
//	                 overlay matches it against the video frame's PTS.
//	rtpTimestamp90k  the same instant in the 90 kHz RTP clock — load-bearing for
//	                 frame-accurate overlay sync over WebRTC.
//	timestampMs      wall-clock milliseconds (UNIX epoch) for logging/debug.
//	detections       the boxes for this frame.
//
// The json tags are camelCase to match the Swift emitter's output verbatim — do
// not "Go-ify" them to snake_case (that would break the wire). See the
// drift-risk note in the package comment above.
type DetectionFrame struct {
	FrameNum        int64       `json:"frameNum"`
	PTSNs           int64       `json:"ptsNs"`
	RTPTimestamp90k uint32      `json:"rtpTimestamp90k"`
	TimestampMs     int64       `json:"timestampMs"`
	Detections      []Detection `json:"detections"`
}
