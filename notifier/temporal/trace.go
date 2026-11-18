// Package temporal implements deterministic, side-effect-free replay of the
// notifier's temporal decision inputs. It deliberately starts below camera
// transport and zone projection: traces carry the exact scalar and box values
// that production hands to the state machines.
package temporal

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"strings"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
)

const (
	TraceSchema  = "swift-edge-vision.notifier-temporal-trace/v1"
	ResultSchema = "swift-edge-vision.notifier-temporal-result/v1"
	maxTraceSize = 64 << 20
	maxLineSize  = 1 << 20
)

var digestPattern = regexp.MustCompile(`^[a-f0-9]{64}$`)

type Cadence struct {
	Kind string  `json:"kind"`
	Hz   float64 `json:"hz"`
}

type Eligibility struct {
	Correctness bool `json:"correctness"`
	Accuracy    bool `json:"accuracy"`
}

type Header struct {
	Schema         string      `json:"schema"`
	Type           string      `json:"type"`
	CaseID         string      `json:"case_id"`
	ClipID         string      `json:"clip_id,omitempty"`
	SourceSHA256   string      `json:"source_sha256"`
	ModelSHA256    string      `json:"model_sha256"`
	ZoneSpecSHA256 string      `json:"zone_spec_sha256"`
	ConfigSHA256   string      `json:"config_sha256"`
	Cadence        Cadence     `json:"cadence"`
	Eligibility    Eligibility `json:"eligibility"`
	Limitations    []string    `json:"limitations,omitempty"`
}

type Gates struct {
	FeedAvailable *bool `json:"feed_available"`
	SceneValid    *bool `json:"scene_valid"`
	GlobalChange  *bool `json:"global_change"`
}

type Observation struct {
	Schema          string              `json:"schema"`
	Type            string              `json:"type"`
	AtNS            int64               `json:"at_ns"`
	BikeIndicator   float64             `json:"bike_indicator"`
	PersonIndicator float64             `json:"person_indicator"`
	Bike            *interaction.Object `json:"bike"`
	Person          *interaction.Object `json:"person"`
	PostureHW       float64             `json:"posture_h_w"`
	Gates           Gates               `json:"gates"`
}

type Marker struct {
	Schema string `json:"schema"`
	Type   string `json:"type"`
	AtNS   int64  `json:"at_ns"`
	Name   string `json:"name"`
	Action string `json:"action"`
}

type Footer struct {
	Schema       string `json:"schema"`
	Type         string `json:"type"`
	Observations int    `json:"observations"`
	Markers      int    `json:"markers"`
}

type Record struct {
	Observation *Observation
	Marker      *Marker
}

type Trace struct {
	Header  Header
	Records []Record
	Footer  Footer
	SHA256  string
}

type envelope struct {
	Schema string `json:"schema"`
	Type   string `json:"type"`
}

var validActions = map[string]bool{
	"checkpoint":         true,
	"crash_restart":      true,
	"corrupt_checkpoint": true,
	"stale_checkpoint":   true,
	"dropped_frame":      true,
}

// DecodeTrace validates framing, provenance, ordering, and boundedness. It
// rejects unknown JSON fields so a misspelled gate cannot silently become an
// evaluation input.
func DecodeTrace(r io.Reader) (Trace, error) {
	limited := io.LimitReader(r, maxTraceSize+1)
	payload, err := io.ReadAll(limited)
	if err != nil {
		return Trace{}, err
	}
	if len(payload) > maxTraceSize {
		return Trace{}, fmt.Errorf("trace exceeds %d bytes", maxTraceSize)
	}
	trace := Trace{SHA256: sha256Hex(payload)}
	scanner := bufio.NewScanner(bytes.NewReader(payload))
	scanner.Buffer(make([]byte, 64*1024), maxLineSize)
	lineNumber := 0
	lastAt := int64(-1)
	markerNames := make(map[string]struct{})
	seenFooter := false
	for scanner.Scan() {
		lineNumber++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			return Trace{}, fmt.Errorf("line %d: empty records are forbidden", lineNumber)
		}
		var env envelope
		if err := json.Unmarshal(line, &env); err != nil {
			return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
		}
		if env.Schema != TraceSchema {
			return Trace{}, fmt.Errorf("line %d: schema %q, want %q", lineNumber, env.Schema, TraceSchema)
		}
		if seenFooter {
			return Trace{}, fmt.Errorf("line %d: record after footer", lineNumber)
		}
		switch env.Type {
		case "header":
			if lineNumber != 1 {
				return Trace{}, fmt.Errorf("line %d: header must be first", lineNumber)
			}
			if err := decodeStrict(line, &trace.Header); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
			if err := validateHeader(trace.Header); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
		case "observation":
			if lineNumber == 1 {
				return Trace{}, errors.New("line 1: first record must be header")
			}
			var observation Observation
			if err := decodeStrict(line, &observation); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
			if err := validateObservation(observation); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
			if observation.AtNS < lastAt {
				return Trace{}, fmt.Errorf("line %d: at_ns moved backwards", lineNumber)
			}
			lastAt = observation.AtNS
			trace.Records = append(trace.Records, Record{Observation: &observation})
		case "marker":
			if lineNumber == 1 {
				return Trace{}, errors.New("line 1: first record must be header")
			}
			var marker Marker
			if err := decodeStrict(line, &marker); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
			if marker.AtNS < 0 || marker.AtNS < lastAt {
				return Trace{}, fmt.Errorf("line %d: invalid or backwards at_ns", lineNumber)
			}
			if strings.TrimSpace(marker.Name) == "" || !validActions[marker.Action] {
				return Trace{}, fmt.Errorf("line %d: invalid marker name or action %q", lineNumber, marker.Action)
			}
			if _, exists := markerNames[marker.Name]; exists {
				return Trace{}, fmt.Errorf("line %d: duplicate marker name %q", lineNumber, marker.Name)
			}
			markerNames[marker.Name] = struct{}{}
			lastAt = marker.AtNS
			trace.Records = append(trace.Records, Record{Marker: &marker})
		case "footer":
			if lineNumber == 1 {
				return Trace{}, errors.New("line 1: first record must be header")
			}
			if err := decodeStrict(line, &trace.Footer); err != nil {
				return Trace{}, fmt.Errorf("line %d: %w", lineNumber, err)
			}
			seenFooter = true
		default:
			return Trace{}, fmt.Errorf("line %d: unknown record type %q", lineNumber, env.Type)
		}
	}
	if err := scanner.Err(); err != nil {
		return Trace{}, err
	}
	if trace.Header.Type == "" || !seenFooter {
		return Trace{}, errors.New("trace requires one header and one footer")
	}
	observations, markers := 0, 0
	for _, record := range trace.Records {
		if record.Observation != nil {
			observations++
		} else {
			markers++
		}
	}
	if observations == 0 || trace.Footer.Observations != observations || trace.Footer.Markers != markers {
		return Trace{}, fmt.Errorf("footer counts mismatch: got observations=%d markers=%d, want %d/%d", trace.Footer.Observations, trace.Footer.Markers, observations, markers)
	}
	return trace, nil
}

func decodeStrict(line []byte, dst any) error {
	decoder := json.NewDecoder(bytes.NewReader(line))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("multiple JSON values in one record")
		}
		return err
	}
	return nil
}

func validateHeader(header Header) error {
	if header.Type != "header" || strings.TrimSpace(header.CaseID) == "" {
		return errors.New("header requires type=header and non-empty case_id")
	}
	for name, value := range map[string]string{
		"source_sha256": header.SourceSHA256, "model_sha256": header.ModelSHA256,
		"zone_spec_sha256": header.ZoneSpecSHA256, "config_sha256": header.ConfigSHA256,
	} {
		if !digestPattern.MatchString(value) {
			return fmt.Errorf("%s must be 64 lowercase hex characters", name)
		}
	}
	if header.Cadence.Hz <= 0 || math.IsNaN(header.Cadence.Hz) || math.IsInf(header.Cadence.Hz, 0) {
		return errors.New("cadence.hz must be finite and positive")
	}
	if header.Cadence.Kind != "production" && header.Cadence.Kind != "sampled" && header.Cadence.Kind != "synthetic" {
		return fmt.Errorf("unsupported cadence.kind %q", header.Cadence.Kind)
	}
	if header.Eligibility.Accuracy && (header.Cadence.Kind != "production" || len(header.Limitations) != 0) {
		return errors.New("accuracy-eligible traces require production cadence and no limitations")
	}
	if header.Eligibility.Accuracy && !header.Eligibility.Correctness {
		return errors.New("accuracy eligibility requires correctness eligibility")
	}
	seenLimitations := make(map[string]bool, len(header.Limitations))
	for _, limitation := range header.Limitations {
		if strings.TrimSpace(limitation) == "" || seenLimitations[limitation] {
			return errors.New("limitations must be non-empty and unique")
		}
		seenLimitations[limitation] = true
	}
	return nil
}

func validateObservation(observation Observation) error {
	if observation.Type != "observation" || observation.AtNS < 0 {
		return errors.New("observation requires type=observation and non-negative at_ns")
	}
	for name, value := range map[string]float64{
		"bike_indicator": observation.BikeIndicator, "person_indicator": observation.PersonIndicator,
		"posture_h_w": observation.PostureHW,
	} {
		if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
			return fmt.Errorf("%s must be finite and non-negative", name)
		}
	}
	if observation.BikeIndicator > 1 || observation.PersonIndicator > 1 {
		return errors.New("indicators must be in [0,1]")
	}
	if observation.Gates.FeedAvailable == nil || observation.Gates.SceneValid == nil || observation.Gates.GlobalChange == nil {
		return errors.New("gates must explicitly declare feed_available, scene_valid, and global_change")
	}
	for name, object := range map[string]*interaction.Object{"bike": observation.Bike, "person": observation.Person} {
		if object == nil {
			continue
		}
		if object.Confidence < 0 || object.Confidence > 1 || object.Box.W <= 0 || object.Box.H <= 0 ||
			math.IsNaN(object.Confidence) || math.IsInf(object.Confidence, 0) ||
			math.IsNaN(object.Box.X) || math.IsInf(object.Box.X, 0) || math.IsNaN(object.Box.Y) || math.IsInf(object.Box.Y, 0) ||
			math.IsNaN(object.Box.W) || math.IsInf(object.Box.W, 0) || math.IsNaN(object.Box.H) || math.IsInf(object.Box.H, 0) {
			return fmt.Errorf("%s has invalid confidence or box", name)
		}
		if name == "bike" && object.Class != "covered_motorcycle" && object.Class != "uncovered_motorcycle" {
			return fmt.Errorf("bike has invalid class %q", object.Class)
		}
		if name == "person" && object.Class != "person" {
			return fmt.Errorf("person has invalid class %q", object.Class)
		}
	}
	return nil
}

func sha256Hex(payload []byte) string {
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:])
}
