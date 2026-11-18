package main

import (
	"bufio"
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestDetectorConfidenceContractMatchesNvinferConfig keeps the bounded
// observability values honest without making them a second filtering policy.
// Runtime admission still happens only in nvinfer and its custom parser.
func TestDetectorConfidenceContractMatchesNvinferConfig(t *testing.T) {
	contents, err := os.ReadFile("../detector/nvinfer_config.txt")
	if os.IsNotExist(err) {
		t.Skip("detector nvinfer_config.txt not present next to the notifier")
	}
	if err != nil {
		t.Fatalf("read nvinfer config: %v", err)
	}

	thresholds := make(map[string]float64)
	section := ""
	scanner := bufio.NewScanner(strings.NewReader(string(contents)))
	for scanner.Scan() {
		line := strings.TrimSpace(strings.SplitN(scanner.Text(), "#", 2)[0])
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			section = strings.TrimSuffix(strings.TrimPrefix(line, "["), "]")
			continue
		}
		key, raw, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(key) != "pre-cluster-threshold" {
			continue
		}
		value, err := strconv.ParseFloat(strings.TrimSpace(raw), 64)
		if err != nil {
			t.Fatalf("parse %s threshold %q: %v", section, raw, err)
		}
		thresholds[section] = value
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan nvinfer config: %v", err)
	}

	all, ok := thresholds["class-attrs-all"]
	if !ok {
		t.Fatal("nvinfer config has no class-attrs-all confidence threshold")
	}
	configured := func(classID int) float64 {
		if value, exists := thresholds["class-attrs-"+strconv.Itoa(classID)]; exists {
			return value
		}
		return all
	}
	for _, contract := range []struct {
		name    string
		classID int
		want    float64
	}{
		{name: "covered_motorcycle", classID: classCoveredMotorcycle, want: detectorCoveredMotorcycleConfidenceMin},
		{name: "uncovered_motorcycle", classID: classUncoveredMotorcycle, want: detectorUncoveredMotorcycleConfidenceMin},
		{name: "person", classID: classPerson, want: detectorPersonConfidenceMin},
	} {
		if got := configured(contract.classID); got != contract.want {
			t.Errorf("%s detector floor=%g, exported contract=%g", contract.name, got, contract.want)
		}
	}
}
