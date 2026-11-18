package main

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestDetectionFrameV2AdditionsAreIgnoredByNotifier(t *testing.T) {
	legacy := []byte(`{"frameNum":17,"ptsNs":1000000000,"rtpTimestamp90k":90000,"timestampMs":123,"detections":[]}`)
	v2 := []byte(`{"schema":"swift-edge-vision.detection-frame/v2","overlayIdentityStatus":"valid","streamEpoch":"3b12f1df-5232-4804-897e-917bf397618a","sourceRtpTimestamp90k":4294967295,"frameNum":17,"ptsNs":1000000000,"rtpTimestamp90k":90000,"timestampMs":123,"detections":[]}`)

	var legacyFrame, v2Frame frame
	if err := json.Unmarshal(legacy, &legacyFrame); err != nil {
		t.Fatalf("unmarshal legacy: %v", err)
	}
	if err := json.Unmarshal(v2, &v2Frame); err != nil {
		t.Fatalf("unmarshal v2: %v", err)
	}
	if !reflect.DeepEqual(v2Frame, legacyFrame) {
		t.Fatalf("v2 changed notifier projection: v2=%+v legacy=%+v", v2Frame, legacyFrame)
	}
}
