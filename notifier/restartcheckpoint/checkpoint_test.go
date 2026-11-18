package restartcheckpoint

import (
	"bytes"
	"errors"
	"testing"
	"time"
)

var testBinding = Binding{
	ConfigSHA256:   "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
	ZoneSpecSHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
}

type testState struct {
	Count int `json:"count"`
}

func TestEncodeDecodeRoundTrip(t *testing.T) {
	savedAt := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	payload, err := Encode(savedAt, testBinding, testState{Count: 7})
	if err != nil {
		t.Fatal(err)
	}
	var got testState
	loadedAt, err := Decode(payload, testBinding, savedAt.Add(time.Second), 2*time.Second, &got)
	if err != nil {
		t.Fatal(err)
	}
	if !loadedAt.Equal(savedAt) || got.Count != 7 {
		t.Fatalf("loaded=%s state=%+v", loadedAt, got)
	}
}

func TestDecodeFailsClosed(t *testing.T) {
	savedAt := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	payload, err := Encode(savedAt, testBinding, testState{Count: 7})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("corrupt", func(t *testing.T) {
		corrupt := bytes.Replace(payload, []byte(`"count":7`), []byte(`"count":8`), 1)
		var got testState
		if _, err := Decode(corrupt, testBinding, savedAt, time.Second, &got); !errors.Is(err, ErrCorrupt) {
			t.Fatalf("err=%v, want corrupt", err)
		}
	})

	t.Run("stale", func(t *testing.T) {
		var got testState
		if _, err := Decode(payload, testBinding, savedAt.Add(3*time.Second), 2*time.Second, &got); !errors.Is(err, ErrStale) {
			t.Fatalf("err=%v, want stale", err)
		}
	})

	t.Run("config", func(t *testing.T) {
		binding := testBinding
		binding.ConfigSHA256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
		var got testState
		if _, err := Decode(payload, binding, savedAt, time.Second, &got); !errors.Is(err, ErrIncompatible) {
			t.Fatalf("err=%v, want incompatible", err)
		}
	})

	t.Run("zone", func(t *testing.T) {
		binding := testBinding
		binding.ZoneSpecSHA256 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
		var got testState
		if _, err := Decode(payload, binding, savedAt, time.Second, &got); !errors.Is(err, ErrIncompatible) {
			t.Fatalf("err=%v, want incompatible", err)
		}
	})
}
