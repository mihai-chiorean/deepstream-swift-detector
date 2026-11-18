package main

import (
	"math"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

func newBikeMachineForShadowTest(t *testing.T, sink dwellfsm.MachineSink) *dwellfsm.Machine {
	t.Helper()
	// Fixed-alpha reference, NOT presence.BikeConfig(): production is
	// wall-clock-aware while the asymmetric candidate is sample-based, so
	// bit-for-bit equality only holds against a fixed-alpha machine. These
	// tests pin the shadow harness mechanism, not the production config.
	cfg := presence.BikeConfig()
	cfg.EMATimeConstant = 0
	machine, err := dwellfsm.New(cfg, sink, time.Now)
	if err != nil {
		t.Fatal(err)
	}
	return machine
}

func TestAsymmetricShadowEqualAlphasMatchProductionBitForBit(t *testing.T) {
	var productionTransitions [3]uint64
	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(event dwellfsm.Event) {
		productionTransitions[event.Kind]++
	}))
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: presence.EMAAlpha, ReleaseAlpha: presence.EMAAlpha,
	})
	if err != nil {
		t.Fatal(err)
	}

	base := time.Unix(1_700_000_000, 0)
	samples := []float64{0, 0, 0.1, 0.3, 0.8, 0.4, 0.9, 0.2, 0, 0, 0.6, 0, 0}
	for i, sample := range samples {
		at := base.Add(time.Duration(i) * 50 * time.Millisecond)
		production.Update(sample, at)
		shadow.Observe(sample, at, production)
		got := shadow.snapshot()
		if got.Production.State != got.Candidate.State {
			t.Fatalf("sample %d state mismatch: production=%s candidate=%s", i, got.Production.State, got.Candidate.State)
		}
		if math.Float64bits(got.Production.EMA) != math.Float64bits(got.Candidate.EMA) {
			t.Fatalf("sample %d EMA mismatch: production=%.17g candidate=%.17g", i, got.Production.EMA, got.Candidate.EMA)
		}
	}
	metrics := shadow.metricsSnapshot()
	for kind := dwellfsm.EventPresent; kind <= dwellfsm.EventGone; kind++ {
		if metrics.Transitions[kind] != productionTransitions[kind] {
			t.Fatalf("%s transitions=%d, want %d", kind, metrics.Transitions[kind], productionTransitions[kind])
		}
	}
}

func TestAsymmetricShadowAcceleratesEntryWithoutAuthoritativeEmission(t *testing.T) {
	var authoritativeEvents int
	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {
		authoritativeEvents++
	}))
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: 0.30, ReleaseAlpha: 0.05,
	})
	if err != nil {
		t.Fatal(err)
	}

	base := time.Unix(1_700_000_000, 0)
	production.Update(0, base)
	shadow.Observe(0, base, production)
	shadowPresentAt, productionPresentAt := -1, -1
	for i := 1; i <= 40; i++ {
		at := base.Add(time.Duration(i) * 50 * time.Millisecond)
		production.Update(0.4, at)
		shadow.Observe(0.4, at, production)
		if shadowPresentAt == -1 && shadow.machine.State() == dwellfsm.StatePresent {
			shadowPresentAt = i
		}
		if productionPresentAt == -1 && production.State() == dwellfsm.StatePresent {
			productionPresentAt = i
		}
	}
	if shadowPresentAt < 0 || productionPresentAt < 0 || shadowPresentAt >= productionPresentAt {
		t.Fatalf("entry frames candidate=%d production=%d, want candidate earlier", shadowPresentAt, productionPresentAt)
	}
	if authoritativeEvents != 1 {
		t.Fatalf("authoritative events=%d, want only production PRESENT", authoritativeEvents)
	}
	if !shadow.snapshot().EpisodeEligible {
		t.Fatal("fresh absent-to-present episode should be comparison-eligible")
	}
}

func TestAsymmetricShadowResetHooksClearEligibility(t *testing.T) {
	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	person := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: 0.30, ReleaseAlpha: 0.05,
	})
	if err != nil {
		t.Fatal(err)
	}
	base := time.Unix(1_700_000_000, 0)
	production.Update(0, base)
	shadow.Observe(0, base, production)
	production.Update(1, base.Add(time.Second))
	shadow.Observe(1, base.Add(time.Second), production)
	if !shadow.snapshot().EpisodeEligible {
		t.Fatal("precondition: shadow should be eligible")
	}

	feed := newFeedWatcher(discardLog(), config{FeedDownAfter: time.Second}, production, person, eventfeed.NewHub(), nil, nil, time.Now)
	feed.asymmetricShadow = shadow
	feed.down = true
	feed.frozen.Store(true)
	if _, ok := feed.restoreLocked(base.Add(2 * time.Second)); !ok {
		t.Fatal("feed restore did not run")
	}
	feedMetrics := shadow.metricsSnapshot()
	if feedMetrics.Snapshot.EpisodeEligible || feedMetrics.FeedResets != 1 || feedMetrics.Snapshot.LastResetReason != "feed_restore" {
		t.Fatalf("unexpected feed reset snapshot: %+v", feedMetrics)
	}

	scene := &sceneGate{bikeM: production, personM: person, asymmetricShadow: shadow}
	scene.resetSpatialState()
	sceneMetrics := shadow.metricsSnapshot()
	if sceneMetrics.SceneResets != 1 || sceneMetrics.Snapshot.LastResetReason != "scene_rebaseline" {
		t.Fatalf("unexpected scene reset snapshot: %+v", sceneMetrics)
	}
}

func TestAsymmetricShadowCheckpointRestoreRequiresCompleteAbsenceWashout(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	source := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	source.Update(0.20, base)
	checkpoint, err := source.Snapshot(base)
	if err != nil {
		t.Fatal(err)
	}
	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	if err := production.RestoreSnapshot(checkpoint); err != nil {
		t.Fatal(err)
	}
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: 0.30, ReleaseAlpha: 0.05,
	})
	if err != nil {
		t.Fatal(err)
	}
	shadow.RequireWashout("production_checkpoint_restore", base)

	// The cold candidate crosses PRESENT immediately while the restored
	// production EMA is still below the enter threshold. This is an
	// initialization artifact, not an eligible AsymmetricEMA comparison.
	at := base.Add(time.Second)
	production.Update(0.40, at)
	shadow.Observe(0.40, at, production)
	metrics := shadow.metricsSnapshot()
	if metrics.Snapshot.BaselineReady || metrics.Snapshot.EpisodeEligible {
		t.Fatalf("cold restore became comparable: %+v", metrics.Snapshot)
	}
	if metrics.Transitions[dwellfsm.EventPresent] != 0 || metrics.InitializationTransitions[dwellfsm.EventPresent] != 1 {
		t.Fatalf("present counters comparable=%d initialization=%d, want 0/1",
			metrics.Transitions[dwellfsm.EventPresent], metrics.InitializationTransitions[dwellfsm.EventPresent])
	}
	if metrics.DisagreementCandidatePresent != 0 || metrics.DisagreementProdPresent != 0 {
		t.Fatal("cold checkpoint disagreement entered comparable counters")
	}

	// A full minute and at least 60 admitted low samples washes out both fixed
	// EMAs. Only the next absent-to-present episode becomes comparable.
	for i := 0; i < 130; i++ {
		at = base.Add(time.Duration(i+2) * time.Second)
		production.Update(0, at)
		shadow.Observe(0, at, production)
	}
	if got := shadow.snapshot(); !got.BaselineReady || got.EpisodeEligible {
		t.Fatalf("washout state = %+v, want ready but no eligible episode", got)
	}
	for i := 0; i < 20 && !shadow.snapshot().EpisodeEligible; i++ {
		at = at.Add(50 * time.Millisecond)
		production.Update(0.40, at)
		shadow.Observe(0.40, at, production)
	}
	metrics = shadow.metricsSnapshot()
	if !metrics.Snapshot.EpisodeEligible || metrics.Transitions[dwellfsm.EventPresent] != 1 {
		t.Fatalf("post-washout metrics = %+v, want one comparable PRESENT", metrics)
	}
}

func TestAsymmetricShadowSceneLockSerializesObserveAndReset(t *testing.T) {
	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: 0.30, ReleaseAlpha: 0.05,
	})
	if err != nil {
		t.Fatal(err)
	}
	scene := &sceneGate{bikeM: production, asymmetricShadow: shadow}
	var workers sync.WaitGroup
	workers.Add(2)
	go func() {
		defer workers.Done()
		for i := 0; i < 250; i++ {
			scene.spatialMu.Lock()
			at := time.Now()
			production.Update(float64(i%2), at)
			shadow.Observe(float64(i%2), at, production)
			scene.spatialMu.Unlock()
		}
	}()
	go func() {
		defer workers.Done()
		for i := 0; i < 250; i++ {
			scene.spatialMu.Lock()
			production.Reset()
			shadow.Reset("scene_rebaseline", time.Now())
			scene.spatialMu.Unlock()
		}
	}()
	workers.Wait()
	_ = shadow.snapshot()
}

func TestAsymmetricShadowConfigIsStrict(t *testing.T) {
	t.Setenv("NOTIFIER_ASYMMETRIC_EMA_SHADOW", "1")
	t.Setenv("NOTIFIER_ASYMMETRIC_EMA_BIKE_ATTACK_ALPHA", "NaN")
	if _, err := loadAsymmetricEMAShadowConfig(); err == nil {
		t.Fatal("NaN attack alpha accepted")
	}
	t.Setenv("NOTIFIER_ASYMMETRIC_EMA_BIKE_ATTACK_ALPHA", "0.3")
	t.Setenv("NOTIFIER_ASYMMETRIC_EMA_BIKE_RELEASE_ALPHA", "0.05")
	cfg, err := loadAsymmetricEMAShadowConfig()
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Enabled || cfg.AttackAlpha != 0.3 || cfg.ReleaseAlpha != 0.05 {
		t.Fatalf("unexpected config: %+v", cfg)
	}
}

func TestAsymmetricShadowStatusAndMetrics(t *testing.T) {
	disabled := httptest.NewRecorder()
	asymmetricEMAShadowHandler(nil)(disabled, httptest.NewRequest("GET", "/api/presence/asymmetric-ema-shadow", nil))
	if disabled.Code != 200 || !strings.Contains(disabled.Body.String(), `"enabled":false`) {
		t.Fatalf("disabled status=%d body=%s", disabled.Code, disabled.Body.String())
	}

	production := newBikeMachineForShadowTest(t, dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}))
	shadow, err := newAsymmetricEMAShadow(discardLog(), asymmetricEMAShadowConfig{
		Enabled: true, Stream: "bike", AttackAlpha: 0.30, ReleaseAlpha: 0.05,
	})
	if err != nil {
		t.Fatal(err)
	}
	at := time.Unix(1_700_000_000, 0)
	production.Update(0, at)
	shadow.Observe(0, at, production)

	status := httptest.NewRecorder()
	asymmetricEMAShadowHandler(shadow)(status, httptest.NewRequest("GET", "/api/presence/asymmetric-ema-shadow", nil))
	for _, want := range []string{`"schema":"` + asymmetricEMAShadowSchema + `"`, `"config_sha256":"`, `"observed":true`} {
		if !strings.Contains(status.Body.String(), want) {
			t.Fatalf("status missing %q: %s", want, status.Body.String())
		}
	}

	metrics := httptest.NewRecorder()
	metricsHandler(&notifierMetrics{}, nil, shadow, func() time.Time { return at })(metrics, httptest.NewRequest("GET", "/metrics", nil))
	for _, want := range []string{
		"sev_notifier_asymmetric_ema_shadow_enabled 1",
		"sev_notifier_asymmetric_ema_shadow_observations_total 1",
		"sev_notifier_asymmetric_ema_shadow_baseline_ready 1",
		`sev_notifier_presence_state{stream="bike",variant="asymmetric_ema"} 0`,
	} {
		if !strings.Contains(metrics.Body.String(), want) {
			t.Fatalf("metrics missing %q", want)
		}
	}
}
