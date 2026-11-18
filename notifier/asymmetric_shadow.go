package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

const asymmetricEMAShadowSchema = "swift-edge-vision.asymmetric-ema-shadow/v1"

type asymmetricEMAShadowConfig struct {
	Enabled      bool    `json:"enabled"`
	Stream       string  `json:"stream"`
	AttackAlpha  float64 `json:"attack_alpha"`
	ReleaseAlpha float64 `json:"release_alpha"`
}

func defaultAsymmetricEMAShadowConfig() asymmetricEMAShadowConfig {
	return asymmetricEMAShadowConfig{
		Stream:       "bike",
		AttackAlpha:  presence.BikeAsymmetricAttackAlpha,
		ReleaseAlpha: presence.BikeAsymmetricReleaseAlpha,
	}
}

// loadAsymmetricEMAShadowConfig is deliberately strict. An explicitly enabled
// experiment with malformed tuning is disabled loudly by main rather than
// silently running a different candidate. The production machines never depend
// on this configuration.
func loadAsymmetricEMAShadowConfig() (asymmetricEMAShadowConfig, error) {
	cfg := defaultAsymmetricEMAShadowConfig()
	switch strings.TrimSpace(os.Getenv("NOTIFIER_ASYMMETRIC_EMA_SHADOW")) {
	case "", "0":
		return cfg, nil
	case "1":
		cfg.Enabled = true
	default:
		return cfg, errors.New("NOTIFIER_ASYMMETRIC_EMA_SHADOW must be 0 or 1")
	}
	var err error
	if cfg.AttackAlpha, err = asymmetricAlphaFromEnv("NOTIFIER_ASYMMETRIC_EMA_BIKE_ATTACK_ALPHA", cfg.AttackAlpha); err != nil {
		return cfg, err
	}
	if cfg.ReleaseAlpha, err = asymmetricAlphaFromEnv("NOTIFIER_ASYMMETRIC_EMA_BIKE_RELEASE_ALPHA", cfg.ReleaseAlpha); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func asymmetricAlphaFromEnv(name string, fallback float64) (float64, error) {
	raw := strings.TrimSpace(os.Getenv(name))
	if raw == "" {
		return fallback, nil
	}
	value, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 || value > 1 {
		return 0, fmt.Errorf("%s must be a finite number in (0,1]", name)
	}
	return value, nil
}

func asymmetricEMAShadowConfigSHA(cfg asymmetricEMAShadowConfig) string {
	// This is a shadow-only provenance digest. It intentionally does not enter
	// the authoritative temporal/checkpoint binding until the candidate is ever
	// promoted into decision-making.
	payload, err := json.Marshal(struct {
		Schema       string  `json:"schema"`
		Stream       string  `json:"stream"`
		AttackAlpha  float64 `json:"attack_alpha"`
		ReleaseAlpha float64 `json:"release_alpha"`
	}{asymmetricEMAShadowSchema, cfg.Stream, cfg.AttackAlpha, cfg.ReleaseAlpha})
	if err != nil {
		panic(err)
	}
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:])
}

type shadowMachineProjection struct {
	State string  `json:"state"`
	EMA   float64 `json:"ema"`
}

type asymmetricEMAShadowSnapshot struct {
	Schema          string                  `json:"schema"`
	Enabled         bool                    `json:"enabled"`
	Stream          string                  `json:"stream,omitempty"`
	AttackAlpha     float64                 `json:"attack_alpha,omitempty"`
	ReleaseAlpha    float64                 `json:"release_alpha,omitempty"`
	ConfigSHA256    string                  `json:"config_sha256,omitempty"`
	Observed        bool                    `json:"observed"`
	BaselineReady   bool                    `json:"baseline_ready"`
	EpisodeEligible bool                    `json:"episode_eligible"`
	AcceptedAt      time.Time               `json:"accepted_at,omitempty"`
	Raw             float64                 `json:"raw"`
	Production      shadowMachineProjection `json:"production"`
	Candidate       shadowMachineProjection `json:"candidate"`
	Disagreement    bool                    `json:"disagreement"`
	LastResetReason string                  `json:"last_reset_reason,omitempty"`
	LastResetAt     time.Time               `json:"last_reset_at,omitempty"`
}

type asymmetricEMAShadowMetrics struct {
	Snapshot                     asymmetricEMAShadowSnapshot
	Observations                 uint64
	Transitions                  [3]uint64
	InitializationTransitions    [3]uint64
	DisagreementProdPresent      uint64
	DisagreementCandidatePresent uint64
	FeedResets                   uint64
	SceneResets                  uint64
	OtherResets                  uint64
}

// asymmetricEMAShadow is an observer-only bike machine. It has no StreamID and
// no route to history, ntfy, the event hub, clips, snooze, or interaction
// policy. The only effects are atomics and transition-level logs.
type asymmetricEMAShadow struct {
	log       *slog.Logger
	cfg       asymmetricEMAShadowConfig
	configSHA string
	machine   *dwellfsm.Machine

	current atomic.Pointer[asymmetricEMAShadowSnapshot]

	observations              atomic.Uint64
	transitions               [3]atomic.Uint64
	initializationTransitions [3]atomic.Uint64
	disagreeProdPresent       atomic.Uint64
	disagreeCandidatePresent  atomic.Uint64
	feedResets                atomic.Uint64
	sceneResets               atomic.Uint64
	otherResets               atomic.Uint64

	// Sequential state: Observe and Reset run on the spatially serialized SSE
	// path, matching dwellfsm.Machine's ownership contract.
	baselineReady        bool
	episodeEligible      bool
	sawComparableAbsent  bool
	disagreementOpen     bool
	washoutAbsentSince   time.Time
	washoutAbsentSamples uint64
	lastResetReason      string
	lastResetAt          time.Time
}

func newAsymmetricEMAShadow(log *slog.Logger, cfg asymmetricEMAShadowConfig) (*asymmetricEMAShadow, error) {
	if !cfg.Enabled {
		return nil, nil
	}
	smoother, err := dwellfsm.NewAsymmetricEMA(dwellfsm.AsymmetricEMAConfig{
		AttackAlpha: cfg.AttackAlpha, ReleaseAlpha: cfg.ReleaseAlpha,
	})
	if err != nil {
		return nil, err
	}
	if log == nil {
		log = slog.Default()
	}
	s := &asymmetricEMAShadow{
		log: log, cfg: cfg, configSHA: asymmetricEMAShadowConfigSHA(cfg),
		// Both machines are freshly constructed at ordinary startup. A
		// successful production checkpoint restore explicitly invalidates this
		// baseline below, before the first observation can arrive.
		baselineReady: true,
	}
	s.machine, err = dwellfsm.New(
		presence.BikeConfig(),
		dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {}),
		time.Now,
		dwellfsm.WithSmoother(smoother),
	)
	if err != nil {
		return nil, err
	}
	s.publishSnapshot(asymmetricEMAShadowSnapshot{
		Schema: asymmetricEMAShadowSchema, Enabled: true, Stream: cfg.Stream,
		AttackAlpha: cfg.AttackAlpha, ReleaseAlpha: cfg.ReleaseAlpha,
		ConfigSHA256: s.configSHA, BaselineReady: s.baselineReady,
	})
	return s, nil
}

func (s *asymmetricEMAShadow) Observe(raw float64, at time.Time, production *dwellfsm.Machine) {
	if s == nil || production == nil {
		return
	}
	var candidateEvents [2]dwellfsm.Event
	candidateEventCount := s.machine.UpdateInto(dwellfsm.Sample{Indicator: raw, At: at}, &candidateEvents)
	s.observations.Add(1)
	productionState := production.State()
	candidateState := s.machine.State()
	if !s.baselineReady {
		s.observeWashout(raw, at, productionState, candidateState)
	}
	if s.baselineReady && productionState == dwellfsm.StateAbsent && candidateState == dwellfsm.StateAbsent {
		s.sawComparableAbsent = true
	}
	if s.baselineReady && !s.episodeEligible && s.sawComparableAbsent &&
		(productionState == dwellfsm.StatePresent || candidateState == dwellfsm.StatePresent) {
		s.episodeEligible = true
		s.log.Info("asymmetric_ema_shadow_episode_eligible", "stream", s.cfg.Stream)
	}
	for i := 0; i < candidateEventCount; i++ {
		s.observeCandidateTransition(candidateEvents[i], s.episodeEligible)
	}
	disagreement := productionState != candidateState
	if s.episodeEligible {
		s.observeDisagreement(productionState, candidateState, disagreement)
	}
	s.publishSnapshot(asymmetricEMAShadowSnapshot{
		Schema: asymmetricEMAShadowSchema, Enabled: true, Stream: s.cfg.Stream,
		AttackAlpha: s.cfg.AttackAlpha, ReleaseAlpha: s.cfg.ReleaseAlpha,
		ConfigSHA256: s.configSHA, Observed: true, BaselineReady: s.baselineReady,
		EpisodeEligible: s.episodeEligible, AcceptedAt: at.UTC(), Raw: raw,
		Production:   shadowMachineProjection{State: productionState.String(), EMA: production.EMAValue()},
		Candidate:    shadowMachineProjection{State: candidateState.String(), EMA: s.machine.EMAValue()},
		Disagreement: disagreement, LastResetReason: s.lastResetReason,
		LastResetAt: s.lastResetAt,
	})
}

const asymmetricEMAShadowWashoutSamples = 60

// RequireWashout starts an initialization-only epoch after production state
// was restored without a matching shadow checkpoint. A full minute plus at
// least 60 admitted, low raw samples is deliberately conservative: it removes
// restored fixed-EMA memory before a later absent-to-present episode can count
// as an AsymmetricEMA comparison.
func (s *asymmetricEMAShadow) RequireWashout(reason string, at time.Time) {
	if s == nil {
		return
	}
	s.baselineReady = false
	s.episodeEligible = false
	s.sawComparableAbsent = false
	s.disagreementOpen = false
	s.washoutAbsentSince = time.Time{}
	s.washoutAbsentSamples = 0
	s.lastResetReason = reason
	s.lastResetAt = at.UTC()
	s.publishSnapshot(asymmetricEMAShadowSnapshot{
		Schema: asymmetricEMAShadowSchema, Enabled: true, Stream: s.cfg.Stream,
		AttackAlpha: s.cfg.AttackAlpha, ReleaseAlpha: s.cfg.ReleaseAlpha,
		ConfigSHA256: s.configSHA, LastResetReason: s.lastResetReason,
		LastResetAt: s.lastResetAt,
	})
}

func (s *asymmetricEMAShadow) observeWashout(raw float64, at time.Time, production, candidate dwellfsm.State) {
	if production != dwellfsm.StateAbsent || candidate != dwellfsm.StateAbsent || raw > presence.BikeExitThreshold {
		s.washoutAbsentSince = time.Time{}
		s.washoutAbsentSamples = 0
		return
	}
	if s.washoutAbsentSince.IsZero() {
		s.washoutAbsentSince = at
	}
	s.washoutAbsentSamples++
	if at.Sub(s.washoutAbsentSince) < presence.BikeAbsenceWindow || s.washoutAbsentSamples < asymmetricEMAShadowWashoutSamples {
		return
	}
	s.baselineReady = true
	s.sawComparableAbsent = true
	s.log.Info("asymmetric_ema_shadow_baseline_ready", "stream", s.cfg.Stream,
		"absent_samples", s.washoutAbsentSamples,
		"absent_for", at.Sub(s.washoutAbsentSince).String())
}

func (s *asymmetricEMAShadow) observeCandidateTransition(event dwellfsm.Event, comparable bool) {
	if event.Kind < dwellfsm.EventPresent || event.Kind > dwellfsm.EventGone {
		return
	}
	if comparable {
		s.transitions[event.Kind].Add(1)
	} else {
		s.initializationTransitions[event.Kind].Add(1)
	}
	s.log.Info("asymmetric_ema_shadow_transition",
		"stream", s.cfg.Stream, "kind", event.Kind.String(),
		"ema", event.EMAValue, "raw", event.RawValue, "comparable", comparable)
}

func (s *asymmetricEMAShadow) observeDisagreement(production, candidate dwellfsm.State, disagreement bool) {
	if !disagreement {
		if s.disagreementOpen {
			s.log.Info("asymmetric_ema_shadow_disagreement_end", "stream", s.cfg.Stream)
		}
		s.disagreementOpen = false
		return
	}
	if s.disagreementOpen {
		return
	}
	s.disagreementOpen = true
	if production == dwellfsm.StatePresent {
		s.disagreeProdPresent.Add(1)
	} else if candidate == dwellfsm.StatePresent {
		s.disagreeCandidatePresent.Add(1)
	}
	s.log.Info("asymmetric_ema_shadow_disagreement_begin", "stream", s.cfg.Stream,
		"production", production.String(), "candidate", candidate.String())
}

// Reset mirrors a synchronized production rebaseline boundary: every caller
// resets the production bike machine first. That shared zero baseline is ready
// immediately, although comparisons remain ineligible until a fresh
// absent-to-present episode begins.
func (s *asymmetricEMAShadow) Reset(reason string, at time.Time) {
	if s == nil {
		return
	}
	s.machine.Reset()
	s.baselineReady = true
	s.episodeEligible = false
	s.sawComparableAbsent = false
	s.disagreementOpen = false
	s.washoutAbsentSince = time.Time{}
	s.washoutAbsentSamples = 0
	s.lastResetReason = reason
	s.lastResetAt = at.UTC()
	switch reason {
	case "feed_restore":
		s.feedResets.Add(1)
	case "scene_rebaseline":
		s.sceneResets.Add(1)
	default:
		s.otherResets.Add(1)
	}
	s.publishSnapshot(asymmetricEMAShadowSnapshot{
		Schema: asymmetricEMAShadowSchema, Enabled: true, Stream: s.cfg.Stream,
		AttackAlpha: s.cfg.AttackAlpha, ReleaseAlpha: s.cfg.ReleaseAlpha,
		ConfigSHA256: s.configSHA, BaselineReady: s.baselineReady,
		LastResetReason: s.lastResetReason,
		LastResetAt:     s.lastResetAt,
	})
}

func (s *asymmetricEMAShadow) publishSnapshot(snapshot asymmetricEMAShadowSnapshot) {
	copy := snapshot
	s.current.Store(&copy)
}

func (s *asymmetricEMAShadow) snapshot() asymmetricEMAShadowSnapshot {
	if s == nil {
		return asymmetricEMAShadowSnapshot{Schema: asymmetricEMAShadowSchema, Enabled: false}
	}
	if current := s.current.Load(); current != nil {
		return *current
	}
	return asymmetricEMAShadowSnapshot{Schema: asymmetricEMAShadowSchema, Enabled: true}
}

func (s *asymmetricEMAShadow) metricsSnapshot() asymmetricEMAShadowMetrics {
	result := asymmetricEMAShadowMetrics{Snapshot: s.snapshot()}
	if s == nil {
		return result
	}
	result.Observations = s.observations.Load()
	for kind := dwellfsm.EventPresent; kind <= dwellfsm.EventGone; kind++ {
		result.Transitions[kind] = s.transitions[kind].Load()
		result.InitializationTransitions[kind] = s.initializationTransitions[kind].Load()
	}
	result.DisagreementProdPresent = s.disagreeProdPresent.Load()
	result.DisagreementCandidatePresent = s.disagreeCandidatePresent.Load()
	result.FeedResets = s.feedResets.Load()
	result.SceneResets = s.sceneResets.Load()
	result.OtherResets = s.otherResets.Load()
	return result
}

func asymmetricEMAShadowHandler(shadow *asymmetricEMAShadow) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		if err := json.NewEncoder(w).Encode(shadow.snapshot()); err != nil {
			http.Error(w, "encode shadow status", http.StatusInternalServerError)
		}
	}
}
