package dwellfsm

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"sync/atomic"
	"time"
)

// RuntimeConfig is a versioned wrapper around Config used for hot-reload.
//
// Rev is a content-hash derived from Config plus both per-stream maps.
// Two RuntimeConfig values with identical content produce the same Rev, which
// means Events emitted under either are equivalently traceable. An explicit
// monotonic counter would require coordination between callers; content-hash
// is coordination-free and deterministic.
//
// StreamPatches is the preferred presence-aware override surface.
// StreamOverrides preserves the legacy non-zero-delta contract.
// Field order is optimised for struct alignment.
// Use named-field literals when constructing RuntimeConfig.
type RuntimeConfig struct {
	// StreamPatches holds presence-aware per-stream config changes. Unlike the
	// legacy StreamOverrides field, a non-nil pointer can explicitly set a
	// field to zero. Patches are applied after legacy overrides.
	StreamPatches map[string]*ConfigPatch
	// StreamOverrides holds per-stream Config deltas. Key is StreamID.Key().
	// nil means no per-stream overrides (all streams use Config). Deprecated:
	// zero-valued fields mean "inherit", so use StreamPatches for new code.
	StreamOverrides map[string]*Config
	// Config is the global default config applied to all streams unless
	// changed by a per-stream legacy override or patch.
	Config Config
	// Rev is a deterministic content-hash revision derived from Config and
	// both per-stream maps. It is set by constructors and should be treated
	// as read-only by callers. Two reloads with identical content produce
	// the same Rev.
	Rev uint64
	// RevHex is the hex encoding of Rev, pre-computed at construction to
	// avoid a fmt.Sprintf allocation on every event emission.
	// Treat as read-only; set by NewRuntimeConfig / ReloadConfig.
	RevHex string
}

// ConfigPatch is a presence-aware per-stream Config update. A nil field
// inherits the global value; a non-nil field replaces it, including with zero.
// This avoids the zero-means-unset ambiguity of RuntimeConfig.StreamOverrides.
type ConfigPatch struct {
	EMAAlpha        *float64
	EMATimeConstant *time.Duration
	EnterThreshold  *float64
	ExitThreshold   *float64
	DwellBeforeGone *time.Duration
	RateLimit       *time.Duration
	PreRollRequired *int
}

// Apply returns base with every present field in p replaced. It does not
// validate the result; NewRuntimeConfigWithPatches and NewRuntime do.
func (p ConfigPatch) Apply(base Config) Config {
	if p.EMAAlpha != nil {
		base.EMAAlpha = *p.EMAAlpha
	}
	if p.EMATimeConstant != nil {
		base.EMATimeConstant = *p.EMATimeConstant
	}
	if p.EnterThreshold != nil {
		base.EnterThreshold = *p.EnterThreshold
	}
	if p.ExitThreshold != nil {
		base.ExitThreshold = *p.ExitThreshold
	}
	if p.DwellBeforeGone != nil {
		base.DwellBeforeGone = *p.DwellBeforeGone
	}
	if p.RateLimit != nil {
		base.RateLimit = *p.RateLimit
	}
	if p.PreRollRequired != nil {
		base.PreRollRequired = *p.PreRollRequired
	}
	return base
}

// NewRuntimeConfig constructs a RuntimeConfig from cfg and an optional set of
// per-stream overrides. Rev is derived from the content hash of the resulting
// struct so that identical configs produce identical Revs. It preserves the
// pre-v1 unchecked-constructor contract; call NewRuntimeConfigChecked when
// config comes from an untrusted or operator-controlled source. Non-finite
// floats cannot be revision-hashed and therefore panic here.
func NewRuntimeConfig(cfg Config, overrides map[string]*Config) *RuntimeConfig {
	rc := &RuntimeConfig{
		Config:          cfg,
		StreamOverrides: overrides,
	}
	return cloneRuntimeConfig(rc)
}

// NewRuntimeConfigChecked validates the global and every effective per-stream
// config before deriving the revision. Unlike NewRuntimeConfig it returns
// malformed numeric input (including NaN/Inf) as an ordinary error.
func NewRuntimeConfigChecked(cfg Config, overrides map[string]*Config) (*RuntimeConfig, error) {
	rc := detachRuntimeConfig(&RuntimeConfig{Config: cfg, StreamOverrides: overrides})
	if err := validateRuntimeConfig(rc); err != nil {
		return nil, err
	}
	rc.Rev = configRevision(rc)
	return rc, nil
}

// NewRuntimeConfigWithPatches constructs and validates a RuntimeConfig with
// presence-aware per-stream patches. It is the preferred constructor when a
// stream must be able to override a non-zero global field with zero.
func NewRuntimeConfigWithPatches(cfg Config, patches map[string]*ConfigPatch) (*RuntimeConfig, error) {
	rc := detachRuntimeConfig(&RuntimeConfig{Config: cfg, StreamPatches: patches})
	if err := validateRuntimeConfig(rc); err != nil {
		return nil, err
	}
	rc.Rev = configRevision(rc)
	return rc, nil
}

// cloneRuntimeConfig returns a deeply detached, revision-normalized copy.
// RuntimeConfig is read on the hot path without locks beyond the atomic
// pointer load, so its map and pointed-to override values must be immutable
// after publication. Cloning at every publication boundary prevents innocent
// caller reuse from changing live behavior or racing shard workers.
func cloneRuntimeConfig(rc *RuntimeConfig) *RuntimeConfig {
	clone := detachRuntimeConfig(rc)
	clone.Rev = configRevision(clone)
	return clone
}

// detachRuntimeConfig deep-copies caller-owned mutable state without deriving
// a revision. Validation boundaries use it before configRevision because
// encoding/json correctly rejects NaN/Inf; invalid configs must be returned as
// ordinary validation errors by NewRuntime and ReloadConfig, not as panics.
func detachRuntimeConfig(rc *RuntimeConfig) *RuntimeConfig {
	clone := &RuntimeConfig{Config: rc.Config}
	if rc.StreamPatches != nil {
		clone.StreamPatches = make(map[string]*ConfigPatch, len(rc.StreamPatches))
		for key, patch := range rc.StreamPatches {
			clone.StreamPatches[key] = cloneConfigPatch(patch)
		}
	}
	if rc.StreamOverrides != nil {
		clone.StreamOverrides = make(map[string]*Config, len(rc.StreamOverrides))
		for key, override := range rc.StreamOverrides {
			if override == nil {
				clone.StreamOverrides[key] = nil
				continue
			}
			value := *override
			clone.StreamOverrides[key] = &value
		}
	}
	return clone
}

func cloneConfigPatch(p *ConfigPatch) *ConfigPatch {
	if p == nil {
		return nil
	}
	return &ConfigPatch{
		EMAAlpha:        cloneScalar(p.EMAAlpha),
		EMATimeConstant: cloneScalar(p.EMATimeConstant),
		EnterThreshold:  cloneScalar(p.EnterThreshold),
		ExitThreshold:   cloneScalar(p.ExitThreshold),
		DwellBeforeGone: cloneScalar(p.DwellBeforeGone),
		RateLimit:       cloneScalar(p.RateLimit),
		PreRollRequired: cloneScalar(p.PreRollRequired),
	}
}

func cloneScalar[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

// configRevision derives a deterministic uint64 revision from the content of
// rc. It JSON-encodes Config plus both per-stream maps and takes the first 8 bytes of
// SHA-256. JSON is used (not YAML) because it has a canonical order for map
// keys under the standard library encoder, which keeps the hash stable.
func configRevision(rc *RuntimeConfig) uint64 {
	type wire struct {
		Config          Config                  `json:"config"`
		StreamOverrides map[string]*Config      `json:"stream_overrides,omitempty"`
		StreamPatches   map[string]*ConfigPatch `json:"stream_patches,omitempty"`
	}
	// Config and patch fields contain only scalar values and pointers to them;
	// encoding/json cannot fail on valid finite input. Panicking
	// here is honest — a failure would be a stdlib regression, and silently
	// hashing an empty buffer would let a bad RuntimeConfig slip through
	// with a stable-looking Rev.
	b, err := json.Marshal(wire{
		Config:          rc.Config,
		StreamOverrides: rc.StreamOverrides,
		StreamPatches:   rc.StreamPatches,
	})
	if err != nil {
		panic("dwellfsm: configRevision: json.Marshal of scalar-only config: " + err.Error())
	}
	sum := sha256.Sum256(b)
	v := binary.BigEndian.Uint64(sum[:8])
	// Pre-compute the hex string to avoid fmt.Sprintf on every event emission.
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], v)
	rc.RevHex = hex.EncodeToString(buf[:])
	return v
}

// ConfigHolder wraps atomic.Pointer[RuntimeConfig] for safe concurrent access
// from multiple goroutines without locks. Runtime uses it for hot reloads.
//
// Zero value is not usable; construct with NewConfigHolder.
type ConfigHolder struct {
	p atomic.Pointer[RuntimeConfig]
}

// NewConfigHolder creates a ConfigHolder pre-loaded with rc.
// rc must not be nil.
func NewConfigHolder(rc *RuntimeConfig) *ConfigHolder {
	if rc == nil {
		panic("dwellfsm: NewConfigHolder: RuntimeConfig must not be nil")
	}
	h := &ConfigHolder{}
	h.p.Store(cloneRuntimeConfig(rc))
	return h
}

// Load returns the current RuntimeConfig pointer. The returned pointer is
// valid for as long as the caller holds a reference; it will not be freed
// while referenced. Callers must not mutate the returned value.
func (h *ConfigHolder) Load() *RuntimeConfig {
	return h.p.Load()
}

// Swap deeply detaches and revision-normalizes rc, atomically publishes the
// copy, and returns the previous value. rc must not be nil. Swap cannot report
// validation failures; use ReloadConfig for operator-controlled input.
//
// Runtime calls Swap after validating the incoming config, then propagates the
// new Rev to subsequently emitted Events. FSM state is NOT reset by a Swap —
// threshold changes take effect on the next evaluation, and state continuity
// across reloads is the caller's invariant to preserve.
func (h *ConfigHolder) Swap(rc *RuntimeConfig) *RuntimeConfig {
	if rc == nil {
		panic("dwellfsm: ConfigHolder.Swap: RuntimeConfig must not be nil")
	}
	return h.p.Swap(cloneRuntimeConfig(rc))
}

// ReloadConfig validates the incoming config, derives its revision, and
// atomically installs it into h.
// Returns the previous RuntimeConfig.
func (h *ConfigHolder) ReloadConfig(rc *RuntimeConfig) (*RuntimeConfig, error) {
	if rc == nil {
		return nil, errors.New("dwellfsm: ReloadConfig: RuntimeConfig must not be nil")
	}
	frozen := detachRuntimeConfig(rc)
	if err := validateRuntimeConfig(frozen); err != nil {
		return nil, err
	}
	frozen.Rev = configRevision(frozen)
	return h.p.Swap(frozen), nil
}

// validateRuntimeConfig validates the global config and every EFFECTIVE
// per-stream config. Legacy StreamOverrides are documented as deltas, so validating a
// sparse override directly is wrong (its inherited fields are zero values and
// may be invalid in isolation). Merging first both honors the API contract and
// catches cross-field failures such as an overridden exit threshold crossing
// the inherited enter threshold.
func validateRuntimeConfig(rc *RuntimeConfig) error {
	if err := rc.Config.Validate(); err != nil {
		return err
	}
	for key, override := range rc.StreamOverrides {
		if _, err := ParseStreamKey(key); err != nil {
			return &streamOverrideValidationError{key: key, cause: err}
		}
		if override == nil {
			continue
		}
		if err := mergeConfig(rc.Config, *override).Validate(); err != nil {
			return &streamOverrideValidationError{key: key, cause: err}
		}
	}
	for key, patch := range rc.StreamPatches {
		if _, err := ParseStreamKey(key); err != nil {
			return &streamOverrideValidationError{key: key, cause: err}
		}
		if patch == nil {
			continue
		}
		base := rc.Config
		if override := rc.StreamOverrides[key]; override != nil {
			base = mergeConfig(base, *override)
		}
		if err := patch.Apply(base).Validate(); err != nil {
			return &streamOverrideValidationError{key: key, cause: err}
		}
	}
	return nil
}

// streamOverrideValidationError wraps a stream-override validation failure
// with the offending stream key for diagnostic clarity.
type streamOverrideValidationError struct {
	cause error
	key   string
}

func (e *streamOverrideValidationError) Error() string {
	return "dwellfsm: stream override " + e.key + ": " + e.cause.Error()
}

func (e *streamOverrideValidationError) Unwrap() error { return e.cause }
