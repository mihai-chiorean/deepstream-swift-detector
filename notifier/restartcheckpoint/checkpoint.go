// Package restartcheckpoint owns the durable envelope shared by the live
// notifier and deterministic temporal replay. It deliberately knows nothing
// about camera observations or FSM decisions: callers provide an opaque state
// payload plus exact configuration and ZoneSpec bindings.
package restartcheckpoint

import (
	"bytes"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"time"
)

const (
	Schema       = "swift-edge-vision.notifier-checkpoint/v1"
	Version      = 1
	MaxFileBytes = 1 << 20
	// DefaultInterval is the production writer cadence. Temporal replay uses
	// the same boundary when materializing crash-point checkpoints.
	DefaultInterval = 500 * time.Millisecond
	// DefaultMaxAge bounds unobserved feed time across a process restart.
	DefaultMaxAge = 15 * time.Second
)

var (
	ErrMissing      = errors.New("restart checkpoint missing")
	ErrCorrupt      = errors.New("restart checkpoint corrupt")
	ErrStale        = errors.New("restart checkpoint stale")
	ErrIncompatible = errors.New("restart checkpoint incompatible")
	digestPattern   = regexp.MustCompile(`^[a-f0-9]{64}$`)
)

// Binding prevents state captured under one temporal configuration or
// ZoneSpec from being admitted under another.
type Binding struct {
	ConfigSHA256   string `json:"config_sha256"`
	ZoneSpecSHA256 string `json:"zone_spec_sha256"`
}

type envelope struct {
	Schema          string          `json:"schema"`
	Version         int             `json:"version"`
	SavedAt         time.Time       `json:"saved_at"`
	Binding         Binding         `json:"binding"`
	State           json.RawMessage `json:"state"`
	IntegritySHA256 string          `json:"integrity_sha256"`
}

type unsignedEnvelope struct {
	Schema  string          `json:"schema"`
	Version int             `json:"version"`
	SavedAt time.Time       `json:"saved_at"`
	Binding Binding         `json:"binding"`
	State   json.RawMessage `json:"state"`
}

// Encode returns one canonical JSON document with an integrity digest over
// every field except the digest itself.
func Encode(savedAt time.Time, binding Binding, state any) ([]byte, error) {
	if err := validateBinding(binding); err != nil {
		return nil, err
	}
	if savedAt.IsZero() {
		return nil, errors.New("restart checkpoint saved_at is required")
	}
	stateJSON, err := json.Marshal(state)
	if err != nil {
		return nil, fmt.Errorf("marshal checkpoint state: %w", err)
	}
	unsigned := unsignedEnvelope{
		Schema: Schema, Version: Version, SavedAt: savedAt.UTC(),
		Binding: binding, State: stateJSON,
	}
	digest, err := integrity(unsigned)
	if err != nil {
		return nil, err
	}
	payload, err := json.Marshal(envelope{
		Schema: unsigned.Schema, Version: unsigned.Version, SavedAt: unsigned.SavedAt,
		Binding: unsigned.Binding, State: unsigned.State, IntegritySHA256: digest,
	})
	if err != nil {
		return nil, fmt.Errorf("marshal checkpoint envelope: %w", err)
	}
	payload = append(payload, '\n')
	if len(payload) > MaxFileBytes {
		return nil, fmt.Errorf("checkpoint is %d bytes, limit %d", len(payload), MaxFileBytes)
	}
	return payload, nil
}

// Decode verifies framing, schema, integrity, exact bindings, and freshness
// before decoding the opaque state. No caller state is mutated on failure.
func Decode(payload []byte, expected Binding, now time.Time, maxAge time.Duration, dst any) (time.Time, error) {
	if len(payload) == 0 {
		return time.Time{}, ErrMissing
	}
	if len(payload) > MaxFileBytes {
		return time.Time{}, fmt.Errorf("%w: file exceeds %d bytes", ErrCorrupt, MaxFileBytes)
	}
	var env envelope
	if err := decodeStrict(payload, &env); err != nil {
		return time.Time{}, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if env.Schema != Schema || env.Version != Version {
		return time.Time{}, fmt.Errorf("%w: schema=%q version=%d", ErrIncompatible, env.Schema, env.Version)
	}
	if err := validateBinding(env.Binding); err != nil {
		return time.Time{}, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if env.Binding != expected {
		return time.Time{}, fmt.Errorf("%w: checkpoint binding does not match current config/ZoneSpec", ErrIncompatible)
	}
	if env.SavedAt.IsZero() || len(env.State) == 0 || !digestPattern.MatchString(env.IntegritySHA256) {
		return time.Time{}, fmt.Errorf("%w: required envelope field missing", ErrCorrupt)
	}
	unsigned := unsignedEnvelope{
		Schema: env.Schema, Version: env.Version, SavedAt: env.SavedAt,
		Binding: env.Binding, State: env.State,
	}
	wantDigest, err := integrity(unsigned)
	if err != nil {
		return time.Time{}, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	if subtle.ConstantTimeCompare([]byte(env.IntegritySHA256), []byte(wantDigest)) != 1 {
		return time.Time{}, fmt.Errorf("%w: integrity mismatch", ErrCorrupt)
	}
	if maxAge <= 0 {
		return time.Time{}, fmt.Errorf("%w: invalid max age", ErrIncompatible)
	}
	if now.Before(env.SavedAt) || now.Sub(env.SavedAt) > maxAge {
		return time.Time{}, fmt.Errorf("%w: saved_at=%s", ErrStale, env.SavedAt.Format(time.RFC3339Nano))
	}
	if dst == nil {
		return time.Time{}, fmt.Errorf("%w: nil decode destination", ErrIncompatible)
	}
	if err := decodeStrict(env.State, dst); err != nil {
		return time.Time{}, fmt.Errorf("%w: state: %v", ErrCorrupt, err)
	}
	return env.SavedAt, nil
}

// PrepareParent creates the checkpoint parent when absent and tightens it to
// owner-only mode 0700 (checkpoints carry derived residential geometry). It
// rejects filesystem-root or malformed parents as corrupt checkpoint paths.
// The startup MkdirAll+Chmod replaced the retired dirfd-walk migration;
// an existing 0755 directory still migrates
// automatically, and an absent checkpoint after successful preparation
// remains the normal ErrMissing restore outcome.
func PrepareParent(path string) error {
	if err := prepareParent(path); err != nil {
		return fmt.Errorf("%w: unsafe checkpoint parent: %v", ErrCorrupt, err)
	}
	return nil
}

// Load reads a regular checkpoint file without following a final-component
// symlink, then applies Decode. Callers that own startup migration may call
// PrepareParent first; Load itself remains read-only.
func Load(path string, expected Binding, now time.Time, maxAge time.Duration, dst any) (time.Time, error) {
	payload, err := loadSecure(path)
	if err != nil {
		return time.Time{}, err
	}
	return Decode(payload, expected, now, maxAge, dst)
}

// SaveAtomic durably replaces path using a same-directory temporary file,
// fsync, rename, and directory fsync. Checkpoints are owner-only because they
// contain derived residential geometry and temporal state.
func SaveAtomic(path string, payload []byte) error {
	if len(payload) == 0 || len(payload) > MaxFileBytes {
		return fmt.Errorf("invalid checkpoint payload size %d", len(payload))
	}
	return saveSecure(path, payload)
}

// RemoveDurable invalidates a checkpoint and fsyncs its parent directory. It is
// used at explicit feed/scene continuity breaks so a process crash cannot later
// resurrect the last pre-gap state.
func RemoveDurable(path string) error {
	return removeSecure(path)
}

func validateBinding(binding Binding) error {
	if !digestPattern.MatchString(binding.ConfigSHA256) || !digestPattern.MatchString(binding.ZoneSpecSHA256) {
		return errors.New("checkpoint bindings must be 64 lowercase hex characters")
	}
	return nil
}

func integrity(unsigned unsignedEnvelope) (string, error) {
	payload, err := json.Marshal(unsigned)
	if err != nil {
		return "", fmt.Errorf("marshal checkpoint integrity input: %w", err)
	}
	digest := sha256.Sum256(payload)
	return hex.EncodeToString(digest[:]), nil
}

func decodeStrict(payload []byte, dst any) error {
	decoder := json.NewDecoder(bytes.NewReader(payload))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("multiple JSON values")
		}
		return err
	}
	return nil
}
