// description.go — event description-update hooks for the on-device VLM sidecar.
//
// The VLM sidecar (built in parallel) watches the alert stream, generates a
// natural-language description of each alert clip, and writes it back here. Two
// endpoints on the same :9093 listener as the history/SSE feed:
//
//   - PATCH /api/events/{event_id}/description — body {description, model,
//     confidence?}. Appends an AMENDED history record (same event_id, kind,
//     stream, and clip range as the newest record for that id) carrying the
//     description in its metadata, and broadcasts the amended event on the SSE
//     hub. The history endpoint already dedups by event_id keeping the newest
//     record, so the append-a-correction pattern surfaces the description on the
//     next /api/events/history read without a rewrite.
//
//   - GET /api/events/pending-description?since= — the sidecar's work queue: the
//     alert-class events (person_at_bike, interaction_observed, legacy
//     tamper_posture, and clip-bearing bike
//     GONE) that still lack a description, newest-first, deduped by event_id.
//
//   - PATCH /api/events/{event_id}/description-attempt — records one bounded
//     failed attempt as retryable or failed. POST .../description/retry is the
//     explicit operator reset for a terminal failed job.
//
// Both are read/append against the same JSONL store; neither touches the alert
// hot path. Description writes receive a bounded acknowledgement from the
// history writer, so 200 means the correction was synced and failures remain
// retryable under the same stable event_id.
package main

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/edgelink/protocol"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/interaction"
)

// Description metadata keys (flat, mirroring the clip.* convention, because the
// history record's Metadata is map[string]string).
const (
	descMetaText       = "description"
	descMetaModel      = "desc_model"
	descMetaConfidence = "desc_confidence"
	// Description-job state is durable event metadata. Existing records without
	// these keys remain compatible: a non-empty description implies ready and
	// an otherwise eligible alert implies pending.
	descMetaStatus        = "description.status"
	descMetaAttempts      = "description.attempts"
	descMetaFailureReason = "description.failure_reason"
	// Legacy VLM tamper review remains for already-recorded events. New
	// interaction events use the separately versioned verifier.* keys below.
	descMetaTamperEvidence     = "vlm_tamper_evidence"
	descMetaTamperLikelihood   = "vlm_tamper_likelihood"
	descMetaAlertValidity      = "vlm_alert_validity"
	descMetaVerifierSchema     = "verifier.schema"
	descMetaVerifierEvidence   = "verifier.interaction_evidence"
	descMetaVerifierLikelihood = "verifier.interaction_likelihood"
	descMetaVerifierStatus     = "verifier.status"
	descMetaVerifierModel      = "verifier.model"
	descMetaVerifierPromptHash = "verifier.prompt_sha256"
	descMetaVerifierEffect     = "verifier.effect"
	// Verdict-confidence fields (additive; absent on legacy and 0.8B records).
	descMetaVerifierPDirect    = "verifier.p_direct"
	descMetaVerifierEscalated  = "verifier.escalated"
	descMetaVerifierFrames     = "verifier.attempt_frames"
	descMetaVerifierAttemptP   = "verifier.attempt_p_direct"
	descMetaVerifierConfidence = "verifier.verdict_confidence"
)

const (
	descriptionStatusPending   = "pending"
	descriptionStatusRetryable = "retryable"
	descriptionStatusReady     = "ready"
	descriptionStatusFailed    = "failed"
)

const descriptionMaxAttempts = 10

var descriptionFailureReasons = map[string]struct{}{
	"prompt_unavailable":         {},
	"clip_fetch_failed":          {},
	"frame_extraction_failed":    {},
	"vlm_request_failed":         {},
	"vlm_output_length":          {},
	"vlm_invalid_output":         {},
	"assessment_invalid":         {},
	"description_persist_failed": {},
	"processing_exception":       {},
}

const (
	tamperEvidenceNone       = "none"
	tamperEvidenceAmbiguous  = "ambiguous"
	tamperEvidenceDirect     = "direct"
	alertValidityInvalidated = "invalidated"
	alertValidityUnresolved  = "unresolved"
	alertValiditySupported   = "supported"
)

// maxDescriptionBody caps the PATCH body. A description is a sentence or two; a
// generous cap defends the append path against a runaway client without
// rejecting a legitimately verbose VLM caption.
const maxDescriptionBody = 16 << 10 // 16 KiB

const descriptionPersistTimeout = 2 * time.Second

// Description mutations are rare and single-worker in production. Serializing
// the read-fold-write sequence prevents two retries from consuming one durable
// attempt number or racing an operator reset.
var descriptionMutationMu sync.Mutex

// descriptionMaxAge matches the recorder's rolling retention. Older alerts can
// remain in 30-day history, but their source footage is gone and they are no
// longer actionable description work.
const descriptionMaxAge = 24 * time.Hour

// alert markers recognised as "alert class" for the pending-description queue.
// person_at_bike, interaction_observed, and legacy tamper_posture carry
// metadata["alert"]; a clip-bearing bike
// GONE is an alert by virtue of its clip range (it has no "alert" marker).
const (
	alertPersonAtBike = "person_at_bike"
	alertTamper       = "tamper_posture"
	alertInteraction  = interaction.DecisionInteractionObserved
)

type interactionVerifierRequest struct {
	Schema       string  `json:"schema"`
	Evidence     string  `json:"evidence"`
	Likelihood   float64 `json:"likelihood"`
	PromptSHA256 string  `json:"prompt_sha256"`

	// Verdict-confidence block (all-or-nothing). PDirect is the averaged
	// p(direct) over the attempts, or the single-pass value when Escalated is
	// false. VerdictConfidence is the describe worker's call on whether PDirect
	// is decisive ("confident") or inside its uncertain band ("uncertain").
	// Absent on legacy backends and old workers, which keep the likelihood-band
	// status mapping. AttemptPDirect is optional: p(direct) of each attempt, in
	// AttemptFrames order, kept so the escalation band can be re-fit on
	// production events.
	PDirect           *float64  `json:"p_direct,omitempty"`
	Escalated         *bool     `json:"escalated,omitempty"`
	AttemptFrames     []int     `json:"attempt_frames,omitempty"`
	AttemptPDirect    []float64 `json:"attempt_p_direct,omitempty"`
	VerdictConfidence string    `json:"verdict_confidence,omitempty"`
}

const (
	verdictConfident = "confident"
	verdictUncertain = "uncertain"
	// Frame counts are a diagnostic; bound them so a bad worker cannot bloat history.
	verifierMaxAttempts    = 4
	verifierMaxAttemptSize = 64
)

// hasConfidence reports whether the verdict-confidence block is present.
func (v *interactionVerifierRequest) hasConfidence() bool {
	return v != nil && (v.PDirect != nil || v.Escalated != nil || len(v.AttemptFrames) > 0 ||
		len(v.AttemptPDirect) > 0 || v.VerdictConfidence != "")
}

func (v *interactionVerifierRequest) validateConfidence() error {
	if !v.hasConfidence() {
		return nil
	}
	if v.PDirect == nil || v.Escalated == nil || len(v.AttemptFrames) == 0 || v.VerdictConfidence == "" {
		return errors.New("interaction_verifier confidence fields p_direct, escalated, attempt_frames and verdict_confidence must be sent together")
	}
	if math.IsNaN(*v.PDirect) || *v.PDirect < 0 || *v.PDirect > 1 {
		return errors.New("interaction_verifier.p_direct must be in [0,1]")
	}
	if v.VerdictConfidence != verdictConfident && v.VerdictConfidence != verdictUncertain {
		return errors.New("interaction_verifier.verdict_confidence must be confident or uncertain")
	}
	if len(v.AttemptFrames) > verifierMaxAttempts {
		return errors.New("interaction_verifier.attempt_frames has too many attempts")
	}
	for _, n := range v.AttemptFrames {
		if n < 2 || n > verifierMaxAttemptSize {
			return errors.New("interaction_verifier.attempt_frames entries must be in [2,64]")
		}
	}
	if *v.Escalated != (len(v.AttemptFrames) > 1) {
		return errors.New("interaction_verifier.escalated must match the number of attempts")
	}
	if v.AttemptPDirect != nil {
		if len(v.AttemptPDirect) != len(v.AttemptFrames) {
			return errors.New("interaction_verifier.attempt_p_direct must have one entry per attempt")
		}
		for _, p := range v.AttemptPDirect {
			if math.IsNaN(p) || p < 0 || p > 1 {
				return errors.New("interaction_verifier.attempt_p_direct entries must be in [0,1]")
			}
		}
	}
	return nil
}

// descriptionRequest is the PATCH body: {description, model, confidence?}.
// confidence is a pointer so its absence (nil) is distinguishable from a
// legitimate 0.0 — an omitted confidence is simply not stamped.
type descriptionRequest struct {
	Description         string                      `json:"description"`
	Model               string                      `json:"model"`
	Confidence          *float64                    `json:"confidence,omitempty"`
	TamperEvidence      string                      `json:"tamper_evidence,omitempty"`
	TamperLikelihood    *float64                    `json:"tamper_likelihood,omitempty"`
	InteractionVerifier *interactionVerifierRequest `json:"interaction_verifier,omitempty"`
}

// descriptionAttemptRequest records one failed worker attempt. The notifier
// owns the monotonic increment and terminal transition so a worker restart can
// never reset the budget. max_attempts is bounded configuration, not a caller-
// supplied absolute attempt count.
type descriptionAttemptRequest struct {
	Model         string `json:"model"`
	FailureReason string `json:"failure_reason"`
	MaxAttempts   int    `json:"max_attempts"`
}

func (r descriptionAttemptRequest) validate() error {
	if strings.TrimSpace(r.Model) == "" {
		return errors.New("model is required")
	}
	if _, ok := descriptionFailureReasons[r.FailureReason]; !ok {
		return errors.New("failure_reason is not recognized")
	}
	if r.MaxAttempts < 1 || r.MaxAttempts > descriptionMaxAttempts {
		return errors.New("max_attempts must be in [1,10]")
	}
	return nil
}

// validate reports the first problem with a description request, or nil.
func (r descriptionRequest) validate() error {
	if strings.TrimSpace(r.Description) == "" {
		return errors.New("description is required")
	}
	if strings.TrimSpace(r.Model) == "" {
		return errors.New("model is required")
	}
	if r.Confidence != nil && (*r.Confidence < 0 || *r.Confidence > 1) {
		return errors.New("confidence must be in [0,1]")
	}
	hasEvidence := r.TamperEvidence != ""
	hasLikelihood := r.TamperLikelihood != nil
	if hasEvidence != hasLikelihood {
		return errors.New("tamper_evidence and tamper_likelihood must be provided together")
	}
	if hasEvidence {
		switch r.TamperEvidence {
		case tamperEvidenceNone, tamperEvidenceAmbiguous, tamperEvidenceDirect:
		default:
			return errors.New("tamper_evidence must be none, ambiguous, or direct")
		}
		if *r.TamperLikelihood < 0 || *r.TamperLikelihood > 1 {
			return errors.New("tamper_likelihood must be in [0,1]")
		}
	}
	if r.InteractionVerifier != nil {
		v := r.InteractionVerifier
		if v.Schema != interaction.VerifierSchemaV1 {
			return errors.New("interaction_verifier.schema must be swift-edge-vision.interaction-verifier/v1")
		}
		switch v.Evidence {
		case tamperEvidenceNone, tamperEvidenceAmbiguous, tamperEvidenceDirect:
		default:
			return errors.New("interaction_verifier.evidence must be none, ambiguous, or direct")
		}
		if v.Likelihood < 0 || v.Likelihood > 1 {
			return errors.New("interaction_verifier.likelihood must be in [0,1]")
		}
		decodedDigest, digestErr := hex.DecodeString(v.PromptSHA256)
		if digestErr != nil || len(decodedDigest) != 32 || v.PromptSHA256 != strings.ToLower(v.PromptSHA256) {
			return errors.New("interaction_verifier.prompt_sha256 must be 64 lowercase hex characters")
		}
		if err := v.validateConfidence(); err != nil {
			return err
		}
		if r.hasTamperAssessment() {
			return errors.New("legacy tamper and interaction verifier assessments are mutually exclusive")
		}
	}
	return nil
}

func (r descriptionRequest) hasTamperAssessment() bool {
	return r.TamperLikelihood != nil
}

func (r descriptionRequest) hasInteractionVerifier() bool { return r.InteractionVerifier != nil }

// verifierStatus maps a completed verifier result to its status.
//
// With the verdict-confidence block the mapping is categorical and uses the
// worker's own confident/uncertain call instead of re-thresholding the
// likelihood: confident direct is supported, confident none is invalidated,
// uncertain (and a confident "ambiguous") is unresolved. Without the block (old
// records, the 0.8B and llama.cpp backends) it is the unchanged likelihood-band
// rule in vlmAlertValidity.
//
// The thresholds behind verdict_confidence (direct at p >= 0.5, uncertain band
// 0.1/0.9, escalation band 0.001/0.5) were fit on the 39 golden cases and must be
// re-fit on the production-window dev split, separately for night/IR.
func verifierStatus(v *interactionVerifierRequest) string {
	if !v.hasConfidence() {
		return vlmAlertValidity(v.Evidence, v.Likelihood)
	}
	if v.VerdictConfidence != verdictConfident {
		return alertValidityUnresolved
	}
	switch v.Evidence {
	case tamperEvidenceDirect:
		return alertValiditySupported
	case tamperEvidenceNone:
		return alertValidityInvalidated
	}
	return alertValidityUnresolved
}

// vlmAlertValidity is the legacy likelihood-band rule. It deliberately requires
// the categorical evidence and numeric likelihood to agree at conservative
// extremes. Everything else remains unresolved; the small on-device VLM is
// useful review evidence, not an alert authority.
func vlmAlertValidity(evidence string, likelihood float64) string {
	if evidence == tamperEvidenceNone && likelihood <= 0.25 {
		return alertValidityInvalidated
	}
	if evidence == tamperEvidenceDirect && likelihood >= 0.75 {
		return alertValiditySupported
	}
	return alertValidityUnresolved
}

// isAlertClass reports whether a history record is an alert-class event eligible
// for a VLM description: a PERSON_AT_BIKE, INTERACTION_OBSERVED, legacy
// TAMPER_POSTURE, or a bike GONE that
// carries a clip range (clip.t1 present). Routine present/absent edges are not.
func isAlertClass(ev protocol.EventJSON) bool {
	switch ev.Metadata["alert"] {
	case alertPersonAtBike, alertTamper, alertInteraction:
		return true
	}
	// A clip-bearing GONE (bike left the zone) is an alert even without an "alert"
	// marker — the clip range is what the sidecar needs to describe.
	if ev.Kind == protocol.KindGone && ev.Metadata[clipMetaT1] != "" {
		return true
	}
	return false
}

// hasDescription reports whether a record already carries a non-empty
// description (either the original alert or a later amendment).
func hasDescription(ev protocol.EventJSON) bool {
	return strings.TrimSpace(ev.Metadata[descMetaText]) != ""
}

// descriptionResolved is the durable queue terminal predicate. The SQLite
// column is still named `described` for on-disk compatibility, but now means
// that description work is resolved: either usable prose exists or the bounded
// retry budget reached an explicit failed state.
func descriptionResolved(ev protocol.EventJSON) bool {
	return hasDescription(ev) || ev.Metadata[descMetaStatus] == descriptionStatusFailed
}

func descriptionStatus(ev protocol.EventJSON) string {
	if hasDescription(ev) {
		return descriptionStatusReady
	}
	switch ev.Metadata[descMetaStatus] {
	case descriptionStatusRetryable, descriptionStatusFailed:
		return ev.Metadata[descMetaStatus]
	default:
		return descriptionStatusPending
	}
}

func descriptionAttempts(ev protocol.EventJSON) int {
	n, err := strconv.Atoi(ev.Metadata[descMetaAttempts])
	if err != nil || n < 0 {
		return 0
	}
	return n
}

// foldByID merges the append-a-correction record stream into one record per
// event_id. records must be in file (append) order, which is chronological — the
// store only ever appends, so position is the authoritative ordering and we
// never string-compare RFC3339Nano timestamps (which are not lexically ordered:
// "…00Z" sorts after the strictly-later "…00.5Z").
//
// Merge semantics: the FIRST record for an id seeds identity (kind, stream, At,
// indicators); each later record for that id overlays its non-empty metadata
// keys onto the accumulator. This makes clip pins and description PATCHes
// additive — a pin landing after a PATCH keeps the description, and a PATCH
// after a pin keeps the clip range and the original alert/path markers —
// instead of the newest partial snapshot clobbering the rest. The folded
// record's At is advanced to the newest contributing record so "newest-first"
// ordering still reflects the latest activity.
//
// Records with an empty event_id cannot be correlated, so each is kept as its
// own singleton (never merged with another) under a synthetic per-position key —
// legacy history records predating event_ids pass through unchanged.
//
// Returns the folded map plus its keys in first-seen order (so callers can
// present a stable list without re-sorting an unordered map).
func foldByID(records []protocol.EventJSON) (map[string]protocol.EventJSON, []string) {
	out := make(map[string]protocol.EventJSON, len(records))
	order := make([]string, 0, len(records))
	for i, ev := range records {
		key := foldKey(ev, i)
		acc, ok := out[key]
		if !ok {
			// Seed: copy identity + a fresh metadata map we own.
			acc = ev
			md := make(map[string]string, len(ev.Metadata))
			for k, v := range ev.Metadata {
				md[k] = v
			}
			acc.Metadata = md
			out[key] = acc
			order = append(order, key)
			continue
		}
		// Overlay: non-empty metadata keys from the later record win.
		for k, v := range ev.Metadata {
			if v != "" {
				acc.Metadata[k] = v
			}
		}
		// Advance At to the latest contributing record (records are in
		// chronological file order, so the last one seen is newest).
		acc.At = ev.At
		out[key] = acc
	}
	return out, order
}

func foldKey(ev protocol.EventJSON, position int) string {
	if ev.EventID != "" {
		return ev.EventID
	}
	// Uncorrelatable: a unique synthetic key keeps it a distinct singleton.
	return "\x00noid\x00" + strconv.Itoa(position)
}

// readAllRecords returns every persisted record followed by the in-memory
// recently-queued records (records still in flight to the async writer). Reads
// therefore see a record the moment it is Append-ed, not only after the writer
// flushes it — closing the PATCH-racing-the-writer 404 window. foldByID merges
// any record that appears in both (disk + recent) by event_id.
func (s *eventStore) readAllRecords() ([]protocol.EventJSON, error) {
	records, err := s.readAllSnapshot(time.Time{})
	if err != nil {
		return nil, err
	}
	return append(records, s.recentSnapshot()...), nil
}

// newestRecord returns the folded (merged-correction) history record for
// eventID, or false if none exists. Used by the PATCH handler to inherit the
// original event's kind, stream, clip range, and alert markers onto the
// amendment — folding means it sees ALL prior records' metadata, not just the
// latest partial snapshot.
func (s *eventStore) newestRecord(eventID string) (protocol.EventJSON, bool) {
	records, err := s.readAllRecords()
	if err != nil {
		s.log.Warn("description newest read failed", "err", err.Error())
		return protocol.EventJSON{}, false
	}
	folded, _ := foldByID(records)
	ev, ok := folded[eventID]
	return ev, ok
}

// foldedSince returns the fully-folded records (one per event_id, all
// corrections merged) whose folded At is at or after minAt, in first-seen (file)
// order. Folding runs over the ENTIRE log BEFORE the time filter, so an original
// alert just outside the window is still merged with its later in-window
// amendments — filtering the raw stream first would strip the original's alert
// marker / clip range and leave only a partial pin snapshot. Caller sorts.
func (s *eventStore) foldedSince(minAt time.Time) ([]protocol.EventJSON, error) {
	records, err := s.readAllRecords() // ALL persisted + in-flight; filter after folding
	if err != nil {
		return nil, err
	}
	folded, order := foldByID(records)
	out := make([]protocol.EventJSON, 0, len(order))
	for _, key := range order {
		ev := folded[key]
		if minAt.IsZero() {
			out = append(out, ev)
			continue
		}
		at, perr := time.Parse(time.RFC3339Nano, ev.At)
		if perr != nil || !at.Before(minAt) {
			out = append(out, ev) // keep on parse failure (no basis to exclude)
		}
	}
	return out, nil
}

type pendingDescription struct {
	Event      protocol.EventJSON
	EnqueuedAt time.Time
	Status     string
}

// pendingDescriptionStates returns alert-class work with both its folded public
// record and the first alert timestamp. Folded Event.At intentionally advances
// as corrections arrive; EnqueuedAt does not, so backlog age cannot be reset by
// an unrelated clip-pin amendment.
func (s *eventStore) pendingDescriptionStates(minAt time.Time) ([]pendingDescription, error) {
	records, err := s.readAllRecords()
	if err != nil {
		return nil, err
	}
	folded, order := foldByID(records)
	firstAlertAt := make(map[string]time.Time, len(folded))
	for i, ev := range records {
		key := foldKey(ev, i)
		if _, exists := firstAlertAt[key]; exists || !isAlertClass(ev) {
			continue
		}
		if at, parseErr := time.Parse(time.RFC3339Nano, ev.At); parseErr == nil {
			firstAlertAt[key] = at
		}
	}

	out := make([]pendingDescription, 0, len(folded))
	for _, key := range order {
		ev := folded[key]
		at, parseErr := time.Parse(time.RFC3339Nano, ev.At)
		if !isAlertClass(ev) || descriptionResolved(ev) {
			continue
		}
		enqueuedAt := firstAlertAt[key]
		if enqueuedAt.IsZero() && parseErr == nil {
			enqueuedAt = at
		}
		// Retention follows the requested footage, not the timestamp of the
		// newest folded correction. clip.t1 may precede a GONE alert by hours;
		// without it, the original alert time is the best available bound.
		retentionAt := enqueuedAt
		if clipAt, clipErr := time.Parse(time.RFC3339Nano, ev.Metadata[clipMetaT1]); clipErr == nil {
			retentionAt = clipAt
		}
		if !minAt.IsZero() && !retentionAt.IsZero() && retentionAt.Before(minAt) {
			continue
		}
		out = append(out, pendingDescription{Event: ev, EnqueuedAt: enqueuedAt, Status: descriptionStatus(ev)})
	}
	sort.SliceStable(out, func(i, j int) bool {
		ti, errI := time.Parse(time.RFC3339Nano, out[i].Event.At)
		tj, errJ := time.Parse(time.RFC3339Nano, out[j].Event.At)
		if (errI == nil) != (errJ == nil) {
			return errI == nil
		}
		return ti.After(tj)
	})
	return out, nil
}

// pendingDescriptions is the VLM sidecar's public work queue: alert-class
// events at or after minAt that lack a description, newest-first and folded by
// event_id. The enqueue timestamp stays internal to backlog metrics.
func (s *eventStore) pendingDescriptions(minAt time.Time) ([]protocol.EventJSON, error) {
	states, err := s.pendingDescriptionStates(minAt)
	if err != nil {
		return nil, err
	}
	out := make([]protocol.EventJSON, 0, len(states))
	for _, state := range states {
		out = append(out, state.Event)
	}
	return out, nil
}

// sortNewestFirst orders records newest-first by PARSED At (RFC3339Nano), not
// by string comparison — the nanosecond suffix makes lexical order wrong
// ("…00Z" sorts after the strictly-later "…00.5Z"). Unparseable timestamps sort
// last (they carry no ordering information).
func sortNewestFirst(records []protocol.EventJSON) {
	at := func(s string) (time.Time, bool) {
		t, err := time.Parse(time.RFC3339Nano, s)
		return t, err == nil
	}
	sort.SliceStable(records, func(i, j int) bool {
		ti, oki := at(records[i].At)
		tj, okj := at(records[j].At)
		if oki != okj {
			return oki // parseable before unparseable
		}
		return ti.After(tj)
	})
}

// appendAmendedDescription writes an amended record inheriting orig's identity
// and clip range, stamped with the description, and broadcasts it on the hub.
// It operates at the wire level (protocol.EventJSON) so it never has to
// reconstruct dwellfsm's StreamID struct from a string.
func appendAmendedDescription(
	ctx context.Context,
	store historyStore,
	hub *eventfeed.Hub,
	orig protocol.EventJSON,
	req descriptionRequest,
	now time.Time,
) (protocol.EventJSON, error) {
	md := make(map[string]string, len(orig.Metadata)+6)
	for k, v := range orig.Metadata {
		md[k] = v
	}
	md[descMetaText] = req.Description
	md[descMetaModel] = req.Model
	md[descMetaStatus] = descriptionStatusReady
	md[descMetaFailureReason] = "none"
	if req.Confidence != nil {
		md[descMetaConfidence] = strconvFloat(*req.Confidence)
	}
	if req.hasTamperAssessment() {
		md[descMetaTamperEvidence] = req.TamperEvidence
		md[descMetaTamperLikelihood] = strconvFloat(*req.TamperLikelihood)
		md[descMetaAlertValidity] = vlmAlertValidity(req.TamperEvidence, *req.TamperLikelihood)
	}
	if req.hasInteractionVerifier() {
		v := req.InteractionVerifier
		status := verifierStatus(v)
		md[descMetaVerifierSchema] = v.Schema
		md[descMetaVerifierEvidence] = v.Evidence
		md[descMetaVerifierLikelihood] = strconvFloat(v.Likelihood)
		md[descMetaVerifierStatus] = status
		md[descMetaVerifierModel] = req.Model
		md[descMetaVerifierPromptHash] = v.PromptSHA256
		md[descMetaVerifierEffect] = "post_alert_annotation_only"
		// A re-run without the block must not inherit an earlier run's values.
		for _, key := range []string{descMetaVerifierPDirect, descMetaVerifierEscalated,
			descMetaVerifierFrames, descMetaVerifierAttemptP, descMetaVerifierConfidence} {
			delete(md, key)
		}
		if v.hasConfidence() {
			md[descMetaVerifierPDirect] = strconvFloat(*v.PDirect)
			md[descMetaVerifierEscalated] = strconv.FormatBool(*v.Escalated)
			frames := make([]string, len(v.AttemptFrames))
			for i, n := range v.AttemptFrames {
				frames[i] = strconv.Itoa(n)
			}
			md[descMetaVerifierFrames] = strings.Join(frames, ",")
			if len(v.AttemptPDirect) > 0 {
				ps := make([]string, len(v.AttemptPDirect))
				for i, p := range v.AttemptPDirect {
					ps[i] = strconvFloat(p)
				}
				md[descMetaVerifierAttemptP] = strings.Join(ps, ",")
			}
			md[descMetaVerifierConfidence] = v.VerdictConfidence
		}
		if raw := md[interactionEvidenceKey]; raw != "" {
			var evidence interaction.EvidenceV1
			if json.Unmarshal([]byte(raw), &evidence) == nil && evidence.Schema == interaction.SchemaV1 {
				evidence.Verifier = interaction.VerifierEvidence{
					Schema: v.Schema, Status: status, Evidence: v.Evidence,
					Likelihood: &v.Likelihood, Model: req.Model,
					Provenance: map[string]string{"prompt_sha256": v.PromptSHA256},
					Effect:     "post_alert_annotation_only", OriginalDecisionUnchanged: true,
				}
				if v.hasConfidence() {
					evidence.Verifier.PDirect = v.PDirect
					evidence.Verifier.Escalated = v.Escalated
					evidence.Verifier.AttemptFrames = v.AttemptFrames
					evidence.Verifier.AttemptPDirect = v.AttemptPDirect
					evidence.Verifier.VerdictConfidence = v.VerdictConfidence
				}
				if updated, err := json.Marshal(evidence); err == nil {
					md[interactionEvidenceKey] = string(updated)
				}
			}
		}
	}

	amended := protocol.EventJSON{
		EventID:   orig.EventID,
		Kind:      orig.Kind,
		StreamID:  orig.StreamID,
		Metadata:  md,
		At:        now.UTC().Format(time.RFC3339Nano),
		EMA:       orig.EMA,
		Raw:       orig.Raw,
		Sequence:  orig.Sequence,
		ConfigRev: orig.ConfigRev,
	}

	// Persist the amendment (dedup-by-newest surfaces it on the next history read)
	// and broadcast it live. The store append is via the wire-level channel so the
	// description flows through the same background writer as every other record.
	if err := store.appendJSONDurable(ctx, amended); err != nil {
		return amended, err
	}
	if hub != nil {
		hub.Publish(amendedToEvent(amended, now))
	}
	return amended, nil
}

// appendDescriptionState persists a state-only amendment while preserving the
// event's original identity, clip, and evidence metadata. It is the same
// durable append-and-publish path as a successful description.
func appendDescriptionState(
	ctx context.Context,
	store historyStore,
	hub *eventfeed.Hub,
	orig protocol.EventJSON,
	status string,
	attempts int,
	failureReason string,
	model string,
	now time.Time,
) (protocol.EventJSON, error) {
	md := make(map[string]string, len(orig.Metadata)+4)
	for k, v := range orig.Metadata {
		md[k] = v
	}
	md[descMetaStatus] = status
	md[descMetaAttempts] = strconv.Itoa(attempts)
	md[descMetaFailureReason] = failureReason
	if model != "" {
		md[descMetaModel] = model
	}
	amended := protocol.EventJSON{
		EventID: orig.EventID, Kind: orig.Kind, StreamID: orig.StreamID,
		Metadata: md, At: now.UTC().Format(time.RFC3339Nano), EMA: orig.EMA,
		Raw: orig.Raw, Sequence: orig.Sequence, ConfigRev: orig.ConfigRev,
	}
	if err := store.appendJSONDurable(ctx, amended); err != nil {
		return amended, err
	}
	if hub != nil {
		hub.Publish(amendedToEvent(amended, now))
	}
	return amended, nil
}

func decodeDescriptionBody(w http.ResponseWriter, r *http.Request, dst any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxDescriptionBody)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return errors.New("invalid body: " + err.Error())
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return errors.New("invalid body: trailing data or body too large")
	}
	return nil
}

// servePatchDescriptionAttemptHandler durably records one failed attempt. The
// server increments the current count atomically with respect to the persisted
// event fold and selects retryable/failed from the caller's bounded budget.
func servePatchDescriptionAttemptHandler(s historyStore, hub *eventfeed.Hub) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		metrics, log := s.storeMetrics(), s.storeLog()
		eventID := strings.TrimSpace(r.PathValue("event_id"))
		if eventID == "" {
			if metrics != nil {
				metrics.descriptionAttemptInvalid.Add(1)
			}
			http.Error(w, "event_id is required", http.StatusBadRequest)
			return
		}
		var req descriptionAttemptRequest
		if err := decodeDescriptionBody(w, r, &req); err != nil {
			if metrics != nil {
				metrics.descriptionAttemptInvalid.Add(1)
			}
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := req.validate(); err != nil {
			if metrics != nil {
				metrics.descriptionAttemptInvalid.Add(1)
			}
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		descriptionMutationMu.Lock()
		defer descriptionMutationMu.Unlock()
		orig, ok := s.newestRecord(eventID)
		if !ok {
			if metrics != nil {
				metrics.descriptionAttemptNotFound.Add(1)
			}
			http.Error(w, "unknown event_id", http.StatusNotFound)
			return
		}
		if !isAlertClass(orig) {
			if metrics != nil {
				metrics.descriptionAttemptInvalid.Add(1)
			}
			http.Error(w, "event is not description eligible", http.StatusBadRequest)
			return
		}
		if descriptionResolved(orig) {
			if metrics != nil {
				metrics.descriptionAttemptInvalid.Add(1)
			}
			http.Error(w, "description work is already resolved", http.StatusConflict)
			return
		}
		attempts := descriptionAttempts(orig) + 1
		status := descriptionStatusRetryable
		if attempts >= req.MaxAttempts {
			status = descriptionStatusFailed
		}
		persistCtx, cancel := context.WithTimeout(r.Context(), descriptionPersistTimeout)
		amended, err := appendDescriptionState(persistCtx, s, hub, orig, status, attempts, req.FailureReason, req.Model, time.Now())
		cancel()
		if err != nil {
			if metrics != nil {
				metrics.descriptionAttemptPersistFailure.Add(1)
			}
			log.Warn("description_attempt_persist_failed", "event_id", eventID, "err", err.Error())
			http.Error(w, "history persistence unavailable; retry", http.StatusServiceUnavailable)
			return
		}
		if metrics != nil {
			if status == descriptionStatusFailed {
				metrics.descriptionAttemptFailed.Add(1)
			} else {
				metrics.descriptionAttemptRetryable.Add(1)
			}
		}
		log.Info("description_attempt_recorded", "event_id", eventID, "status", status, "attempts", attempts, "reason", req.FailureReason)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(amended)
	}
}

// serveRetryDescriptionHandler is the explicit operator reset. Only a terminal
// failed job can be reset; successful prose is never erased by this route.
func serveRetryDescriptionHandler(s historyStore, hub *eventfeed.Hub) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		metrics, log := s.storeMetrics(), s.storeLog()
		eventID := strings.TrimSpace(r.PathValue("event_id"))
		descriptionMutationMu.Lock()
		defer descriptionMutationMu.Unlock()
		orig, ok := s.newestRecord(eventID)
		if eventID == "" || !ok {
			if metrics != nil {
				metrics.descriptionManualRetryNotFound.Add(1)
			}
			http.Error(w, "unknown event_id", http.StatusNotFound)
			return
		}
		if hasDescription(orig) || orig.Metadata[descMetaStatus] != descriptionStatusFailed {
			if metrics != nil {
				metrics.descriptionManualRetryInvalid.Add(1)
			}
			http.Error(w, "only failed description work can be retried", http.StatusConflict)
			return
		}
		persistCtx, cancel := context.WithTimeout(r.Context(), descriptionPersistTimeout)
		amended, err := appendDescriptionState(persistCtx, s, hub, orig, descriptionStatusPending, 0, "none", orig.Metadata[descMetaModel], time.Now())
		cancel()
		if err != nil {
			if metrics != nil {
				metrics.descriptionManualRetryPersistFailure.Add(1)
			}
			log.Warn("description_manual_retry_persist_failed", "event_id", eventID, "err", err.Error())
			http.Error(w, "history persistence unavailable; retry", http.StatusServiceUnavailable)
			return
		}
		if metrics != nil {
			metrics.descriptionManualRetrySuccess.Add(1)
		}
		log.Info("description_manual_retry", "event_id", eventID)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(amended)
	}
}

// amendedToEvent builds the dwellfsm.Event the hub broadcasts from an amended
// wire record. The hub re-marshals via protocol.ToEventJSON (which derives the
// wire stream_id from the struct's StreamID), so the StreamID is resolved from
// the record's stream string — otherwise the live broadcast would carry the
// zero-value "/////" while history shows the real stream, two shapes for one
// event_id. Only alert-class events reach here, so their stream is one of the
// two known package streams.
func amendedToEvent(ev protocol.EventJSON, now time.Time) dwellfsm.Event {
	return dwellfsm.Event{
		At:        now,
		StreamID:  resolveStreamID(ev.StreamID),
		Kind:      kindFromWire(ev.Kind),
		Metadata:  ev.Metadata,
		EventID:   ev.EventID,
		EMAValue:  ev.EMA,
		RawValue:  ev.Raw,
		Sequence:  ev.Sequence,
		ConfigRev: ev.ConfigRev,
	}
	// Sequence and ConfigRev are carried through so the live SSE amendment matches
	// the folded history record for the same event_id (protocol.ToEventJSON copies
	// both verbatim — it assigns nothing).
}

// resolveStreamID maps a wire stream_id string back to the dwellfsm.StreamID
// struct so the SSE broadcast carries the same stream shape history does.
// Described events originate from the person or bike streams; an unrecognised
// string yields the person stream (the dominant alert source) rather than a
// zero value.
func resolveStreamID(wire string) dwellfsm.StreamID {
	switch wire {
	case bikeStreamID.String(), bikeStreamID.Key():
		return bikeStreamID
	default:
		return personStreamID
	}
}

// strconvFloat formats a confidence as a compact decimal string for metadata
// (map[string]string). -1 precision emits the shortest round-trippable form.
func strconvFloat(f float64) string {
	return strconv.FormatFloat(f, 'g', -1, 64)
}

// kindFromWire maps a wire kind token back to a dwellfsm.EventKind for the hub
// broadcast. Unknown tokens map to EventPresent (the alert-class events this
// path handles are all present/gone; present is the safe default).
func kindFromWire(k string) dwellfsm.EventKind {
	switch k {
	case protocol.KindGone:
		return dwellfsm.EventGone
	case protocol.KindAbsent:
		return dwellfsm.EventAbsent
	default:
		return dwellfsm.EventPresent
	}
}

// servePatchDescription handles PATCH /api/events/{event_id}/description.
func (s *eventStore) servePatchDescription(hub *eventfeed.Hub) http.HandlerFunc {
	return servePatchDescriptionHandler(s, hub)
}

// servePatchDescriptionHandler is the backend-independent PATCH handler body.
// It is shared by the JSONL and SQLite stores so the request
// validation, error taxonomy, ack contract, and response shape stay identical
// across engines by construction.
func servePatchDescriptionHandler(s historyStore, hub *eventfeed.Hub) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		metrics := s.storeMetrics()
		log := s.storeLog()
		eventID := r.PathValue("event_id")
		if strings.TrimSpace(eventID) == "" {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, "event_id is required", http.StatusBadRequest)
			return
		}

		var req descriptionRequest
		r.Body = http.MaxBytesReader(w, r.Body, maxDescriptionBody)
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, "invalid body: "+err.Error(), http.StatusBadRequest)
			return
		}
		if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, "invalid body: trailing data or body too large", http.StatusBadRequest)
			return
		}
		if err := req.validate(); err != nil {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		descriptionMutationMu.Lock()
		defer descriptionMutationMu.Unlock()

		orig, ok := s.newestRecord(eventID)
		if !ok {
			if metrics != nil {
				metrics.descriptionNotFound.Add(1)
			}
			http.Error(w, "unknown event_id", http.StatusNotFound)
			return
		}
		if req.hasTamperAssessment() && orig.Metadata["alert"] != alertTamper {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, "tamper assessment is only valid for tamper alerts", http.StatusBadRequest)
			return
		}
		if req.hasInteractionVerifier() && orig.Metadata["alert"] != alertInteraction {
			if metrics != nil {
				metrics.descriptionInvalid.Add(1)
			}
			http.Error(w, "interaction verifier is only valid for interaction_observed alerts", http.StatusBadRequest)
			return
		}

		retry := hasDescription(orig)
		persistCtx, cancelPersist := context.WithTimeout(r.Context(), descriptionPersistTimeout)
		amended, persistErr := appendAmendedDescription(persistCtx, s, hub, orig, req, time.Now())
		cancelPersist()
		if persistErr != nil {
			if metrics != nil {
				switch {
				case errors.Is(persistErr, errHistoryQueueFull):
					metrics.descriptionQueueFull.Add(1)
				case errors.Is(persistErr, errHistoryStopped):
					metrics.descriptionUnavailable.Add(1)
				default:
					metrics.descriptionPersistFailure.Add(1)
				}
			}
			// The caller can safely retry the same event ID. No SSE update is
			// published unless the correction was synced successfully.
			log.Warn("event_description_persist_failed", "event_id", eventID, "err", persistErr.Error())
			http.Error(w, "history persistence unavailable; retry", http.StatusServiceUnavailable)
			return
		}
		if metrics != nil {
			if retry {
				metrics.descriptionRetry.Add(1)
			} else {
				metrics.descriptionSuccess.Add(1)
			}
		}
		log.Info(
			"event_description_updated",
			"event_id", eventID,
			"model", req.Model,
			"len", len(req.Description),
		)

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if err := json.NewEncoder(w).Encode(amended); err != nil {
			log.Warn("description response encode failed", "err", err.Error())
		}
	}
}

// servePendingDescription handles GET /api/events/pending-description?since=.
func (s *eventStore) servePendingDescription(w http.ResponseWriter, r *http.Request) {
	servePendingDescriptionHandler(s, w, r)
}

// servePendingDescriptionHandler is the backend-independent pending-description
// handler body, shared by both stores for an identical response
// shape.
func servePendingDescriptionHandler(s historyStore, w http.ResponseWriter, r *http.Request) {
	// Default to the rolling clip-retention horizon. History remains available
	// for 30 days, but events older than the recorder's 24-hour window cannot be
	// described from video and must not inflate the actionable queue.
	since := time.Now().Add(-descriptionMaxAge)
	if v := r.URL.Query().Get("since"); v != "" {
		t, err := parseHistoryTime(v)
		if err != nil {
			http.Error(w, "invalid since (want RFC3339)", http.StatusBadRequest)
			return
		}
		since = t
	}

	events, err := s.pendingDescriptions(since)
	if err != nil {
		s.storeLog().Warn("pending description read failed", "err", err.Error())
		http.Error(w, "pending read error", http.StatusInternalServerError)
		return
	}
	if events == nil {
		events = []protocol.EventJSON{}
	}

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	if err := json.NewEncoder(w).Encode(events); err != nil {
		s.storeLog().Warn("pending description encode failed", "err", err.Error())
	}
}
