package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func confVerifier(evidence string, likelihood float64, p float64, escalated bool, frames []int, conf string) *interactionVerifierRequest {
	return &interactionVerifierRequest{
		Schema: interaction.VerifierSchemaV1, Evidence: evidence, Likelihood: likelihood,
		PromptSHA256: strings.Repeat("c", 64),
		PDirect:      &p, Escalated: &escalated, AttemptFrames: frames, VerdictConfidence: conf,
	}
}

func legacyVerifier(evidence string, likelihood float64) *interactionVerifierRequest {
	return &interactionVerifierRequest{
		Schema: interaction.VerifierSchemaV1, Evidence: evidence, Likelihood: likelihood,
		PromptSHA256: strings.Repeat("d", 64),
	}
}

func TestVerifierStatusMappingWithConfidenceFields(t *testing.T) {
	cases := []struct {
		name     string
		v        *interactionVerifierRequest
		expected string
	}{
		{"confident direct", confVerifier("direct", 0.97, 0.97, false, []int{8}, "confident"), alertValiditySupported},
		{"confident none", confVerifier("none", 0.04, 0.04, false, []int{8}, "confident"), alertValidityInvalidated},
		{"uncertain direct", confVerifier("direct", 0.6, 0.6, true, []int{8, 16}, "uncertain"), alertValidityUnresolved},
		{"uncertain none", confVerifier("none", 0.3, 0.3, true, []int{8, 16}, "uncertain"), alertValidityUnresolved},
		{"confident ambiguous", confVerifier("ambiguous", 0.05, 0.05, false, []int{8}, "confident"), alertValidityUnresolved},
		// The old bands would call these unresolved (direct below 0.75) or
		// invalidated (none at 0.2); the worker's own call now decides.
		{"confident direct at 0.6 is supported, not unresolved", confVerifier("direct", 0.6, 0.6, true, []int{8, 16}, "confident"), alertValiditySupported},
		{"uncertain none at 0.15 is unresolved, not invalidated", confVerifier("none", 0.15, 0.15, true, []int{8, 16}, "uncertain"), alertValidityUnresolved},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := (descriptionRequest{Description: "d", Model: "m", InteractionVerifier: tc.v}).validate(); err != nil {
				t.Fatalf("valid request rejected: %v", err)
			}
			if got := verifierStatus(tc.v); got != tc.expected {
				t.Fatalf("status=%q want %q", got, tc.expected)
			}
		})
	}
}

func TestVerifierStatusLegacyPathIsUnchanged(t *testing.T) {
	cases := []struct {
		evidence   string
		likelihood float64
		expected   string
	}{
		{"none", 0.0, alertValidityInvalidated}, {"none", 0.25, alertValidityInvalidated},
		{"none", 0.26, alertValidityUnresolved}, {"direct", 0.75, alertValiditySupported},
		{"direct", 0.74, alertValidityUnresolved}, {"ambiguous", 0.5, alertValidityUnresolved},
		{"ambiguous", 0.0, alertValidityUnresolved}, {"direct", 1.0, alertValiditySupported},
		{"none", 0.9, alertValidityUnresolved},
	}
	for _, tc := range cases {
		v := legacyVerifier(tc.evidence, tc.likelihood)
		if got := verifierStatus(v); got != tc.expected {
			t.Errorf("%s/%.2f: status=%q want %q", tc.evidence, tc.likelihood, got, tc.expected)
		}
		if got := vlmAlertValidity(tc.evidence, tc.likelihood); got != tc.expected {
			t.Errorf("vlmAlertValidity %s/%.2f changed: %q", tc.evidence, tc.likelihood, got)
		}
	}
}

func TestVerifierConfidenceValidation(t *testing.T) {
	ok := func() *interactionVerifierRequest {
		return confVerifier("direct", 0.9, 0.9, true, []int{8, 16}, "confident")
	}
	bad := map[string]func(v *interactionVerifierRequest){
		"missing p_direct":      func(v *interactionVerifierRequest) { v.PDirect = nil },
		"missing escalated":     func(v *interactionVerifierRequest) { v.Escalated = nil },
		"missing frames":        func(v *interactionVerifierRequest) { v.AttemptFrames = nil },
		"missing confidence":    func(v *interactionVerifierRequest) { v.VerdictConfidence = "" },
		"p above 1":             func(v *interactionVerifierRequest) { p := 1.01; v.PDirect = &p },
		"p below 0":             func(v *interactionVerifierRequest) { p := -0.01; v.PDirect = &p },
		"unknown confidence":    func(v *interactionVerifierRequest) { v.VerdictConfidence = "sure" },
		"too many attempts":     func(v *interactionVerifierRequest) { v.AttemptFrames = []int{8, 16, 8, 16, 8} },
		"frame count too small": func(v *interactionVerifierRequest) { v.AttemptFrames = []int{1, 16} },
		"frame count too large": func(v *interactionVerifierRequest) { v.AttemptFrames = []int{8, 65} },
		"escalated mismatch":    func(v *interactionVerifierRequest) { e := false; v.Escalated = &e },
		"attempt p count":       func(v *interactionVerifierRequest) { v.AttemptPDirect = []float64{0.3} },
		"attempt p above 1":     func(v *interactionVerifierRequest) { v.AttemptPDirect = []float64{0.3, 1.5} },
		"attempt p alone": func(v *interactionVerifierRequest) {
			*v = *legacyVerifier("direct", 0.9)
			v.AttemptPDirect = []float64{0.3}
		},
	}
	if err := (descriptionRequest{Description: "d", Model: "m", InteractionVerifier: ok()}).validate(); err != nil {
		t.Fatalf("valid rejected: %v", err)
	}
	withP := ok()
	withP.AttemptPDirect = []float64{0.3, 0.9}
	if err := (descriptionRequest{Description: "d", Model: "m", InteractionVerifier: withP}).validate(); err != nil {
		t.Fatalf("valid attempt_p_direct rejected: %v", err)
	}
	for name, mutate := range bad {
		v := ok()
		mutate(v)
		if err := (descriptionRequest{Description: "d", Model: "m", InteractionVerifier: v}).validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func interactionOrig(t *testing.T, at time.Time) protocol.EventJSON {
	t.Helper()
	evidence := interaction.EvidenceV1{
		Schema: interaction.SchemaV1, Candidate: interaction.CandidatePersonBike,
		CandidateObserved: true, Decision: interaction.DecisionInteractionObserved,
		DecisionBasis: []string{"proximity", "temporal_relation"},
		Verifier:      interaction.VerifierEvidence{Schema: interaction.VerifierSchemaV1, Status: "pending", Effect: "post_alert_annotation_only", OriginalDecisionUnchanged: true},
	}
	raw, err := json.Marshal(evidence)
	if err != nil {
		t.Fatal(err)
	}
	return alertRecord("interaction-1", alertInteraction, at, map[string]string{interactionEvidenceKey: string(raw)})
}

func TestVerifierAmendmentStoresConfidenceFieldsAndClearsThemOnLegacyRerun(t *testing.T) {
	at := time.Date(2026, 11, 3, 12, 0, 0, 0, time.UTC)
	orig := interactionOrig(t, at)
	store := newDrainingStore(t, []protocol.EventJSON{orig})
	req := descriptionRequest{Description: "A cover was lifted.", Model: "qwen3.5-4b",
		InteractionVerifier: confVerifier("direct", 0.6, 0.6, true, []int{8, 16}, "uncertain")}
	req.InteractionVerifier.AttemptPDirect = []float64{0.3, 0.9}
	amended, err := appendAmendedDescription(context.Background(), store, nil, orig, req, at.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		descMetaVerifierStatus: alertValidityUnresolved, descMetaVerifierPDirect: "0.6",
		descMetaVerifierEscalated: "true", descMetaVerifierFrames: "8,16",
		descMetaVerifierConfidence: "uncertain", descMetaVerifierEvidence: "direct",
		descMetaVerifierLikelihood: "0.6", descMetaVerifierAttemptP: "0.3,0.9",
	}
	for k, v := range want {
		if amended.Metadata[k] != v {
			t.Errorf("%s=%q want %q", k, amended.Metadata[k], v)
		}
	}
	var ev interaction.EvidenceV1
	if err := json.Unmarshal([]byte(amended.Metadata[interactionEvidenceKey]), &ev); err != nil {
		t.Fatal(err)
	}
	if ev.Verifier.PDirect == nil || *ev.Verifier.PDirect != 0.6 || ev.Verifier.Escalated == nil || !*ev.Verifier.Escalated ||
		fmt.Sprint(ev.Verifier.AttemptFrames) != "[8 16]" || fmt.Sprint(ev.Verifier.AttemptPDirect) != "[0.3 0.9]" ||
		ev.Verifier.VerdictConfidence != "uncertain" ||
		ev.Verifier.Status != alertValidityUnresolved || !ev.Verifier.OriginalDecisionUnchanged {
		t.Fatalf("embedded verifier=%+v", ev.Verifier)
	}

	// A later legacy-format result (e.g. the 0.8B backend) must not inherit the
	// confidence fields and must use the likelihood bands.
	rerun := descriptionRequest{Description: "retry", Model: "qwen3.5-0.8b", InteractionVerifier: legacyVerifier("direct", 0.9)}
	again, err := appendAmendedDescription(context.Background(), store, nil, amended, rerun, at.Add(2*time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{descMetaVerifierPDirect, descMetaVerifierEscalated, descMetaVerifierFrames,
		descMetaVerifierAttemptP, descMetaVerifierConfidence} {
		if _, present := again.Metadata[k]; present {
			t.Errorf("stale %s survived a legacy re-run", k)
		}
	}
	if again.Metadata[descMetaVerifierStatus] != alertValiditySupported {
		t.Fatalf("legacy status=%q", again.Metadata[descMetaVerifierStatus])
	}
	if strings.Contains(again.Metadata[interactionEvidenceKey], "p_direct") {
		t.Fatalf("legacy embedded verifier gained confidence fields: %s", again.Metadata[interactionEvidenceKey])
	}
}

// TestSQLiteVerifierConfidenceRoundTripAndOldRecords exercises the PATCH
// contract and the history API over SQLite. Verifier results live in the
// folded metadata JSON, so no SQL schema change is needed (and none is made):
// new keys ride the existing column and records without them read back
// unchanged.
func TestSQLiteVerifierConfidenceRoundTripAndOldRecords(t *testing.T) {
	s := newSQLiteTestStore(t)
	base := time.Now().UTC().Add(-10 * time.Minute)
	newRec := interactionOrig(t, base)
	newRec.EventID = "interaction-new"
	oldRec := interactionOrig(t, base.Add(time.Second))
	oldRec.EventID = "interaction-old"
	s.appendJSON(newRec)
	s.appendJSON(oldRec)
	// A record verified without the confidence block, written straight into history.
	s.appendJSON(protocol.EventJSON{EventID: "interaction-old", Kind: protocol.KindPresent,
		StreamID: personStreamID.String(), At: base.Add(time.Minute).Format(time.RFC3339Nano),
		Metadata: map[string]string{
			descMetaText: "old description", descMetaVerifierSchema: interaction.VerifierSchemaV1,
			descMetaVerifierEvidence: "direct", descMetaVerifierLikelihood: "0.8",
			descMetaVerifierStatus: "supported", descMetaVerifierPromptHash: strings.Repeat("e", 64),
		}})
	waitSQLiteDrained(t, s)

	srv := patchServer(t, s, nil)
	body := `{"description":"A cover was lifted.","model":"qwen3.5-4b","interaction_verifier":{` +
		`"schema":"swift-edge-vision.interaction-verifier/v1","evidence":"direct","likelihood":0.97,` +
		`"prompt_sha256":"` + strings.Repeat("a", 64) + `","p_direct":0.97,"escalated":false,` +
		`"attempt_frames":[8],"verdict_confidence":"confident"}}`
	if resp, out := doPatch(t, srv, "interaction-new", body); resp.StatusCode != 200 {
		t.Fatalf("PATCH status=%d body=%s", resp.StatusCode, out)
	}
	// Partial block is rejected over HTTP too.
	partial := `{"description":"x","model":"m","interaction_verifier":{"schema":"swift-edge-vision.interaction-verifier/v1",` +
		`"evidence":"direct","likelihood":0.9,"prompt_sha256":"` + strings.Repeat("a", 64) + `","p_direct":0.9}}`
	if resp, _ := doPatch(t, srv, "interaction-new", partial); resp.StatusCode != 400 {
		t.Fatalf("partial block status=%d, want 400", resp.StatusCode)
	}
	waitSQLiteDrained(t, s)

	events := serveHistoryJSON(t, s, "/api/events/history?since="+base.Add(-time.Hour).Format(time.RFC3339))
	byID := map[string]protocol.EventJSON{}
	for _, e := range events {
		byID[e.EventID] = e
	}
	n, o := byID["interaction-new"].Metadata, byID["interaction-old"].Metadata
	for k, v := range map[string]string{
		descMetaVerifierStatus: alertValiditySupported, descMetaVerifierPDirect: "0.97",
		descMetaVerifierEscalated: "false", descMetaVerifierFrames: "8", descMetaVerifierConfidence: "confident",
	} {
		if n[k] != v {
			t.Errorf("API %s=%q want %q", k, n[k], v)
		}
	}
	// Old record: untouched, no new keys, same status.
	if o[descMetaVerifierStatus] != "supported" || o[descMetaVerifierLikelihood] != "0.8" || o[descMetaText] != "old description" {
		t.Fatalf("old record changed: %v", o)
	}
	for _, k := range []string{descMetaVerifierPDirect, descMetaVerifierEscalated, descMetaVerifierFrames,
		descMetaVerifierAttemptP, descMetaVerifierConfidence} {
		if _, present := o[k]; present {
			t.Errorf("old record gained %s", k)
		}
	}
	// A legacy-format PATCH through the same path keeps the band rule.
	legacy := `{"description":"legacy","model":"qwen3.5-0.8b","interaction_verifier":{` +
		`"schema":"swift-edge-vision.interaction-verifier/v1","evidence":"direct","likelihood":0.7,"prompt_sha256":"` +
		strings.Repeat("a", 64) + `"}}`
	if resp, out := doPatch(t, srv, "interaction-old", legacy); resp.StatusCode != 200 {
		t.Fatalf("legacy PATCH status=%d body=%s", resp.StatusCode, out)
	}
	waitSQLiteDrained(t, s)
	events = serveHistoryJSON(t, s, "/api/events/history?since="+base.Add(-time.Hour).Format(time.RFC3339))
	for _, e := range events {
		if e.EventID == "interaction-old" && e.Metadata[descMetaVerifierStatus] != alertValidityUnresolved {
			t.Fatalf("legacy direct/0.7 status=%q, want unresolved (band rule)", e.Metadata[descMetaVerifierStatus])
		}
	}
	s.Stop()
}
