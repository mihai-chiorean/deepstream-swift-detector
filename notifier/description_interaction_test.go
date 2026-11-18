package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

func TestInteractionVerifierRequestValidation(t *testing.T) {
	valid := descriptionRequest{
		Description: "direct cover handling was visible", Model: "qwen3.5-0.8b",
		InteractionVerifier: &interactionVerifierRequest{
			Schema: interaction.VerifierSchemaV1, Evidence: "direct", Likelihood: .91,
			PromptSHA256: strings.Repeat("a", 64),
		},
	}
	if err := valid.validate(); err != nil {
		t.Fatalf("valid request rejected: %v", err)
	}
	invalid := valid
	copy := *valid.InteractionVerifier
	invalid.InteractionVerifier = &copy
	invalid.InteractionVerifier.Schema = "unversioned"
	if err := invalid.validate(); err == nil {
		t.Fatal("unversioned verifier accepted")
	}
}

func TestInteractionVerifierAmendmentPreservesOriginalDecision(t *testing.T) {
	at := time.Date(2026, 8, 1, 12, 0, 0, 0, time.UTC)
	evidence := interaction.EvidenceV1{
		Schema: interaction.SchemaV1, Candidate: interaction.CandidatePersonBike,
		CandidateObserved: true, Decision: interaction.DecisionInteractionObserved,
		DecisionBasis: []string{"proximity", "temporal_relation", "local_bike_or_cover_change"},
		Episode:       interaction.EpisodeEvidence{StartedAt: at.Add(-3 * time.Second), DecidedAt: at, DurationSeconds: 3},
		Proximity:     interaction.ProximityEvidence{Observed: true, SampleCount: 6},
		Temporal:      interaction.TemporalEvidence{MinimumSatisfied: true, NearSeconds: 3},
		LocalChange:   interaction.LocalChangeEvidence{Observed: true, ClassBefore: "covered_motorcycle", ClassAfter: "uncovered_motorcycle", MinimumIoU: 1},
		Verifier:      interaction.VerifierEvidence{Schema: interaction.VerifierSchemaV1, Status: "pending", Effect: "post_alert_annotation_only", OriginalDecisionUnchanged: true},
	}
	raw, err := json.Marshal(evidence)
	if err != nil {
		t.Fatal(err)
	}
	orig := alertRecord("interaction-1", alertInteraction, at, map[string]string{interactionEvidenceKey: string(raw)})
	store := newDrainingStore(t, []protocol.EventJSON{orig})
	req := descriptionRequest{
		Description: "sampled frames did not show direct contact", Model: "qwen3.5-0.8b",
		InteractionVerifier: &interactionVerifierRequest{
			Schema: interaction.VerifierSchemaV1, Evidence: "none", Likelihood: .08,
			PromptSHA256: strings.Repeat("b", 64),
		},
	}
	amended, err := appendAmendedDescription(context.Background(), store, nil, orig, req, at.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if amended.Metadata[descMetaVerifierStatus] != alertValidityInvalidated {
		t.Fatalf("status=%q", amended.Metadata[descMetaVerifierStatus])
	}
	var updated interaction.EvidenceV1
	if err := json.Unmarshal([]byte(amended.Metadata[interactionEvidenceKey]), &updated); err != nil {
		t.Fatal(err)
	}
	if updated.Decision != interaction.DecisionInteractionObserved || !updated.Verifier.OriginalDecisionUnchanged {
		t.Fatalf("original decision changed: %+v", updated)
	}
}

func TestInteractionIsAlertClass(t *testing.T) {
	if !isAlertClass(alertRecord("i", alertInteraction, time.Now(), nil)) {
		t.Fatal("interaction alert omitted from description queue")
	}
}
