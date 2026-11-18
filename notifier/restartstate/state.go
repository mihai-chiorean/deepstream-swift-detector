// Package restartstate defines the complete durable notifier state shared by
// the live process and deterministic temporal replay.
package restartstate

import (
	"fmt"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/interaction"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/observation"
)

type ZoneSpecAck struct {
	Schema        string `json:"schema"`
	Revision      int    `json:"revision"`
	ContentSHA256 string `json:"content_sha256"`
	CameraID      string `json:"camera_id"`
}

type PersonAlert struct {
	Present      bool      `json:"present"`
	PresentSince time.Time `json:"present_since,omitempty"`
	DueAt        time.Time `json:"due_at,omitempty"`
	SnoozedAtArm bool      `json:"snoozed_at_arm"`
	LastFired    time.Time `json:"last_fired,omitempty"`
}

type InteractionAlert struct {
	Engine           interaction.Snapshot `json:"engine"`
	FreezeUntil      time.Time            `json:"freeze_until,omitempty"`
	SnoozedCandidate bool                 `json:"snoozed_candidate"`
}

type Snapshot struct {
	ZoneSpec    ZoneSpecAck              `json:"zone_spec"`
	Bike        dwellfsm.MachineSnapshot `json:"bike"`
	Person      dwellfsm.MachineSnapshot `json:"person"`
	PersonAlert PersonAlert              `json:"person_alert"`
	Interaction InteractionAlert         `json:"interaction"`
	// MotorcycleObservation is present only when the validity-aware candidate
	// is authoritative. Shadow/off omit it to preserve the legacy checkpoint
	// contract and downgrade path.
	MotorcycleObservation *observation.ClassifierSnapshot `json:"motorcycle_observation,omitempty"`
}

// Validate checks all state invariants that do not depend on the receiving
// machines' configured StreamIDs. Call Machine.ValidateSnapshot separately for
// those identity checks before mutating live state.
func (snapshot Snapshot) Validate(savedAt time.Time) error {
	if err := validateMachineSnapshotVersion("bike", snapshot.Bike.Stream.Version); err != nil {
		return err
	}
	if err := validateMachineSnapshotVersion("person", snapshot.Person.Stream.Version); err != nil {
		return err
	}
	if !snapshot.Bike.Stream.SavedAt.Equal(savedAt) || !snapshot.Person.Stream.SavedAt.Equal(savedAt) {
		return fmt.Errorf("machine snapshot timestamps do not match envelope")
	}
	if err := ValidatePersonAlert(snapshot.PersonAlert); err != nil {
		return err
	}
	probe := interaction.NewEngine(interaction.DefaultConfig())
	if err := probe.RestoreSnapshot(snapshot.Interaction.Engine); err != nil {
		return fmt.Errorf("interaction snapshot: %w", err)
	}
	if snapshot.Interaction.SnoozedCandidate && !snapshot.Interaction.Engine.Active {
		return fmt.Errorf("snoozed interaction candidate is not active")
	}
	if snapshot.MotorcycleObservation != nil {
		if err := snapshot.MotorcycleObservation.Validate(); err != nil {
			return fmt.Errorf("motorcycle observation snapshot: %w", err)
		}
	}
	return nil
}

func validateMachineSnapshotVersion(name string, version int) error {
	switch version {
	case 1, 2:
		return nil
	default:
		return fmt.Errorf("%s machine snapshot uses unsupported version %d (supported: 1, 2)", name, version)
	}
}

func ValidatePersonAlert(snapshot PersonAlert) error {
	if snapshot.Present && (snapshot.PresentSince.IsZero() || snapshot.DueAt.IsZero() || snapshot.DueAt.Before(snapshot.PresentSince)) {
		return fmt.Errorf("person alert checkpoint has invalid active deadline")
	}
	if !snapshot.Present && (!snapshot.PresentSince.IsZero() || !snapshot.DueAt.IsZero()) {
		return fmt.Errorf("person alert checkpoint has inactive timer state")
	}
	return nil
}
