package observation

import (
	"errors"
	"fmt"
)

const ClassifierSnapshotVersion = 1

// ClassifierSnapshot is the minimum state needed to preserve a visibility
// decision across a short notifier restart. The outer notifier checkpoint
// binds the exact classifier configuration hash; this value contains no
// configuration and is emitted only while the candidate is authoritative.
type ClassifierSnapshot struct {
	Version            int     `json:"version"`
	HaveSequence       bool    `json:"have_sequence"`
	LastFrame          int64   `json:"last_frame"`
	LastPTSNS          int64   `json:"last_pts_ns"`
	HaveTrusted        bool    `json:"have_trusted"`
	TrustedTrackID     string  `json:"trusted_track_id,omitempty"`
	TrustedBBox        BBox    `json:"trusted_bbox"`
	TrustedIndicator   float64 `json:"trusted_indicator"`
	TrustedFrame       int64   `json:"trusted_frame"`
	ClearViewFrames    int     `json:"clear_view_frames"`
	TrustedSeenInZone  bool    `json:"trusted_seen_in_zone"`
	DepartureConfirmed bool    `json:"departure_confirmed"`
}

func (c *Classifier) Snapshot() ClassifierSnapshot {
	if c == nil {
		return ClassifierSnapshot{}
	}
	return ClassifierSnapshot{
		Version:      ClassifierSnapshotVersion,
		HaveSequence: c.haveSequence, LastFrame: c.lastFrame, LastPTSNS: c.lastPTSNS,
		HaveTrusted: c.haveTrusted, TrustedTrackID: c.trustedTrackID,
		TrustedBBox: c.trustedBBox, TrustedIndicator: c.trustedIndicator,
		TrustedFrame: c.trustedFrame, ClearViewFrames: c.clearViewFrames,
		TrustedSeenInZone: c.trustedSeenInZone, DepartureConfirmed: c.departureConfirmed,
	}
}

func (snapshot ClassifierSnapshot) Validate() error {
	if snapshot.Version != ClassifierSnapshotVersion {
		return fmt.Errorf("observation: unsupported classifier snapshot version %d", snapshot.Version)
	}
	if !snapshot.HaveSequence && (snapshot.LastFrame != 0 || snapshot.LastPTSNS != 0) {
		return errors.New("observation: classifier snapshot has sequence values without sequence state")
	}
	if snapshot.HaveSequence && (snapshot.LastFrame < 0 || snapshot.LastPTSNS < 0) {
		return errors.New("observation: classifier snapshot sequence values must be non-negative")
	}
	if snapshot.ClearViewFrames < 0 {
		return errors.New("observation: classifier snapshot clear-view count must be non-negative")
	}
	if !snapshot.HaveTrusted {
		if snapshot.TrustedTrackID != "" || snapshot.TrustedBBox != (BBox{}) || snapshot.TrustedIndicator != 0 ||
			snapshot.TrustedFrame != 0 || snapshot.ClearViewFrames != 0 || snapshot.TrustedSeenInZone || snapshot.DepartureConfirmed {
			return errors.New("observation: classifier snapshot has trusted state without a trusted track")
		}
		return nil
	}
	if !snapshot.HaveSequence {
		return errors.New("observation: trusted classifier snapshot has no sequence state")
	}
	if snapshot.TrustedTrackID == "" || !snapshot.TrustedBBox.valid() {
		return errors.New("observation: trusted classifier snapshot has invalid identity or geometry")
	}
	if !finite(snapshot.TrustedIndicator) || snapshot.TrustedIndicator < 0 || snapshot.TrustedIndicator > 1 {
		return errors.New("observation: trusted classifier snapshot indicator must be within [0,1]")
	}
	if snapshot.TrustedFrame < 0 || snapshot.TrustedFrame > snapshot.LastFrame {
		return errors.New("observation: trusted classifier snapshot frame is outside sequence bounds")
	}
	if snapshot.DepartureConfirmed && (!snapshot.TrustedSeenInZone || snapshot.TrustedIndicator != 0) {
		return errors.New("observation: confirmed departure lacks an in-zone zero-indicator trajectory")
	}
	if snapshot.ClearViewFrames > 0 && (!snapshot.TrustedSeenInZone || snapshot.DepartureConfirmed) {
		return errors.New("observation: clear-view evidence has inconsistent trusted state")
	}
	return nil
}

func (c *Classifier) RestoreSnapshot(snapshot ClassifierSnapshot) error {
	if c == nil {
		return errors.New("observation: restore nil classifier")
	}
	if err := snapshot.Validate(); err != nil {
		return err
	}
	c.haveSequence = snapshot.HaveSequence
	c.lastFrame = snapshot.LastFrame
	c.lastPTSNS = snapshot.LastPTSNS
	c.haveTrusted = snapshot.HaveTrusted
	c.trustedTrackID = snapshot.TrustedTrackID
	c.trustedBBox = snapshot.TrustedBBox
	c.trustedIndicator = snapshot.TrustedIndicator
	c.trustedFrame = snapshot.TrustedFrame
	c.clearViewFrames = snapshot.ClearViewFrames
	c.trustedSeenInZone = snapshot.TrustedSeenInZone
	c.departureConfirmed = snapshot.DepartureConfirmed
	return nil
}
