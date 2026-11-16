// eventfeed.go — bridges dwellfsm events into the shared edgelink event feed.
//
// The fan-out Hub, the SSE server, and the JSON wire shape now live in
// github.com/mihai-chiorean/edgelink/eventfeed (extracted from this code; same
// wire shape). The notifier keeps only the product-specific glue here:
//
//   - the per-machine stream identities (what each Machine watches), and
//   - teeSink, which composes the notifier's ntfy sink with the hub sink so
//     every event reaches BOTH the ntfy path AND the local SSE feed.
//
// Identity is no longer hand-stamped: each Machine is constructed with
// dwellfsm.WithStreamID (see buildMachines in main.go), so the library stamps
// StreamID + a deterministic EventID on every emitted event. The hub sink is
// therefore a plain Hub.Publish — no manual StreamID/EventID computation.
package main

import (
	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/edgelink/eventfeed"
	"github.com/mihai-chiorean/swift-edge-vision/notifier/presence"
)

// Stream identities stamped onto each machine's events via
// dwellfsm.WithStreamID. The notifier — which knows what each machine watches —
// owns these identity values; the dwellfsm library does the stamping.
// Empty TrackID = zone-level (not per-track).
var (
	// ObjectClass "motorcycle" intentionally kept unchanged after the 10→11 class split.
	// Changing it would alter StreamID.Key() and break the deterministic EventID hash,
	// invalidating any dashboard filters or stored event references keyed on the old value.
	// The bike machine now feeds on BOTH covered_motorcycle (class 0) and
	// uncovered_motorcycle (class 1) via isBikeClass() — but the zone/stream identity
	// remains "motorcycle" for backward compatibility with the dashboard and notifier filters.
	// If a rename is ever needed, treat it as a breaking schema migration with a cutover plan.
	bikeStreamID   = presence.BikeStreamID
	personStreamID = presence.PersonStreamID
)

// teeSink returns a MachineSink that delivers each event to every provided sink
// in order. It is the synchronous single-Machine analogue of dwellfsm.FanOut,
// which operates on the context-aware Sink interface. nil sinks are skipped.
func teeSink(sinks ...dwellfsm.MachineSink) dwellfsm.MachineSink {
	return dwellfsm.MachineSinkFunc(func(e dwellfsm.Event) {
		for _, s := range sinks {
			if s != nil {
				s.OnEvent(e)
			}
		}
	})
}

// hubSink returns a MachineSink that publishes each event to the shared
// edgelink Hub. Hub.Publish is non-blocking (drop-newest per subscriber), so
// this satisfies MachineSink's non-blocking contract directly — no goroutine
// needed. Identity (StreamID, EventID) is already stamped on the event by the
// Machine's WithStreamID option, so this is a plain forward.
func hubSink(h *eventfeed.Hub) dwellfsm.MachineSink {
	return dwellfsm.MachineSinkFunc(h.Publish)
}
