// eventfeed.go — bridges dwellfsm events into the event feed.
//
// The hub, SSE server and wire shape live in
// github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed. This file holds the
// per-machine stream identities and teeSink. Each Machine is built with
// dwellfsm.WithStreamID, so the library stamps StreamID and a deterministic
// EventID and the hub sink is a plain Hub.Publish.
package main

import (
	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/presence"
)

// Stream identities stamped onto each machine's events via
// dwellfsm.WithStreamID. The notifier — which knows what each machine watches —
// owns these identity values; the dwellfsm library does the stamping.
// Empty TrackID = zone-level (not per-track).
var (
	// ObjectClass stays "motorcycle" although both motorcycle classes feed the
	// bike machine: renaming it would change StreamID.Key() and every
	// deterministic EventID derived from it.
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
// eventfeed Hub. Hub.Publish is non-blocking (drop-newest per subscriber), so
// this satisfies MachineSink's non-blocking contract directly — no goroutine
// needed. Identity (StreamID, EventID) is already stamped on the event by the
// Machine's WithStreamID option, so this is a plain forward.
func hubSink(h *eventfeed.Hub) dwellfsm.MachineSink {
	return dwellfsm.MachineSinkFunc(h.Publish)
}
