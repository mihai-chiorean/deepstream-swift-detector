// Package eventfeed is the drop-newest fan-out broadcaster and SSE server for
// the dwellfsm event feed (GET /api/events/stream). It is model-blind by
// construction: it transports dwellfsm.Event transitions to N dashboard
// subscribers without knowing what any event means.
//
// The Hub decouples the (single-goroutine) pipeline → dwellfsm loop from the N
// HTTP SSE subscribers the dashboard connects. Every dwellfsm.Event the FSMs
// emit is published to the Hub, and the Hub fans it out to each registered
// subscriber channel.
//
// Drop policy: DROP-NEWEST per subscriber. Each subscriber owns a bounded
// buffered channel. Publish() does a non-blocking send; if a subscriber's
// buffer is full (a slow/stalled HTTP client that isn't draining), the event
// is dropped FOR THAT SUBSCRIBER ONLY and a per-subscriber drop counter is
// incremented. Publish never blocks and never allocates an unbounded queue, so
// a slow client can never stall the FSM loop or starve other subscribers.
//
// Why drop-newest and not drop-oldest: the event feed is a notification stream,
// not a video frame stream. Each event (present/absent/gone) is independently
// meaningful and order matters to a live dashboard; silently evicting an
// already-buffered earlier event to make room would reorder/lose semantically
// distinct transitions. With a full buffer the honest signal is "this client
// fell behind" — we drop the new event and let the client catch up on the next
// one it can take. v1 is live-only (no replay), so a dropped event is simply
// not shown; the dashboard recovers on the next transition.
package eventfeed

import (
	"sync"
	"sync/atomic"

	"github.com/mihai-chiorean/dwellfsm"
)

// hubSubBuffer is the per-subscriber channel buffer depth. Sized so a brief
// client stall (a few events queued behind a slow write) is absorbed without
// dropping, while keeping the worst-case retained memory per subscriber tiny.
const hubSubBuffer = 16

// subscription is a single registered subscriber's delivery channel plus its
// drop bookkeeping. ch is owned by the subscriber goroutine for reads; the Hub
// is the sole sender and the sole closer.
type subscription struct {
	ch      chan dwellfsm.Event
	dropped atomic.Uint64
}

// Hub is an in-process fan-out broadcaster. It is safe for concurrent use:
// Publish runs on the FSM loop goroutine while Subscribe/Unsubscribe run on
// HTTP handler goroutines.
type Hub struct {
	mu   sync.RWMutex
	subs map[*subscription]struct{}

	// published and totalDropped are process-lifetime counters for /healthz
	// style introspection and tests. Updated via atomics, no lock.
	published    atomic.Uint64
	totalDropped atomic.Uint64
}

// NewHub returns an empty Hub ready to accept subscribers.
func NewHub() *Hub {
	return &Hub{subs: make(map[*subscription]struct{})}
}

// Subscribe registers a new subscriber and returns its receive-only channel
// plus a cancel func that unregisters it and closes the channel. The cancel
// func is idempotent. The caller MUST invoke cancel (e.g. via defer) when it
// stops reading, otherwise the subscription leaks.
//
// The returned channel is closed by cancel; a ranging reader observes the close
// and exits cleanly.
func (h *Hub) Subscribe() (<-chan dwellfsm.Event, func()) {
	sub := &subscription{ch: make(chan dwellfsm.Event, hubSubBuffer)}

	h.mu.Lock()
	h.subs[sub] = struct{}{}
	h.mu.Unlock()

	var once sync.Once
	cancel := func() {
		once.Do(func() {
			h.mu.Lock()
			if _, ok := h.subs[sub]; ok {
				delete(h.subs, sub)
				close(sub.ch)
			}
			h.mu.Unlock()
		})
	}
	return sub.ch, cancel
}

// Publish fans e out to all current subscribers. Non-blocking per subscriber:
// on a full buffer the event is dropped for that subscriber (drop-newest) and
// its drop counter is incremented. Publish never blocks.
//
// Publish is called on the FSM loop goroutine. It takes a read lock so multiple
// publishes never race the map; Subscribe/Unsubscribe take the write lock.
func (h *Hub) Publish(e dwellfsm.Event) {
	h.published.Add(1)
	h.mu.RLock()
	defer h.mu.RUnlock()
	for sub := range h.subs {
		select {
		case sub.ch <- e:
		default:
			sub.dropped.Add(1)
			h.totalDropped.Add(1)
		}
	}
}

// SubscriberCount returns the number of currently registered subscribers.
func (h *Hub) SubscriberCount() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return len(h.subs)
}

// Published returns the lifetime count of Publish calls.
func (h *Hub) Published() uint64 { return h.published.Load() }

// TotalDropped returns the lifetime count of per-subscriber drops across all
// subscribers (a single Publish to N stalled subscribers counts N drops).
func (h *Hub) TotalDropped() uint64 { return h.totalDropped.Load() }
