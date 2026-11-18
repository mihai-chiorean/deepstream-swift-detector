package eventfeed

import (
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

func testEvent(seq uint64, kind dwellfsm.EventKind) dwellfsm.Event {
	return dwellfsm.Event{
		At:       time.Unix(1700000000, 0).UTC(),
		Kind:     kind,
		Sequence: seq,
		EMAValue: 0.42,
		RawValue: 0.5,
	}
}

// Multiple subscribers each receive a published event.
func TestHub_FanOutToAllSubscribers(t *testing.T) {
	h := NewHub()
	const n = 4
	chans := make([]<-chan dwellfsm.Event, n)
	cancels := make([]func(), n)
	for i := range chans {
		chans[i], cancels[i] = h.Subscribe()
	}
	defer func() {
		for _, c := range cancels {
			c()
		}
	}()

	if got := h.SubscriberCount(); got != n {
		t.Fatalf("SubscriberCount = %d, want %d", got, n)
	}

	want := testEvent(1, dwellfsm.EventGone)
	h.Publish(want)

	for i, ch := range chans {
		select {
		case got := <-ch:
			if got.Sequence != want.Sequence || got.Kind != want.Kind {
				t.Fatalf("subscriber %d got %+v, want seq=%d kind=%v", i, got, want.Sequence, want.Kind)
			}
		case <-time.After(time.Second):
			t.Fatalf("subscriber %d did not receive event", i)
		}
	}
	if got := h.Published(); got != 1 {
		t.Fatalf("Published = %d, want 1", got)
	}
}

// A slow/stalled subscriber (never drains) must not block the publisher or
// other subscribers, and a subscriber that IS actively read must not be
// starved. Drop-newest policy: once a stalled subscriber's buffer fills,
// further events are dropped for that subscriber only, and counted.
//
// Both invariants are checked deterministically, without relying on goroutine
// scheduling luck:
//
//   - Invariant 1 (publish never blocks): with only a stalled subscriber
//     present, publishing far past the buffer depth must complete well within
//     a generous deadline. Publish's non-blocking send guarantees this
//     regardless of scheduler interleaving; the deadline only catches a
//     regression that reintroduced a blocking send.
//
//   - Invariant 2 (active reader is not starved): the healthy subscriber is
//     drained in lockstep with each publish on the same goroutine. Because its
//     buffer is emptied between every send, it can never overflow, so a
//     kept-up subscriber drops nothing and receives ALL published events. This
//     is fully deterministic — there is no concurrent drainer to lose the race.
func TestHub_SlowSubscriberDoesNotBlock(t *testing.T) {
	const total = hubSubBuffer + 50

	// Invariant 1: publish never blocks on a stalled subscriber.
	t.Run("stalled subscriber does not block publish", func(t *testing.T) {
		h := NewHub()

		// Stalled subscriber: subscribe but never read during the publish loop.
		stalled, stalledCancel := h.Subscribe()
		defer stalledCancel()

		// Publish well past the buffer depth from a goroutine. If Publish
		// blocked on the stalled subscriber this would hang and the deadline
		// below would fire.
		pubDone := make(chan struct{})
		go func() {
			defer close(pubDone)
			for i := 0; i < total; i++ {
				h.Publish(testEvent(uint64(i), dwellfsm.EventPresent))
			}
		}()

		select {
		case <-pubDone:
		case <-time.After(2 * time.Second):
			// Regression path: a blocking Publish would still hold the Hub's
			// read lock while stuck sending to the full stalled channel, so the
			// deferred stalledCancel (which needs the write lock) would deadlock
			// after this Fatal. Drain the stalled channel until the publisher
			// unwinds so the test fails cleanly instead of hanging forever.
			go func() {
				for range stalled {
				}
			}()
			<-pubDone
			t.Fatal("publisher blocked on stalled subscriber")
		}

		// The stalled subscriber must have dropped events (buffer overflowed).
		if got := h.TotalDropped(); got == 0 {
			t.Fatal("expected drops on stalled subscriber, got 0")
		}
		if got, want := h.TotalDropped(), uint64(total-hubSubBuffer); got < want {
			t.Fatalf("TotalDropped = %d, want >= %d (total-buffer)", got, want)
		}
	})

	// Invariant 2: an actively-read subscriber is not starved. Drained in
	// lockstep, it drops nothing and receives every event — deterministically.
	t.Run("active subscriber receives all events", func(t *testing.T) {
		h := NewHub()

		// Stalled subscriber present alongside, to prove the active reader is
		// served independently of a stalled peer.
		_, stalledCancel := h.Subscribe()
		defer stalledCancel()

		healthy, healthyCancel := h.Subscribe()
		defer healthyCancel()

		var healthyReceived int
		for i := 0; i < total; i++ {
			h.Publish(testEvent(uint64(i), dwellfsm.EventPresent))
			// Drain the just-published event before the next publish. Lockstep
			// draining keeps the healthy buffer from ever filling, so a
			// kept-up subscriber drops nothing.
			select {
			case got := <-healthy:
				if got.Sequence != uint64(i) {
					t.Fatalf("healthy got seq %d, want %d (in-order, no drops)", got.Sequence, i)
				}
				healthyReceived++
			case <-time.After(time.Second):
				t.Fatalf("healthy subscriber starved at event %d", i)
			}
		}

		if healthyReceived != total {
			t.Fatalf("healthy subscriber received %d, want %d (kept-up reader drops nothing)", healthyReceived, total)
		}

		// The stalled subscriber must still have dropped events.
		if got := h.TotalDropped(); got == 0 {
			t.Fatal("expected drops on stalled subscriber, got 0")
		}
	})
}

// Unregister (cancel) removes the subscriber, closes its channel, and is
// idempotent. After cancel, Publish no longer targets the subscriber.
func TestHub_UnregisterClosesChannelAndIsIdempotent(t *testing.T) {
	h := NewHub()
	ch, cancel := h.Subscribe()

	if got := h.SubscriberCount(); got != 1 {
		t.Fatalf("SubscriberCount = %d, want 1", got)
	}

	cancel()
	if got := h.SubscriberCount(); got != 0 {
		t.Fatalf("after cancel SubscriberCount = %d, want 0", got)
	}

	// Channel must be closed: a receive returns the zero value with ok=false.
	select {
	case _, open := <-ch:
		if open {
			t.Fatal("channel should be closed after cancel")
		}
	case <-time.After(time.Second):
		t.Fatal("receive on cancelled channel blocked; channel not closed")
	}

	// Idempotent: second cancel must not panic (double close) or change count.
	cancel()
	if got := h.SubscriberCount(); got != 0 {
		t.Fatalf("after double cancel SubscriberCount = %d, want 0", got)
	}

	// Publishing after cancel must not panic (no send on closed channel).
	h.Publish(testEvent(1, dwellfsm.EventGone))
}

// Subscribe/cancel churn must not leak goroutines: the Hub itself spawns none
// per subscriber, so the goroutine count returns to baseline.
func TestHub_NoGoroutineLeak(t *testing.T) {
	runtime.GC()
	before := runtime.NumGoroutine()

	h := NewHub()
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ch, cancel := h.Subscribe()
			h.Publish(testEvent(1, dwellfsm.EventPresent))
			// Drain whatever is buffered, then unregister.
			select {
			case <-ch:
			default:
			}
			cancel()
		}()
	}
	wg.Wait()

	if got := h.SubscriberCount(); got != 0 {
		t.Fatalf("SubscriberCount = %d after churn, want 0", got)
	}

	// Allow any transient scheduler goroutines to settle.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		if runtime.NumGoroutine() <= before+2 {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("goroutine count %d did not return near baseline %d", runtime.NumGoroutine(), before)
}
