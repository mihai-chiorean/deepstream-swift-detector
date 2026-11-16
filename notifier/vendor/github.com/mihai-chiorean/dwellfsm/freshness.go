package dwellfsm

import (
	"context"
	"time"
)

// Freshness answers "do I still have evidence?", which is a different question
// from "is the object there?".
//
// ADR 0002 §2: truth and freshness are orthogonal axes, and one enum cannot
// answer both. A frozen camera has not proved that an object left — it has only
// stopped saying anything. Without a second axis, a Runtime that loses sight of
// a stream leaves its last State standing forever with nothing behind it, and a
// consumer reading that State cannot tell a live PRESENT from a stale one.
//
// Freshness is deliberately NOT a fourth EventKind. EventKind is used as an
// index into fixed three-element arrays in this package and in sinks/vlm, so a
// fourth value would silently corrupt snapshot, wire, switch, and rate-limit
// assumptions at every such site rather than failing to compile.
type Freshness uint8

const (
	// FreshnessUnseen is the zero value: nothing is known about this stream.
	//
	// The Runtime does not report it today. A streamState exists only once a
	// sample has created it, so a live stream is always Fresh or Stale. It is
	// the zero value on purpose — "we know nothing" is the safe default for an
	// uninitialised value — and it is the state a registered-but-never-sampled
	// identity route would carry if freshness is ever extended to cover
	// registration (ADR 0010 routes own no Machine).
	FreshnessUnseen Freshness = iota

	// FreshnessFresh means a sample arrived within WithStaleAfter.
	FreshnessFresh

	// FreshnessStale means the stream has produced no sample for longer than
	// WithStaleAfter. It says nothing about presence: a stale stream's State is
	// the last thing that was actually observed, and it is still the best
	// available answer — it is simply no longer being confirmed.
	FreshnessStale
)

// String implements fmt.Stringer.
func (f Freshness) String() string {
	switch f {
	case FreshnessUnseen:
		return "UNSEEN"
	case FreshnessFresh:
		return "FRESH"
	case FreshnessStale:
		return "STALE"
	default:
		return "UNKNOWN"
	}
}

// StalenessSink receives freshness changes. It is separate from Sink because a
// freshness change is not a lifecycle event: nothing transitioned, and
// delivering it as an Event would put a claim about the world into a channel
// that is supposed to carry observations of it.
//
// OnFreshness is called at most once per change, from the shard worker's
// goroutine, synchronously — the same contract Sink.Emit already has. A slow
// implementation delays that shard, so hand off to your own queue if the work
// is not trivial. Panics are recovered and logged; the returned error is
// logged and does not stop the sweep. ctx is cancelled when Runtime.Drain
// begins; implementations must treat that cancellation as shutdown and
// release promptly.
//
// state is the stream's last observed State. On a FreshnessStale notification
// that State is precisely what has stopped being confirmed — reporting
// "PRESENT, and I can no longer see" is the whole point, so the pair is
// delivered together. lastSample is when the stream last produced a sample.
type StalenessSink interface {
	OnFreshness(ctx context.Context, id StreamID, state State, f Freshness, lastSample time.Time) error
}
