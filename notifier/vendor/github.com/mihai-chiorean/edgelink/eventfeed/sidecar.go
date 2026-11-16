// sidecar.go — bridge from a dwellfsm sidecar-protocol-v1 `event` stream to the
// eventfeed Hub.
//
// `dwellfsm serve` (the FSM sidecar) reads SampleMessage frames on stdin and
// emits EventMessage frames on stdout as line-delimited JSON (sidecar-protocol-v1,
// see github.com/mihai-chiorean/dwellfsm/cmd/dwellfsm/protocol). The Hub
// (hub.go) fans dwellfsm.Event structs out to SSE subscribers. PublishFrames is
// the glue: it reads the sidecar's stdout, decodes each frame, converts every
// `event` frame into a dwellfsm.Event, and calls Hub.Publish.
//
// This bridge is product-agnostic: it carries present/absent/gone transitions
// without knowing what they mean, so any pipeline speaking sidecar-protocol-v1
// reuses it unchanged.

package eventfeed

import (
	"bufio"
	"context"
	"errors"
	"io"
	"log/slog"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/dwellfsm/cmd/dwellfsm/protocol"
)

// maxFrameBytes bounds a single JSONL line. It mirrors the sidecar's own 1 MiB
// frame ceiling (stdio.ReadSamples) so a wedged or hostile producer cannot make
// the bridge allocate without bound. A line longer than this terminates the
// read loop with a scanner error rather than growing the buffer.
const maxFrameBytes = 1 << 20

// PublishFrames reads sidecar-protocol-v1 frames from r (one JSON object per
// line) and publishes every `event` frame to hub as a dwellfsm.Event. It blocks
// until r reaches EOF, ctx is cancelled, or an unrecoverable read error occurs.
//
// Per-frame error policy is tolerate-and-count, matching the sidecar's own
// posture (serve.go): a malformed line, an unknown frame type, or a non-event
// frame (hello/ack/error/sample) is logged at debug/warn and skipped — one bad
// line never tears down the feed. Only a transport-level read failure (the
// underlying Reader erroring, or a line exceeding maxFrameBytes) ends the loop.
//
// Frames other than `event` are expected on this stream: the sidecar emits a
// `hello` handshake first, and may emit `error` frames. They are not published
// (the feed carries transitions only) but are not failures either.
//
// Returns nil on a clean EOF or ctx cancellation; a non-nil error only on a
// transport read failure.
func PublishFrames(ctx context.Context, r io.Reader, hub *Hub, log *slog.Logger) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), maxFrameBytes)

	var stats publishStats
	for sc.Scan() {
		// Cheap cancellation check between frames; the blocking Scan above
		// is interrupted when the underlying Reader is closed by the caller
		// on ctx cancellation (the sidecar host closes the pipe).
		select {
		case <-ctx.Done():
			log.Info("eventfeed_sidecar_stopped", "reason", "context_canceled", "stats", stats)
			return nil
		default:
		}

		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}

		msg, err := protocol.Decode(line)
		if err != nil {
			stats.decodeErrors++
			log.Warn("eventfeed_sidecar_decode_error", "err", err.Error())
			continue
		}

		em, ok := msg.(*protocol.EventMessage)
		if !ok {
			// hello / ack / error / sample — valid frames that simply are not
			// transitions. Not published, not an error.
			stats.nonEvent++
			continue
		}

		hub.Publish(eventFromMessage(em))
		stats.published++
	}

	if err := sc.Err(); err != nil {
		// Includes bufio.ErrTooLong for a frame above maxFrameBytes.
		log.Error("eventfeed_sidecar_read_error", "err", err.Error(), "stats", stats)
		return err
	}

	if cerr := ctx.Err(); errors.Is(cerr, context.Canceled) {
		log.Info("eventfeed_sidecar_stopped", "reason", "context_canceled", "stats", stats)
		return nil
	}
	log.Info("eventfeed_sidecar_stopped", "reason", "eof", "stats", stats)
	return nil
}

// publishStats is per-run bookkeeping surfaced in the final log line. It is not
// exported: callers that need counters can wrap the Hub's own published/dropped
// metrics.
type publishStats struct {
	published    int
	nonEvent     int
	decodeErrors int
}

// LogValue renders the stats as a single grouped slog attribute.
func (s publishStats) LogValue() slog.Value {
	return slog.GroupValue(
		slog.Int("published", s.published),
		slog.Int("non_event", s.nonEvent),
		slog.Int("decode_errors", s.decodeErrors),
	)
}

// eventFromMessage converts a decoded sidecar EventMessage into the
// dwellfsm.Event the Hub fans out.
//
// StreamID mapping: as of sidecar-protocol-v1 in dwellfsm v0.2.1 the wire
// StreamRef carries org_id/asset_id alongside camera/zone/object_class/track,
// so the full dwellfsm.StreamID — including the OrgID/AssetID tenancy fields —
// is recovered field-for-field here. A multi-tenant producer that stamps
// org/asset on its samples therefore has that identity travel intact through
// the sidecar's FSM and onto the SSE feed. Older sidecars (< v0.2.1) that omit
// the fields decode to empty strings, which is the v0 single-tenant contract;
// the mapping is unconditional and correct either way.
//
// EventID, Sequence, EMA, Raw, At, and ConfigRev are trusted from the sidecar
// verbatim — the FSM that produced them is authoritative; re-deriving EventID
// here would risk drift from the value the sidecar already stamped.
func eventFromMessage(em *protocol.EventMessage) dwellfsm.Event {
	return dwellfsm.Event{
		At: em.At,
		StreamID: dwellfsm.StreamID{
			OrgID:       em.Stream.OrgID,
			AssetID:     em.Stream.AssetID,
			CameraID:    em.Stream.CameraID,
			ZoneID:      em.Stream.ZoneID,
			ObjectClass: em.Stream.ObjectClass,
			TrackID:     em.Stream.TrackID,
		},
		ConfigRev: em.ConfigRev,
		EventID:   em.EventID,
		Kind:      kindFromWire(em.Kind),
		EMAValue:  em.EMA,
		RawValue:  em.Raw,
		Sequence:  em.Sequence,
	}
}

// kindFromWire maps a sidecar wire kind token (PRESENT/ABSENT/GONE, see
// protocol.Kind*) to a dwellfsm.EventKind. The decoder has already validated
// the token is one of the three known kinds (EventMessage.Validate), so the
// default arm is unreachable for decoded frames; it falls back to EventPresent
// only as a defensive total mapping.
func kindFromWire(k string) dwellfsm.EventKind {
	switch k {
	case protocol.KindAbsent:
		return dwellfsm.EventAbsent
	case protocol.KindGone:
		return dwellfsm.EventGone
	default: // protocol.KindPresent and the validated-unreachable case.
		return dwellfsm.EventPresent
	}
}
