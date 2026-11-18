// server.go — HTTP server exposing the dwellfsm event feed over SSE.
//
// Routes:
//
//	GET /api/events/stream  SSE: one `data: <json>\n\n` per dwellfsm event,
//	                        plus a `: keepalive` comment every keepaliveInterval.
//	                        JSON shape per protocol.EventJSON.
//	GET /healthz            200 "ok\n".
//
// A single fan-out Hub (hub.go) feeds N subscribers; each SSE client gets its
// own subscription with immediate flush per event and per-client context
// cancellation on disconnect. A slow client cannot block the publisher (Hub
// drop-newest policy).

package eventfeed

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"time"

	"github.com/mihai-chiorean/dwellfsm"

	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/protocol"
)

const (
	// DefaultListen is the conventional bind address for the event feed.
	// Localhost-only: a product proxy fronts it for the dashboard.
	DefaultListen = "127.0.0.1:9093"

	// keepaliveInterval is how often an idle SSE connection emits a
	// `: keepalive` comment so proxies and clients don't time the idle
	// connection out.
	keepaliveInterval = 15 * time.Second

	// httpReadHeaderTimeout bounds the header-read phase (slowloris guard).
	// The response side is intentionally unbounded — SSE streams are long-lived.
	httpReadHeaderTimeout = 10 * time.Second

	// httpShutdownTimeout bounds graceful shutdown before forced close.
	httpShutdownTimeout = 3 * time.Second
)

// Server serves the SSE event feed and health endpoint off a Hub.
type Server struct {
	hub *Hub
	log *slog.Logger
}

// NewServer returns a Server bound to hub. log must be non-nil.
func NewServer(hub *Hub, log *slog.Logger) *Server {
	return &Server{hub: hub, log: log}
}

// Handler builds the route mux for the event server.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/events/stream", s.handleStream)
	mux.HandleFunc("GET /healthz", s.handleHealthz)
	return mux
}

func (s *Server) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok\n"))
}

// handleStream serves the SSE feed. It subscribes to the Hub, then loops:
// drain events to the client (one `data:` line each, immediate flush) and emit
// a keepalive comment on the interval. The loop exits when the client
// disconnects (request context done) or the subscription channel closes.
func (s *Server) handleStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		// Without flushing we cannot stream; fail loudly rather than buffer.
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	// Disable proxy buffering (nginx and similar) so events flush immediately.
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()

	events, cancel := s.hub.Subscribe()
	defer cancel()

	ctx := r.Context()
	s.log.Info("events_client_connected", "remote", r.RemoteAddr, "subs", s.hub.SubscriberCount())
	defer func() {
		s.log.Info("events_client_disconnected", "remote", r.RemoteAddr)
	}()

	keepalive := time.NewTicker(keepaliveInterval)
	defer keepalive.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case ev, open := <-events:
			if !open {
				// Hub closed our subscription (server shutdown path).
				return
			}
			if err := writeSSEEvent(w, ev); err != nil {
				s.log.Warn("events_write_failed", "remote", r.RemoteAddr, "err", err.Error())
				return
			}
			flusher.Flush()
		case <-keepalive.C:
			if _, err := w.Write([]byte(": keepalive\n\n")); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}

// writeSSEEvent marshals e to the wire JSON shape and writes one SSE
// `data: <json>\n\n` record. It does NOT flush — the caller flushes.
func writeSSEEvent(w http.ResponseWriter, e dwellfsm.Event) error {
	payload, err := json.Marshal(protocol.ToEventJSON(e))
	if err != nil {
		return err
	}
	if _, err := w.Write([]byte("data: ")); err != nil {
		return err
	}
	if _, err := w.Write(payload); err != nil {
		return err
	}
	_, err = w.Write([]byte("\n\n"))
	return err
}

// Run starts the HTTP server on addr and blocks until ctx is cancelled, then
// shuts it down gracefully. It returns once the listener is closed. A listen
// error (other than the expected ErrServerClosed) is logged; the caller treats
// event-feed failure as non-fatal to the core pipeline.
func Run(ctx context.Context, log *slog.Logger, addr string, hub *Hub) {
	srv := &http.Server{
		Addr:              addr,
		Handler:           NewServer(hub, log).Handler(),
		ReadHeaderTimeout: httpReadHeaderTimeout,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Info("events_http_listening", "addr", addr)
		errCh <- srv.ListenAndServe()
	}()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), httpShutdownTimeout)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			log.Warn("events_http_shutdown_error", "err", err.Error())
		} else {
			log.Info("events_http_shutdown_clean")
		}
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error("events_http_failed", "err", err.Error(), "addr", addr)
		}
	}
}
