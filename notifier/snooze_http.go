// snooze_http.go — the /api/snooze* routes on the event server.
//
//	POST /api/snooze[?duration=&token=]  arm a snooze (duration optional, ≤24h)
//	POST /api/snooze/clear[?token=]      clear it
//	GET  /api/snooze                     current state (no token required)
//
// The mutating routes require SNOOZE_TOKEN in the query string. This is light
// hardening, not an auth boundary: the notifier is expected to sit behind a
// proxy on a private network. With SNOOZE_TOKEN unset the mutating routes
// return 503 unless SNOOZE_ALLOW_OPEN=1 (dev only, logged at startup).
package main

import (
	"crypto/subtle"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/url"
	"time"
)

// snoozeActionHeader builds the ntfy "Actions" header for the ride-out button
// on PERSON_AT_BIKE / INTERACTION_OBSERVED pushes:
//
//	http, <label>, <url>, method=POST, clear=true
//
// The URL targets the proxy's action route (baseURL), which adds the notifier
// token server-side; the URL itself carries only the short-lived signed ticket.
// ticket and duration are optional. Returns "" when baseURL is empty.
func snoozeActionHeader(baseURL, ticket string, duration time.Duration) string {
	if baseURL == "" {
		return ""
	}
	q := url.Values{}
	if duration > 0 {
		q.Set("duration", duration.String())
	}
	if ticket != "" {
		q.Set("ticket", ticket)
	}
	u := baseURL
	if enc := q.Encode(); enc != "" {
		u += "?" + enc
	}
	// The label carries an emoji + em dash; ntfy treats commas as field
	// separators, so the label must not contain a comma (it does not here).
	return "http, 🏍️ It's me — riding out, " + u + ", method=POST, clear=true"
}

// snoozeHandlers wires snoozeState and the token into HTTP handlers. With an
// empty token the mutating routes return 503 unless allowOpen is set. GET is
// always available.
type snoozeHandlers struct {
	log       *slog.Logger
	state     *snoozeState
	token     string
	allowOpen bool // dev-only: run the mutating routes open despite an empty token
}

func newSnoozeHandlers(log *slog.Logger, state *snoozeState, token string, allowOpen bool) *snoozeHandlers {
	return &snoozeHandlers{log: log, state: state, token: token, allowOpen: allowOpen}
}

// register mounts the three snooze routes on mux. Kept separate from
// runEventServer's own wiring so tests can mount exactly these routes.
func (h *snoozeHandlers) register(mux *http.ServeMux) {
	mux.HandleFunc("POST /api/snooze", h.serveArm)
	mux.HandleFunc("POST /api/snooze/clear", h.serveClear)
	mux.HandleFunc("GET /api/snooze", h.serveState)
}

// authResult is the outcome of the mutating-route guard.
type authResult int

const (
	authAllow       authResult = iota // token matched, or dev open mode
	authForbidden                     // token configured but wrong/missing → 403
	authUnavailable                   // no token configured, not open → 503 (fail closed)
)

// checkAuth guards the mutating routes. With a token set it requires a
// constant-time match (403 on mismatch). With no token set it fails closed (503)
// unless the dev opt-in allowOpen is on.
func (h *snoozeHandlers) checkAuth(r *http.Request) authResult {
	if h.token == "" {
		if h.allowOpen {
			return authAllow // dev open mode — logged at startup
		}
		return authUnavailable // fail closed
	}
	got := r.URL.Query().Get("token")
	// Constant-time compare so a token guess can't be timed out byte-by-byte.
	if subtle.ConstantTimeCompare([]byte(got), []byte(h.token)) == 1 {
		return authAllow
	}
	return authForbidden
}

// denied writes the appropriate error for a non-allow auth result and returns
// true when the request was denied (the caller should stop).
func (h *snoozeHandlers) denied(w http.ResponseWriter, r *http.Request, res authResult, route string) bool {
	switch res {
	case authForbidden:
		h.log.Warn("snooze_"+route+"_rejected", "reason", "bad_token", "remote", r.RemoteAddr)
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "invalid token"})
		return true
	case authUnavailable:
		h.log.Warn("snooze_"+route+"_rejected", "reason", "no_token_configured", "remote", r.RemoteAddr)
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "snooze disabled: SNOOZE_TOKEN not configured"})
		return true
	default:
		return false
	}
}

// serveArm handles POST /api/snooze[?duration=&token=]. duration is an optional
// Go duration string ("2h", "90m"); absent/invalid falls back to the 24h cap.
func (h *snoozeHandlers) serveArm(w http.ResponseWriter, r *http.Request) {
	if h.denied(w, r, h.checkAuth(r), "arm") {
		return
	}
	var d time.Duration
	if v := r.URL.Query().Get("duration"); v != "" {
		parsed, err := time.ParseDuration(v)
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid duration (want Go duration, e.g. 2h)"})
			return
		}
		d = parsed
	}
	st := h.state.Arm(d)
	writeJSON(w, http.StatusOK, st)
}

// serveClear handles POST /api/snooze/clear[?token=].
func (h *snoozeHandlers) serveClear(w http.ResponseWriter, r *http.Request) {
	if h.denied(w, r, h.checkAuth(r), "clear") {
		return
	}
	st := h.state.Clear(snoozeReasonManual)
	writeJSON(w, http.StatusOK, st)
}

// serveState handles GET /api/snooze — read-only, no token.
func (h *snoozeHandlers) serveState(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, h.state.State())
}

// writeJSON writes v as JSON with the given status. Marshal errors fall back to
// a 500 with a plain body so a handler can never write a half-response.
func writeJSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		http.Error(w, "encode error", http.StatusInternalServerError)
		return
	}
	h := w.Header()
	h.Set("Content-Type", "application/json")
	h.Set("Cache-Control", "no-cache")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
