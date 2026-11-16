// snooze_http.go — the /api/snooze* HTTP surface on the notifier's :9093
// listener, mounted alongside the event feed + history routes.
//
// Routes:
//
//	POST /api/snooze[?duration=&token=]  arm a snooze (duration optional, ≤24h)
//	POST /api/snooze/clear[?token=]      clear it (manual re-arm)
//	GET  /api/snooze                     current state (no token required)
//
// Token: the two mutating routes require a static token (SNOOZE_TOKEN) so the
// endpoint is not blind-open. The token rides in the query string because the
// only writer is an ntfy Action button, whose URL is baked once at deploy —
// ntfy http actions can set headers, but a query-string token keeps the action
// definition and the manual dashboard toggle on one code path. This is cheap
// hardening, NOT a real auth boundary: the notifier is reachable only via the
// proxy on a private network, and the token merely stops a blind curl from
// disarming the alert. GET is unauthenticated (read-only, leaks nothing an
// attacker could not infer). See README for the tradeoff.
//
// Fail closed: when SNOOZE_TOKEN is empty (unset) the mutating routes return
// 503 — an unset token must never silently leave a proxy-exposed suppression
// endpoint open. SNOOZE_ALLOW_OPEN=1 is a dev-only opt-in to run them open,
// logged loudly at startup.
package main

import (
	"crypto/subtle"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/url"
	"time"
)

// snoozeActionHeader builds the ntfy "Actions" header value for the
// "It's me — riding out" button attached to PERSON_AT_BIKE / INTERACTION_OBSERVED
// pushes. Tapping it POSTs to the snooze endpoint VIA THE PROXY so it works from
// the phone.
//
// ntfy action syntax (single http action):
//
//	http, <label>, <url>, method=POST, clear=true
//
// clear=true dismisses the notification after the tap so the owner gets visual
// confirmation. The notifier token is NOT baked here — the URL points at the
// proxy's action route, which injects the notifier token server-side. The only
// secret in this public URL is a short-lived, signed TICKET (ticket=, minted
// per-push by mintSnoozeTicket) — a reusable capability would be replayable off
// the public ntfy topic, a ticket expires in minutes.
//
// baseURL is the proxy's /api/snooze/action endpoint (cfg.SnoozeActionBaseURL).
// ticket and duration are optional. Returns "" when baseURL is empty (no button).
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

// snoozeHandlers wires the snoozeState + token into HTTP handlers.
//
// Token posture (fail closed): when token=="" the mutating routes (arm/clear)
// return 503 — an unset token must NOT silently leave a proxy-exposed alert-
// suppression endpoint wide open. The only way to run open is the explicit dev
// opt-in allowOpen (SNOOZE_ALLOW_OPEN=1), which is loud at startup. GET state is
// always available (read-only, leaks nothing).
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
