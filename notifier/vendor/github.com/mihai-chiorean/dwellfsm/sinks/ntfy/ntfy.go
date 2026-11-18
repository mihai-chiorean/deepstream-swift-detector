// Package ntfy provides a dwellfsm.Sink that POSTs notifications to an
// ntfy.sh server (or any compatible self-hosted ntfy instance).
//
// Each event kind maps to a configurable Title, Priority, and Tags via
// EventConfig. The POST uses the context from Emit for cancellation; callers
// wrapping this sink in Retry or DeadLetter get correct HTTP cancellation.
package ntfy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

// maxRespBytes caps how much of an ntfy response body we read back when
// looking for the JSON message id. ntfy's success body is a small JSON object;
// anything larger is a misbehaving server and is truncated rather than slurped.
const maxRespBytes = 1 << 16

// ErrPermanent classifies deterministic ntfy client failures: every 4xx
// except retry-oriented 408, 425, and 429. It is wrapped (errors.Is-able) so
// callers can distinguish operator-actionable failures from transient ones.
var ErrPermanent = errors.New("ntfy: permanent delivery failure")

// Message is one transport-level ntfy publish, independent of dwellfsm's
// EventKind routing. It is the single shape both the FSM Sink and the notify
// service funnel through Publish so there is exactly one ntfy client in the
// binary (one place for header escaping, auth, and timeout policy to live).
type Message struct {
	// Title is the ntfy Title header.
	Title string
	// Body is the request body (the notification text).
	Body string
	// Priority is the ntfy Priority header, sent verbatim. ntfy accepts both
	// the names ("high"/"urgent") and the numeric levels ("1".."5"); callers
	// pass whichever convention their config uses.
	Priority string
	// Tags is the ntfy Tags header (comma-joined emoji/keyword codes).
	Tags string
	// Actions, when non-empty, is sent as the ntfy Actions header (e.g. an
	// "http, ACK, <url>, method=POST, clear=true" action button).
	Actions string
	// Click, when non-empty, is sent as the ntfy Click header: the URL ntfy
	// opens when the notification body (not an Action button) is tapped. It
	// coexists with Actions — tapping the body opens Click while the Action
	// remains independently available.
	Click string
}

// Client is the lone ntfy transport. It owns URL construction, header
// mapping, the "apply timeout only when the caller's context has no deadline"
// policy, non-2xx classification (permanent vs transient), and reading the
// server-assigned message id back from the JSON response. Both the FSM Sink
// and the notify dispatcher publish through it.
type Client struct {
	httpClient  *http.Client
	baseURL     string
	topic       string
	postTimeout time.Duration
}

// NewClient builds a Client. postTimeout bounds each POST when the caller's
// context carries no deadline; a non-positive value relies entirely on the
// caller's context. A nil httpClient gets a default *http.Client. The supplied
// client is shallow-cloned so Publish can reject redirects without mutating the
// caller's redirect policy; ntfy publishes never follow redirects.
func NewClient(httpClient *http.Client, baseURL, topic string, postTimeout time.Duration) *Client {
	if httpClient == nil {
		httpClient = &http.Client{}
	}
	client := *httpClient
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		// Returning ErrUseLastResponse leaves the redirect response body for
		// Publish to close and classify as a transient final non-2xx. In
		// particular, 301/302/303 can never rewrite this POST to a GET.
		return http.ErrUseLastResponse
	}
	return &Client{
		httpClient:  &client,
		baseURL:     baseURL,
		topic:       topic,
		postTimeout: postTimeout,
	}
}

// Publish POSTs one Message to the configured topic and returns the
// server-assigned message id (empty when ntfy returns no JSON id, which is
// tolerated as success). Every 4xx except 408, 425, and 429 wraps ErrPermanent.
// Every other final non-2xx response is an ordinary transient error. Redirects are
// never followed, so a notification POST cannot be rewritten to a GET. The
// response body is read through a 64 KiB cap and always closed; an accepted
// 2xx with an unreadable or malformed body remains successful with an empty id.
func (c *Client) Publish(ctx context.Context, m Message) (string, error) {
	// Apply postTimeout only when the caller's context has no deadline.
	if _, hasDeadline := ctx.Deadline(); !hasDeadline && c.postTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, c.postTimeout)
		defer cancel()
	}

	url := strings.TrimRight(c.baseURL, "/") + "/" + strings.TrimLeft(c.topic, "/")
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(m.Body))
	if err != nil {
		return "", fmt.Errorf("ntfy: build request: %w", err)
	}
	req.Header.Set("Title", m.Title)
	req.Header.Set("Priority", m.Priority)
	req.Header.Set("Tags", m.Tags)
	req.Header.Set("Content-Type", "text/plain; charset=utf-8")
	if m.Actions != "" {
		req.Header.Set("Actions", m.Actions)
	}
	if m.Click != "" {
		req.Header.Set("Click", m.Click)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		// Transport failure (DNS, TLS, connection refused, timeout): transient.
		return "", fmt.Errorf("ntfy: POST: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxRespBytes))
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		if resp.StatusCode >= http.StatusBadRequest && resp.StatusCode < http.StatusInternalServerError &&
			resp.StatusCode != http.StatusRequestTimeout &&
			resp.StatusCode != http.StatusTooEarly &&
			resp.StatusCode != http.StatusTooManyRequests {
			return "", fmt.Errorf("%w (status=%d)", ErrPermanent, resp.StatusCode)
		}
		return "", fmt.Errorf("ntfy: POST non-2xx (status=%d)", resp.StatusCode)
	}

	// ntfy returns a JSON body with an "id" field on success. A missing or
	// non-JSON body is tolerated (returns empty id, nil error) so a stripped
	// ntfy config that doesn't echo JSON still counts as a successful push.
	var decoded struct {
		ID string `json:"id"`
	}
	if len(raw) > 0 {
		_ = json.Unmarshal(raw, &decoded)
	}
	return decoded.ID, nil
}

// EventConfig controls how a single EventKind is serialised to ntfy.
type EventConfig struct {
	// Title is the ntfy Title header.
	Title string
	// Priority is the ntfy Priority header (e.g. "default", "high", "urgent").
	Priority string
	// Tags is the ntfy Tags header (comma-separated emoji-codes, e.g. "warning,motorcycle").
	Tags string
	// Body is the notification body. If empty, a default is generated.
	Body string
}

// Config holds the connection parameters for the ntfy sink.
// Field order is optimised for struct alignment (56 → 40 bytes).
type Config struct {
	// Events maps EventKind to its ntfy config. Any unmapped kind is silently
	// dropped — useful to suppress EventAbsent if you only care about GONE.
	Events map[dwellfsm.EventKind]EventConfig
	// Logger is optional; if nil, errors are silently dropped.
	Logger *slog.Logger
	// BaseURL is the ntfy server root (default "https://ntfy.sh").
	BaseURL string
	// Topic is the ntfy topic name (must be set).
	Topic string
	// PostTimeout is the per-request HTTP deadline applied when the caller's
	// context has no deadline. Default 5s. When the caller's context has a
	// tighter deadline, that takes precedence.
	PostTimeout time.Duration
}

// DefaultConfig returns a Config with reasonable ntfy defaults for the
// motorcycle-notifier use-case (bike-gone + person-at-bike).
func DefaultConfig(topic string) Config {
	return Config{
		BaseURL:     "https://ntfy.sh",
		Topic:       topic,
		PostTimeout: 5 * time.Second,
		Events: map[dwellfsm.EventKind]EventConfig{
			dwellfsm.EventGone: {
				Title:    "Object gone",
				Priority: "default",
				Tags:     "wave",
				Body:     "Object has been absent from the zone.",
			},
			dwellfsm.EventPresent: {
				Title:    "Object detected",
				Priority: "low",
				Tags:     "eyes",
				Body:     "Object entered the zone.",
			},
		},
	}
}

// Sink is a dwellfsm.Sink that posts events to ntfy.
// It implements the native Sink interface; the caller controls concurrency
// (e.g. via dwellfsm.Async or dwellfsm.Retry).
//
// The Events map from Config is snapshotted at construction into a fixed-
// size lookup array indexed by EventKind. A nil entry in the array means
// "kind not mapped". Operators who mutate Config.Events after calling New
// will not see the change reflected in Emit — pass a fresh Config to a new
// Sink instead. EventKind values outside [0,2] are silently dropped; they
// never cause an index out-of-bounds panic.
type Sink struct {
	cfg    Config
	client *Client
	events [3]*EventConfig
}

// New returns a Sink configured by cfg.
//
// Ownership: cfg.Events is snapshotted at construction into an internal
// [3]*EventConfig table indexed by EventKind. Mutating cfg.Events after New
// returns has no effect on subsequent Emit calls — pass a fresh Config to a
// new Sink instead. EventKind values outside the [0,2] range understood by
// dwellfsm are silently dropped and never cause an index out-of-bounds panic.
func New(cfg Config) *Sink {
	s := &Sink{
		cfg:    cfg,
		client: NewClient(&http.Client{}, cfg.BaseURL, cfg.Topic, cfg.PostTimeout),
	}
	for kind, ec := range cfg.Events {
		if int(kind) < 0 || int(kind) >= len(s.events) {
			continue
		}
		ec := ec // capture value so &ec is independent across iterations
		s.events[kind] = &ec
	}
	return s
}

// Emit implements dwellfsm.Sink. It posts the event to ntfy synchronously,
// using ctx for cancellation. Returns a non-nil error on HTTP failure so
// callers can retry or route to a dead-letter queue.
//
// Events whose Kind is not mapped in Config.Events are silently ignored
// (returns nil).
func (s *Sink) Emit(ctx context.Context, e dwellfsm.Event) error {
	if int(e.Kind) < 0 || int(e.Kind) >= len(s.events) {
		return nil // unknown kind — skip
	}
	ec := s.events[e.Kind]
	if ec == nil {
		return nil // kind not mapped — skip
	}
	body := ec.Body
	if body == "" {
		body = fmt.Sprintf("Event: %s at %s (ema=%.4f)", e.Kind, e.At.Format(time.RFC3339), e.EMAValue)
	}
	return s.post(ctx, *ec, body, e.Kind)
}

func (s *Sink) post(ctx context.Context, ec EventConfig, body string, kind dwellfsm.EventKind) error {
	// One ntfy transport: the FSM sink publishes through the same Client as
	// the notify service. The message id is irrelevant to the FSM path (it has
	// no ACK/dedup store), so it is discarded here.
	if _, err := s.client.Publish(ctx, Message{
		Title:    ec.Title,
		Body:     body,
		Priority: ec.Priority,
		Tags:     ec.Tags,
	}); err != nil {
		s.logWarn("ntfy: POST failed", kind, err)
		return err
	}
	return nil
}

func (s *Sink) logWarn(msg string, kind dwellfsm.EventKind, err error) {
	if s.cfg.Logger == nil {
		return
	}
	if err != nil {
		s.cfg.Logger.Warn(msg, "kind", kind.String(), "err", err.Error())
	} else {
		s.cfg.Logger.Warn(msg, "kind", kind.String())
	}
}

// Compile-time interface satisfaction.
var _ dwellfsm.Sink = (*Sink)(nil)
