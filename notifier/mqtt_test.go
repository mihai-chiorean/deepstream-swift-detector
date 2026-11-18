package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
)

// --- fakes ---

type fakeMQTTToken struct {
	err      error
	timedOut bool
}

func (t fakeMQTTToken) WaitTimeout(time.Duration) bool { return !t.timedOut }
func (t fakeMQTTToken) Error() error                   { return t.err }

type fakeSubscription struct {
	topic string
	qos   byte
}

type fakeMQTTClient struct {
	mu          sync.Mutex
	connectErr  error
	subs        []fakeSubscription
	disconnects int
}

func (c *fakeMQTTClient) Connect() mqttToken {
	c.mu.Lock()
	defer c.mu.Unlock()
	return fakeMQTTToken{err: c.connectErr}
}

func (c *fakeMQTTClient) Subscribe(topic string, qos byte) mqttToken {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.subs = append(c.subs, fakeSubscription{topic: topic, qos: qos})
	return fakeMQTTToken{}
}

func (c *fakeMQTTClient) Disconnect(uint) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.disconnects++
}

func (c *fakeMQTTClient) subscriptions() []fakeSubscription {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]fakeSubscription(nil), c.subs...)
}

func (c *fakeMQTTClient) disconnectCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.disconnects
}

// fakeMQTTHarness is an mqttDialer that hands out one fake client and captures
// the consumer callbacks so a test can inject deliveries and connection-loss.
type fakeMQTTHarness struct {
	mu        sync.Mutex
	client    *fakeMQTTClient
	onMessage func(topic string, payload []byte)
	onLost    func(error)
	dials     int
}

func newFakeMQTTHarness() *fakeMQTTHarness {
	return &fakeMQTTHarness{client: &fakeMQTTClient{}}
}

func (h *fakeMQTTHarness) dial(_ config, onMessage func(string, []byte), onLost func(error)) mqttClient {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.onMessage = onMessage
	h.onLost = onLost
	h.dials++
	return h.client
}

func (h *fakeMQTTHarness) deliver(topic string, payload []byte) {
	h.mu.Lock()
	fn := h.onMessage
	h.mu.Unlock()
	fn(topic, payload)
}

func (h *fakeMQTTHarness) loseConnection(err error) {
	h.mu.Lock()
	fn := h.onLost
	h.mu.Unlock()
	fn(err)
}

func (h *fakeMQTTHarness) dialCount() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.dials
}

func waitForCondition(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

// --- pipeline scaffolding ---

func transportTestConfig() config {
	return config{
		NtfyBaseURL:     "http://127.0.0.1:0",
		ConfidenceMin:   0.3,
		MQTTBrokerHost:  "127.0.0.1",
		MQTTBrokerPort:  "1883",
		MQTTTopicPrefix: "sev/camera",
		MQTTClientID:    "sev-notifier",
		FeedDownAfter:   feedDownDefault,
	}
}

// newTransportTestPipeline builds a spatialPipeline with real machines, a
// fresh metrics set, and a hub drain. withFeed adds a feedWatcher (nil
// emitter/store) so feed-loss edges can be asserted.
func newTransportTestPipeline(t *testing.T, withFeed bool) (*spatialPipeline, *[]dwellfsm.Event, func()) {
	t.Helper()
	cfg := transportTestConfig()
	hub := eventfeed.NewHub()
	snooze := newSnoozeState(discardLog(), time.Now)
	t.Cleanup(snooze.stop)
	bikeM, personM, alerter, interactionAlert, observationRuntime, err := buildMachines(discardLog(), cfg, hub, nil, nil, snooze, nil, nil, nil)
	if err != nil {
		t.Fatalf("buildMachines: %v", err)
	}
	t.Cleanup(alerter.stop)
	t.Cleanup(interactionAlert.stop)

	p := &spatialPipeline{
		log:                discardLog(),
		cfg:                cfg,
		zones:              testZones(),
		bikeM:              bikeM,
		personM:            personM,
		interactionAlert:   interactionAlert,
		observationRuntime: observationRuntime,
		metrics:            &notifierMetrics{},
	}
	if withFeed {
		p.feed = newFeedWatcher(discardLog(), cfg, bikeM, personM, hub, nil, nil, time.Now)
	}
	events, stopHub := drainHub(t, hub)
	return p, events, stopHub
}

func mqttEmptyFramePayload(frameNum int64, at time.Time) []byte {
	return []byte(fmt.Sprintf(`{"frameNum":%d,"ptsNs":-1,"timestampMs":%d,"detections":[]}`, frameNum, at.UnixMilli()))
}

func TestMQTTDeliveryBufferEvictsOnlyOldDetectionFrames(t *testing.T) {
	detections := "sev/camera/detections"
	health := "sev/camera/health/detector"
	buffer := newMQTTDeliveryBuffer(detections, 4)

	for _, delivery := range []mqttDelivery{
		{topic: detections, payload: []byte("frame-1")},
		{topic: detections, payload: []byte("frame-2")},
		{topic: health, payload: []byte("offline")},
		{topic: detections, payload: []byte("frame-3")},
		{topic: detections, payload: []byte("frame-4")},
	} {
		if dropped, accepted := buffer.enqueue(delivery.topic, delivery.payload); !accepted || dropped != 0 {
			t.Fatalf("initial enqueue accepted=%v dropped=%d, want true/0", accepted, dropped)
		}
	}
	for _, payload := range []string{"frame-5", "frame-6"} {
		if dropped, accepted := buffer.enqueue(detections, []byte(payload)); !accepted || dropped != 1 {
			t.Fatalf("overflow enqueue accepted=%v dropped=%d, want true/1", accepted, dropped)
		}
	}

	want := []mqttDelivery{
		{topic: health, payload: []byte("offline")},
		{topic: detections, payload: []byte("frame-3")},
		{topic: detections, payload: []byte("frame-4")},
		{topic: detections, payload: []byte("frame-5")},
		{topic: detections, payload: []byte("frame-6")},
	}
	for i, expected := range want {
		got, ok := buffer.next(context.Background())
		if !ok || got.topic != expected.topic || string(got.payload) != string(expected.payload) {
			t.Fatalf("delivery %d = %+v/%v, want %+v/true", i, got, ok, expected)
		}
	}

	buffer.close()
	if dropped, accepted := buffer.enqueue(detections, []byte("late")); accepted || dropped != 0 {
		t.Fatalf("enqueue after close accepted=%v dropped=%d, want false/0", accepted, dropped)
	}
}

func TestMQTTDeliveryBufferCopiesPayloadBeforeCallbackReturns(t *testing.T) {
	buffer := newMQTTDeliveryBuffer("detections", 1)
	payload := []byte("original")
	if dropped, accepted := buffer.enqueue("detections", payload); !accepted || dropped != 0 {
		t.Fatalf("enqueue accepted=%v dropped=%d, want true/0", accepted, dropped)
	}
	copy(payload, "mutated!")
	delivery, ok := buffer.next(context.Background())
	if !ok || string(delivery.payload) != "original" {
		t.Fatalf("delivery=%q/%v, want copied original payload", delivery.payload, ok)
	}
}

func TestMQTTStaleFrameNeverFeedsClockOrLiveness(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, true)
	t.Cleanup(stopHub)
	clock := &frameClock{metrics: p.metrics}
	topic := p.cfg.mqttDetectionsTopic()
	p.feed.connectionDropped(time.Now())
	if !p.feed.isFrozen() {
		t.Fatal("test setup did not freeze feed")
	}

	p.handleMQTTMessage(clock, topic, mqttEmptyFramePayload(1, time.Now().Add(-mqttMaxFrameAge-time.Second)))
	if clock.numSeeded || clock.tsSeeded {
		t.Fatalf("stale frame seeded clock: num=%v ts=%v", clock.numSeeded, clock.tsSeeded)
	}
	if got := p.metrics.mqttStaleDropped.Load(); got != 1 {
		t.Fatalf("mqtt stale drops=%d, want 1", got)
	}
	if !p.feed.isFrozen() {
		t.Fatal("stale frame restored feed liveness")
	}

	p.handleMQTTMessage(clock, topic, mqttEmptyFramePayload(2, time.Now()))
	if !clock.numSeeded || clock.lastFrameNum != 2 {
		t.Fatalf("fresh frame did not seed clock: seeded=%v last=%d", clock.numSeeded, clock.lastFrameNum)
	}
	if p.feed.isFrozen() {
		t.Fatal("fresh frame did not restore feed liveness")
	}
}

func TestMQTTImplausibleTimestampUsesExistingClockFallback(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, false)
	t.Cleanup(stopHub)
	clock := &frameClock{metrics: p.metrics}

	p.handleMQTTMessage(
		clock,
		p.cfg.mqttDetectionsTopic(),
		mqttEmptyFramePayload(1, time.Now().Add(-maxFrameClockSkew-time.Minute)),
	)

	if !clock.numSeeded || clock.lastFrameNum != 1 {
		t.Fatalf("implausible timestamp frame was not admitted: seeded=%v last=%d", clock.numSeeded, clock.lastFrameNum)
	}
	if got := p.metrics.mqttStaleDropped.Load(); got != 0 {
		t.Fatalf("mqtt stale drops=%d, want 0 for clock-fallback input", got)
	}
	if got := p.metrics.frameTimestampFallback.Load(); got != 1 {
		t.Fatalf("timestamp fallbacks=%d, want 1", got)
	}
}

func TestMQTTTrustedClockRejectsArbitrarilyOldBacklog(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, false)
	t.Cleanup(stopHub)
	clock := &frameClock{metrics: p.metrics}
	topic := p.cfg.mqttDetectionsTopic()

	p.handleMQTTMessage(clock, topic, mqttEmptyFramePayload(1, time.Now()))
	p.handleMQTTMessage(clock, topic, mqttEmptyFramePayload(2, time.Now().Add(-maxFrameClockSkew-time.Minute)))

	if clock.lastFrameNum != 1 {
		t.Fatalf("arbitrarily old backlog reached frame clock: last=%d, want 1", clock.lastFrameNum)
	}
	if got := p.metrics.mqttStaleDropped.Load(); got != 1 {
		t.Fatalf("mqtt stale drops=%d, want 1", got)
	}
}

// --- transport selection ---

func TestResolveDetectionsTransport(t *testing.T) {
	cases := []struct{ in, want string }{
		{"", transportSSE},
		{"sse", transportSSE},
		{"mqtt", transportMQTT},
		{"MQTT", transportSSE},  // exact match only
		{"kafka", transportSSE}, // typos fail toward the proven default
		{" mqtt", transportSSE}, // no trimming: the value is operator-set
	}
	for _, c := range cases {
		if got := resolveDetectionsTransport(c.in); got != c.want {
			t.Errorf("resolveDetectionsTransport(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestLoadConfigDetectionsTransportEnv(t *testing.T) {
	t.Setenv("DETECTIONS_TRANSPORT", "mqtt")
	if got := loadConfig().DetectionsTransport; got != transportMQTT {
		t.Fatalf("DETECTIONS_TRANSPORT=mqtt → %q, want %q", got, transportMQTT)
	}
	t.Setenv("DETECTIONS_TRANSPORT", "bogus")
	if got := loadConfig().DetectionsTransport; got != transportSSE {
		t.Fatalf("DETECTIONS_TRANSPORT=bogus → %q, want %q", got, transportSSE)
	}
	t.Setenv("DETECTIONS_TRANSPORT", "")
	cfg := loadConfig()
	if cfg.DetectionsTransport != transportSSE {
		t.Fatalf("unset DETECTIONS_TRANSPORT → %q, want %q", cfg.DetectionsTransport, transportSSE)
	}
	if got := cfg.mqttDetectionsTopic(); got != "sev/camera/detections" {
		t.Fatalf("detections topic = %q", got)
	}
	if got := cfg.mqttHealthTopic(); got != "sev/camera/health/detector" {
		t.Fatalf("health topic = %q", got)
	}
	if got := cfg.MQTTClientID; got != "sev-notifier" {
		t.Fatalf("default MQTT_CLIENT_ID → %q, want sev-notifier", got)
	}
	// Configurable so a shadow/canary consumer can coexist with production:
	// same-ID clients evict each other's broker sessions.
	t.Setenv("MQTT_CLIENT_ID", "sev-notifier-shadow")
	if got := loadConfig().MQTTClientID; got != "sev-notifier-shadow" {
		t.Fatalf("MQTT_CLIENT_ID env override → %q", got)
	}
}

// TestNewPahoMQTTClientOptions pins the production dialer's contract: clean
// session, no library-internal reconnect (runMQTT owns the drop
// edge), ordered handler dispatch, and the configured broker address.
func TestNewPahoMQTTClientOptions(t *testing.T) {
	cfg := transportTestConfig()
	pc, ok := newPahoMQTTClient(cfg, func(string, []byte) {}, func(error) {}).(*pahoMQTTClient)
	if !ok {
		t.Fatalf("newPahoMQTTClient did not return a *pahoMQTTClient")
	}
	r := pc.c.OptionsReader()
	if !r.CleanSession() {
		t.Error("CleanSession must be true (newest-wins, no queued backlog)")
	}
	if r.AutoReconnect() {
		t.Error("AutoReconnect must be false: runMQTT owns reconnect so the drop edge reaches feedWatcher")
	}
	if r.ConnectRetry() {
		t.Error("ConnectRetry must be false: runMQTT owns the dial loop")
	}
	if !r.Order() {
		t.Error("OrderMatters must be true: the frame path is single-goroutine")
	}
	if got := r.ClientID(); got != "sev-notifier" {
		t.Errorf("ClientID = %q", got)
	}
	servers := r.Servers()
	if len(servers) != 1 || servers[0].String() != "tcp://127.0.0.1:1883" {
		t.Errorf("Servers = %v, want [tcp://127.0.0.1:1883]", servers)
	}

	// The client ID must follow config, not a baked constant: a fixed ID
	// would make any second consumer (shadow notifier during a migration
	// drill) evict the production broker session.
	cfg.MQTTClientID = "sev-notifier-shadow"
	pc, ok = newPahoMQTTClient(cfg, func(string, []byte) {}, func(error) {}).(*pahoMQTTClient)
	if !ok {
		t.Fatalf("newPahoMQTTClient did not return a *pahoMQTTClient")
	}
	r = pc.c.OptionsReader()
	if got := r.ClientID(); got != "sev-notifier-shadow" {
		t.Errorf("ClientID = %q, want the configured override", got)
	}
}

// --- identical observations across transports ---

// loadTransportFixture returns the shared golden payloads. The committed
// fixture carries a __TS__ placeholder that is stamped with fresh, strictly
// increasing timestamps at load time so frameClock adopts the frame's own
// clock (the ±5 min skew clamp would reject committed historical stamps);
// both transports then consume the SAME final bytes.
func loadTransportFixture(t *testing.T) [][]byte {
	t.Helper()
	raw, err := os.ReadFile("testdata/transport_frames.jsonl")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	base := time.Now()
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	payloads := make([][]byte, 0, len(lines))
	for i, line := range lines {
		ts := strconv.FormatInt(base.Add(time.Duration(i)*100*time.Millisecond).UnixMilli(), 10)
		payloads = append(payloads, []byte(strings.ReplaceAll(line, "__TS__", ts)))
	}
	return payloads
}

// TestTransportsProduceIdenticalObservations is the transport refactor gate:
// the same payload bytes delivered via SSE framing and via the MQTT handler
// must produce identical spatialPipeline observations — frame clock state,
// continuity metrics, machine states, and the exact emitted event sequence —
// because both transports share ingestFramePayload.
func TestTransportsProduceIdenticalObservations(t *testing.T) {
	payloads := loadTransportFixture(t)

	// SSE leg: serve every payload as one `data:` record, then close.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(": connected\n\n"))
		for _, p := range payloads {
			_, _ = w.Write([]byte("data: " + string(p) + "\n\n"))
		}
	}))
	t.Cleanup(srv.Close)

	ssePipeline, sseEvents, sseStop := newTransportTestPipeline(t, false)
	ssePipeline.cfg.SSEURL = srv.URL
	sseClock := &frameClock{metrics: ssePipeline.metrics}
	if err := ssePipeline.consumeSSEOnce(context.Background(), sseClock); err == nil ||
		!strings.Contains(err.Error(), "stream ended") {
		t.Fatalf("consumeSSEOnce err = %v, want 'stream ended'", err)
	}

	// MQTT leg: the same bytes through the message handler.
	mqttPipeline, mqttEvents, mqttStop := newTransportTestPipeline(t, false)
	mqttClock := &frameClock{metrics: mqttPipeline.metrics}
	for _, p := range payloads {
		mqttPipeline.handleMQTTMessage(mqttClock, mqttPipeline.cfg.mqttDetectionsTopic(), p)
	}

	sseStop()
	mqttStop()

	// Frame clock: same last frame number and same adopted timestamps.
	if sseClock.lastFrameNum != mqttClock.lastFrameNum || sseClock.numSeeded != mqttClock.numSeeded {
		t.Fatalf("frame-number state diverged: sse=%d/%v mqtt=%d/%v",
			sseClock.lastFrameNum, sseClock.numSeeded, mqttClock.lastFrameNum, mqttClock.numSeeded)
	}
	if !sseClock.lastTs.Equal(mqttClock.lastTs) {
		t.Fatalf("frame timestamps diverged: sse=%v mqtt=%v — the machines would run on different clocks", sseClock.lastTs, mqttClock.lastTs)
	}

	// Continuity + timestamp-repair metrics (below transport, must match).
	type frameCounters struct{ gaps, missed, restarts, fallback, clamped uint64 }
	counters := func(m *notifierMetrics) frameCounters {
		return frameCounters{
			gaps:     m.frameGaps.Load(),
			missed:   m.framesMissed.Load(),
			restarts: m.detectorRestarts.Load(),
			fallback: m.frameTimestampFallback.Load(),
			clamped:  m.frameTimestampClamped.Load(),
		}
	}
	sseCounters, mqttCounters := counters(ssePipeline.metrics), counters(mqttPipeline.metrics)
	if sseCounters != mqttCounters {
		t.Fatalf("frame metrics diverged: sse=%+v mqtt=%+v", sseCounters, mqttCounters)
	}
	// The fixture deliberately skips one frame number; both must have seen it.
	if sseCounters.gaps != 1 || sseCounters.missed != 1 {
		t.Fatalf("fixture gap not observed: %+v", sseCounters)
	}

	// Machine states.
	if sse, mqtt := ssePipeline.bikeM.State(), mqttPipeline.bikeM.State(); sse != mqtt {
		t.Fatalf("bike state diverged: sse=%v mqtt=%v", sse, mqtt)
	}
	if sse, mqtt := ssePipeline.personM.State(), mqttPipeline.personM.State(); sse != mqtt {
		t.Fatalf("person state diverged: sse=%v mqtt=%v", sse, mqtt)
	}
	// The fixture is sized to drive both machines PRESENT — a fixture that
	// exercised nothing would vacuously pass the comparisons above.
	if got := ssePipeline.bikeM.State(); got != dwellfsm.StatePresent {
		t.Fatalf("bike state = %v, want PRESENT (fixture must exercise the machines)", got)
	}

	// Emitted events: same count, same identity/kind/timestamp/EMA sequence.
	if len(*sseEvents) != len(*mqttEvents) {
		t.Fatalf("event counts diverged: sse=%d mqtt=%d", len(*sseEvents), len(*mqttEvents))
	}
	if len(*sseEvents) == 0 {
		t.Fatalf("fixture emitted no events; it must exercise the machines")
	}
	for i := range *sseEvents {
		se, me := (*sseEvents)[i], (*mqttEvents)[i]
		if se.StreamID != me.StreamID || se.Kind != me.Kind || !se.At.Equal(me.At) || se.EMAValue != me.EMAValue {
			t.Fatalf("event %d diverged:\n  sse : %+v\n  mqtt: %+v", i, se, me)
		}
	}

	// Transport-side counter: one delivery per fixture payload.
	if got := mqttPipeline.metrics.mqttMessages.Load(); got != uint64(len(payloads)) {
		t.Fatalf("mqtt_messages_total = %d, want %d", got, len(payloads))
	}
}

// --- consume session lifecycle ---

func TestConsumeMQTTOnce_SubscribesRoutesAndEnds(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, true)
	t.Cleanup(stopHub)
	h := newFakeMQTTHarness()
	clock := &frameClock{metrics: p.metrics}

	done := make(chan error, 1)
	go func() { done <- p.consumeMQTTOnce(context.Background(), clock, h.dial) }()

	waitForCondition(t, "both subscriptions", func() bool { return len(h.client.subscriptions()) == 2 })
	subs := h.client.subscriptions()
	want := map[string]bool{"sev/camera/detections": true, "sev/camera/health/detector": true}
	for _, s := range subs {
		if !want[s.topic] {
			t.Fatalf("unexpected subscription %q", s.topic)
		}
		if s.qos != 0 {
			t.Fatalf("subscription %q qos = %d, want 0 (newest-wins)", s.topic, s.qos)
		}
		delete(want, s.topic)
	}
	if len(want) != 0 {
		t.Fatalf("missing subscriptions: %v", want)
	}

	// A delivered frame reaches the shared frame path and is counted.
	h.deliver("sev/camera/detections", mqttEmptyFramePayload(7, time.Now()))
	waitForCondition(t, "delivered frame", func() bool { return p.metrics.mqttMessages.Load() == 1 })

	// Connection loss ends the session with an error (runMQTT then owns the
	// feed-down edge + backoff, mirroring runSSE). Waiting for session teardown
	// also joins the delivery worker before this test reads its frameClock.
	h.loseConnection(errors.New("broken pipe"))
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "mqtt session ended") {
			t.Fatalf("consumeMQTTOnce err = %v, want session-ended", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("consumeMQTTOnce did not return after connection loss")
	}
	if got := p.metrics.mqttMessages.Load(); got != 1 {
		t.Fatalf("mqtt_messages_total = %d, want 1", got)
	}
	if !clock.numSeeded || clock.lastFrameNum != 7 {
		t.Fatalf("frame did not reach the frame path: seeded=%v lastFrameNum=%d", clock.numSeeded, clock.lastFrameNum)
	}
	if h.client.disconnectCount() == 0 {
		t.Fatal("client was not disconnected on session end")
	}
	if got := p.metrics.mqttConnected.Load(); got != 0 {
		t.Fatalf("mqtt_connected = %d after session end, want 0", got)
	}
}

func TestRunMQTT_ConnectionLostFeedsFeedWatcherDropPath(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, true)
	t.Cleanup(stopHub)
	h := newFakeMQTTHarness()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan struct{})
	go func() { defer close(done); p.runMQTT(ctx, h.dial) }()

	waitForCondition(t, "subscriptions", func() bool { return len(h.client.subscriptions()) >= 2 })
	if p.feed.isFrozen() {
		t.Fatal("feed frozen before any drop")
	}

	h.loseConnection(errors.New("connection reset"))
	// The drop must reach feedWatcher's EXISTING connection-drop path (the
	// same feed.connectionDropped the SSE loop calls), freezing the machines.
	waitForCondition(t, "feed frozen after connection loss", p.feed.isFrozen)
	if got := p.metrics.mqttReconnects.Load(); got == 0 {
		t.Fatal("mqtt_reconnects_total not incremented after a lost session")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("runMQTT did not exit on ctx cancel")
	}
}

// TestRunMQTT_BrokerUnreachableFailsClosed: a broker that never accepts is the
// same fail-closed feed_down behavior as an unreachable SSE endpoint — the
// machines freeze, the dial loop keeps retrying, and nothing crashes.
func TestRunMQTT_BrokerUnreachableFailsClosed(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, true)
	t.Cleanup(stopHub)
	h := newFakeMQTTHarness()
	h.client.connectErr = errors.New("connect: connection refused")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan struct{})
	go func() { defer close(done); p.runMQTT(ctx, h.dial) }()

	waitForCondition(t, "feed frozen on unreachable broker", p.feed.isFrozen)
	if h.dialCount() == 0 {
		t.Fatal("dialer never invoked")
	}
	if got := p.metrics.mqttConnected.Load(); got != 0 {
		t.Fatalf("mqtt_connected = %d while unreachable, want 0", got)
	}

	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("runMQTT did not exit on ctx cancel")
	}
}

// --- Health topic is a supplement, never an authority ---

// TestMQTTHealthSupplementNeverBypassesStaleTimerAuthority verifies every
// clause of that rule at the handler level:
//
//  1. "online" never feeds liveness: a connected-but-silent detector still
//     trips the 30 s stale-frame timer.
//  2. "online" never restores a down feed — only a delivered frame does.
//  3. "offline" accelerates the DOWN edge (the one supplement allowed).
func TestMQTTHealthSupplementNeverBypassesStaleTimerAuthority(t *testing.T) {
	p, _, stopHub := newTransportTestPipeline(t, true)
	t.Cleanup(stopHub)
	clock := &frameClock{metrics: p.metrics}
	det, health := p.cfg.mqttDetectionsTopic(), p.cfg.mqttHealthTopic()

	// A real frame starts the feed healthy.
	p.handleMQTTMessage(clock, det, mqttEmptyFramePayload(1, time.Now()))
	if p.feed.isFrozen() {
		t.Fatal("feed frozen after a live frame")
	}

	// (1) Retained/live "online" plus silence: the stale timer must still
	// declare the feed down. Health can never attest the frame-flow leg.
	p.handleMQTTMessage(clock, health, []byte("online"))
	p.feed.checkTimeout(time.Now().Add(p.cfg.FeedDownAfter + time.Second))
	if !p.feed.isFrozen() {
		t.Fatal("health online kept a silent feed alive — the stale timer must stay authoritative")
	}

	// (2) "online" while down must not restore or unfreeze anything.
	p.handleMQTTMessage(clock, health, []byte("online"))
	if !p.feed.isFrozen() {
		t.Fatal("health online restored a down feed — only a delivered frame may")
	}

	// Only a real frame restores (and rebaselines) the machines.
	p.handleMQTTMessage(clock, det, mqttEmptyFramePayload(2, time.Now()))
	if p.feed.isFrozen() {
		t.Fatal("delivered frame did not restore the feed")
	}

	// (3) "offline" (LWT or clean-shutdown publish) accelerates the down
	// edge through the existing connection-drop path.
	p.handleMQTTMessage(clock, health, []byte("offline"))
	if !p.feed.isFrozen() {
		t.Fatal("health offline did not accelerate the feed-down edge")
	}

	// And a frame after the accelerated edge restores again — the supplement
	// composes with the frame-flow rules instead of replacing them.
	p.handleMQTTMessage(clock, det, mqttEmptyFramePayload(3, time.Now()))
	if p.feed.isFrozen() {
		t.Fatal("feed did not restore after the accelerated down edge")
	}
}

// TestMQTTRetainedStateTopicsNeverReachFramePath: state/* topics are for
// late-joining display consumers; they are not frames and must not touch the
// frame clock, the machines, or the message counter.
func TestMQTTRetainedStateTopicsNeverReachFramePath(t *testing.T) {
	p, events, stopHub := newTransportTestPipeline(t, false)
	clock := &frameClock{metrics: p.metrics}

	scenePayload := []byte(`{"level":"valid","reason":"ok","zone_spec":{"schema":"swift-edge-vision.zone-spec/v1","revision":15,"content_sha256":"abc","camera_id":"driveway"}}`)
	p.handleMQTTMessage(clock, "sev/camera/state/scene_validity", scenePayload)
	p.handleMQTTMessage(clock, "sev/camera/state/zones_ack", []byte(`{"schema":"swift-edge-vision.zone-spec/v1","revision":15}`))
	p.handleMQTTMessage(clock, "sev/camera/some/future/topic", []byte(`{"frameNum":99}`))

	if clock.tsSeeded || clock.numSeeded {
		t.Fatalf("non-detections topic reached the frame clock: tsSeeded=%v numSeeded=%v", clock.tsSeeded, clock.numSeeded)
	}
	if got := p.metrics.mqttMessages.Load(); got != 0 {
		t.Fatalf("mqtt_messages_total = %d for non-frame topics, want 0", got)
	}
	if got := p.bikeM.State(); got != dwellfsm.StateAbsent {
		t.Fatalf("bike machine moved on a non-frame topic: %v", got)
	}
	stopHub()
	if len(*events) != 0 {
		t.Fatalf("non-frame topics emitted %d events", len(*events))
	}
}
