// mqtt.go — MQTT detections consumer (dark by default).
//
// Selected with DETECTIONS_TRANSPORT=mqtt (default "sse", see main.go). The
// consumer subscribes to the broker's detections topic with QoS 0 and a clean
// session — newest-wins is the correct semantic at ~20 FPS; retained topics
// cover late-joiner state — and feeds every payload through the SAME frame
// path as the SSE consumer (spatialPipeline.ingestFramePayload → frameClock →
// processSpatialFrame). The payload bytes are byte-identical to the SSE
// `data:` payload during migration, so nothing below the framing layer knows
// which transport delivered the frame.
//
// Feed-loss semantics (feedloss.go stays authoritative):
//
//   - A lost broker connection calls feedWatcher.connectionDropped — the very
//     function the SSE path calls when its stream ends — freezing the
//     machines fail-closed while runMQTT's capped backoff reconnects.
//   - Broker unreachable at startup is the same path: connect fails,
//     connectionDropped fires, the retry loop keeps dialing. No crash, no
//     alert — identical to SSE-unreachable.
//   - The retained we/<camera>/health/detector topic is a liveness SUPPLEMENT
//     only: "offline" (the detector's LWT, or its clean-shutdown publish)
//     accelerates the DOWN edge through the same connectionDropped path.
//     "online" is deliberately ignored as a liveness input — no out-of-band
//     signal can attest the detector→notifier transport leg, so nothing here
//     unfreezes machines or feeds the stale-frame timer: only a delivered
//     frame restores (feedWatcher.onFrameArrival), and the 30 s stale-frame
//     timer remains the authority for a wedged-but-connected pipeline.
//
// Retained state topics (we/<camera>/state/*) are NOT subscribed: they exist
// for late-joining display consumers; the notifier derives scene validity
// from the frames themselves. handleMQTTMessage drops anything that is not
// the detections or health topic, so a stray retained message can never be
// parsed as a frame.
package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
)

const (
	transportSSE  = "sse"
	transportMQTT = "mqtt"
)

// resolveDetectionsTransport normalizes DETECTIONS_TRANSPORT. Anything but
// the exact value "mqtt" — empty, "sse", or a typo — selects SSE, the proven
// default, so misconfiguration can never dark the alert path.
func resolveDetectionsTransport(v string) string {
	if v == transportMQTT {
		return transportMQTT
	}
	return transportSSE
}

// Topic map, shared with the detector's dual-publish
// side via the same MQTT_TOPIC_PREFIX env default.
func (c config) mqttDetectionsTopic() string { return c.MQTTTopicPrefix + "/detections" }
func (c config) mqttHealthTopic() string     { return c.MQTTTopicPrefix + "/health/detector" }

const (
	mqttInitialBackoff = 1 * time.Second // mirror runSSE's reconnect policy
	mqttMaxBackoff     = 30 * time.Second
	mqttOpTimeout      = 10 * time.Second // connect/subscribe token waits
	mqttKeepAlive      = 30 * time.Second
	mqttDisconnectMs   = 250 // paho Disconnect quiesce, milliseconds
	// Match the detector SSE broadcaster's bufferingNewest(4) contract. A
	// connected MQTT/TCP subscriber can otherwise receive the entire kernel
	// socket backlog after it resumes reading; Mosquitto's
	// max_queued_messages does not bound bytes already accepted by TCP.
	mqttDetectionBufferCapacity = 4
	// Detector and notifier share CLOCK_REALTIME on one host. Two seconds is
	// deliberately generous compared with the normal sub-millisecond
	// loopback path, while still preventing a resumed socket from replaying a
	// multi-second stale camera timeline into the FSMs.
	mqttMaxFrameAge = 2 * time.Second
)

// mqttToken is the narrow slice of paho's Token the consumer needs.
// paho's mqtt.Token satisfies it structurally.
type mqttToken interface {
	WaitTimeout(time.Duration) bool
	Error() error
}

// mqttClient is the narrow client seam runMQTT drives, so tests inject a fake
// and the paho dependency stays confined to newPahoMQTTClient.
type mqttClient interface {
	// Connect dials the broker configured at construction.
	Connect() mqttToken
	// Subscribe registers a topic at the given QoS; deliveries arrive on the
	// onMessage callback given to the dialer.
	Subscribe(topic string, qos byte) mqttToken
	// Disconnect closes the connection, waiting up to quiesce milliseconds.
	Disconnect(quiesce uint)
}

// mqttDialer builds a client wired to the two consumer callbacks. onMessage
// receives every delivered message (any subscribed topic); onConnectionLost
// fires when an ESTABLISHED connection drops. A fresh client is dialed per
// consume session, mirroring the SSE consumer's one-request-per-session shape.
type mqttDialer func(cfg config, onMessage func(topic string, payload []byte), onConnectionLost func(error)) mqttClient

// newPahoMQTTClient is the production dialer.
//
// Deliberate options:
//   - ClientID from config (MQTT_CLIENT_ID): client IDs are broker session
//     keys — a second client connecting with the same ID evicts the first —
//     so a shadow/canary consumer needs its own ID to coexist with the
//     production one (see config.MQTTClientID).
//   - CleanSession(true): no queued backlog on reconnect; the
//     detections stream is newest-wins and retained topics cover state.
//   - AutoReconnect/ConnectRetry off: runMQTT owns reconnect + backoff so the
//     drop edge always reaches feedWatcher.connectionDropped (paho's internal
//     reconnect would hide it), exactly like runSSE owns its dial loop.
//   - OrderMatters(true) (also paho's default): all message callbacks run
//     sequentially on the client's router goroutine, preserving the
//     single-goroutine discipline frameClock and the machines require —
//     the MQTT sessions are strictly sequential (a new client is dialed only
//     after the previous connection reported lost), so the frame path stays
//     effectively single-threaded across reconnects, as with SSE.
func newPahoMQTTClient(cfg config, onMessage func(topic string, payload []byte), onConnectionLost func(error)) mqttClient {
	opts := mqtt.NewClientOptions().
		AddBroker(fmt.Sprintf("tcp://%s:%s", cfg.MQTTBrokerHost, cfg.MQTTBrokerPort)).
		SetClientID(cfg.MQTTClientID).
		SetCleanSession(true).
		SetAutoReconnect(false).
		SetConnectRetry(false).
		SetOrderMatters(true).
		SetKeepAlive(mqttKeepAlive).
		SetConnectTimeout(mqttOpTimeout).
		SetConnectionLostHandler(func(_ mqtt.Client, err error) { onConnectionLost(err) })
	return &pahoMQTTClient{c: mqtt.NewClient(opts), onMessage: onMessage}
}

type pahoMQTTClient struct {
	c         mqtt.Client
	onMessage func(topic string, payload []byte)
}

func (p *pahoMQTTClient) Connect() mqttToken { return p.c.Connect() }

func (p *pahoMQTTClient) Subscribe(topic string, qos byte) mqttToken {
	return p.c.Subscribe(topic, qos, func(_ mqtt.Client, m mqtt.Message) {
		p.onMessage(m.Topic(), m.Payload())
	})
}

func (p *pahoMQTTClient) Disconnect(quiesce uint) { p.c.Disconnect(quiesce) }

type mqttDelivery struct {
	topic   string
	payload []byte
}

// mqttDeliveryBuffer keeps Paho's ordered router callback non-blocking while
// preserving one sequential owner for frameClock and the FSMs. Detection
// frames are bounded newest-wins; low-rate health messages are never selected
// as eviction victims and retain their exact position relative to frames.
//
// Paho owns message payload bytes after the callback returns, so enqueue makes
// an explicit copy before publishing the delivery to the worker.
type mqttDeliveryBuffer struct {
	mu              sync.Mutex
	pending         []mqttDelivery
	notify          chan struct{}
	closed          bool
	detectionsTopic string
	detectionCap    int
}

func newMQTTDeliveryBuffer(detectionsTopic string, detectionCap int) *mqttDeliveryBuffer {
	return &mqttDeliveryBuffer{
		notify:          make(chan struct{}, 1),
		detectionsTopic: detectionsTopic,
		detectionCap:    detectionCap,
	}
}

// enqueue returns the number of older detection frames evicted (zero or one)
// and whether the delivery was accepted. A closed session rejects late Paho
// callbacks without allowing work to leak into the next session.
func (b *mqttDeliveryBuffer) enqueue(topic string, payload []byte) (int, bool) {
	copyPayload := append([]byte(nil), payload...)

	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return 0, false
	}
	dropped := 0
	if topic == b.detectionsTopic && b.detectionCap > 0 {
		detectionCount := 0
		for _, delivery := range b.pending {
			if delivery.topic == b.detectionsTopic {
				detectionCount++
			}
		}
		if detectionCount >= b.detectionCap {
			for i, delivery := range b.pending {
				if delivery.topic != b.detectionsTopic {
					continue
				}
				copy(b.pending[i:], b.pending[i+1:])
				b.pending[len(b.pending)-1] = mqttDelivery{}
				b.pending = b.pending[:len(b.pending)-1]
				dropped = 1
				break
			}
		}
	}
	b.pending = append(b.pending, mqttDelivery{topic: topic, payload: copyPayload})
	b.mu.Unlock()

	select {
	case b.notify <- struct{}{}:
	default:
	}
	return dropped, true
}

func (b *mqttDeliveryBuffer) next(ctx context.Context) (mqttDelivery, bool) {
	for {
		select {
		case <-ctx.Done():
			return mqttDelivery{}, false
		default:
		}

		b.mu.Lock()
		if b.closed {
			b.mu.Unlock()
			return mqttDelivery{}, false
		}
		if len(b.pending) != 0 {
			delivery := b.pending[0]
			copy(b.pending, b.pending[1:])
			b.pending[len(b.pending)-1] = mqttDelivery{}
			b.pending = b.pending[:len(b.pending)-1]
			b.mu.Unlock()
			return delivery, true
		}
		b.mu.Unlock()

		select {
		case <-ctx.Done():
			return mqttDelivery{}, false
		case <-b.notify:
		}
	}
}

func (b *mqttDeliveryBuffer) close() {
	b.mu.Lock()
	b.closed = true
	clear(b.pending)
	b.pending = nil
	b.mu.Unlock()
	select {
	case b.notify <- struct{}{}:
	default:
	}
}

// runMQTT is the MQTT counterpart of runSSE: consume sessions in a loop with
// capped exponential backoff, declaring the feed down between sessions so the
// machines freeze during the gap. One frameClock across reconnects keeps
// machine timestamps monotonic, exactly as with SSE.
func (p *spatialPipeline) runMQTT(ctx context.Context, dial mqttDialer) {
	log, feed := p.log, p.feed
	clock := &frameClock{metrics: p.metrics}
	backoff := mqttInitialBackoff
	for {
		if ctx.Err() != nil {
			return
		}
		err := p.consumeMQTTOnce(ctx, clock, dial)
		if ctx.Err() != nil {
			return
		}
		if p.metrics != nil {
			p.metrics.mqttReconnects.Add(1)
		}
		// The broker session ended (not a shutdown): unambiguous feed-loss on
		// the transport leg. Same fail-closed edge as the SSE drop — freeze
		// during the reconnect backoff; the next delivered frame restores.
		if feed != nil {
			feed.connectionDropped(time.Now())
		}
		log.Info("mqtt_reconnecting", "backoff", backoff.String(), "err", errStr(err))
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff *= 2
		if backoff > mqttMaxBackoff {
			backoff = mqttMaxBackoff
		}
	}
}

// consumeMQTTOnce dials one broker session: connect, subscribe to the
// detections + detector-health topics, then block until the connection is
// lost or ctx is cancelled. Message handling happens on the client's router
// goroutine via handleMQTTMessage.
func (p *spatialPipeline) consumeMQTTOnce(ctx context.Context, clock *frameClock, dial mqttDialer) error {
	log, cfg, feed := p.log, p.cfg, p.feed

	deliveries := newMQTTDeliveryBuffer(cfg.mqttDetectionsTopic(), mqttDetectionBufferCapacity)
	workerCtx, stopWorker := context.WithCancel(ctx)
	workerDone := make(chan struct{})
	go func() {
		defer close(workerDone)
		for {
			delivery, ok := deliveries.next(workerCtx)
			if !ok {
				return
			}
			p.handleMQTTMessage(clock, delivery.topic, delivery.payload)
		}
	}()
	defer func() {
		stopWorker()
		deliveries.close()
		<-workerDone
	}()

	lost := make(chan error, 1)
	client := dial(cfg,
		func(topic string, payload []byte) {
			dropped, accepted := deliveries.enqueue(topic, payload)
			if accepted && dropped != 0 && p.metrics != nil {
				p.metrics.mqttBufferDropped.Add(uint64(dropped))
			}
		},
		func(err error) {
			if p.metrics != nil {
				p.metrics.mqttConnected.Store(0)
			}
			select {
			case lost <- err:
			default:
			}
		},
	)

	if err := waitMQTTToken(client.Connect()); err != nil {
		return fmt.Errorf("mqtt connect: %w", err)
	}
	defer client.Disconnect(mqttDisconnectMs)
	if p.metrics != nil {
		p.metrics.mqttConnected.Store(1)
		defer p.metrics.mqttConnected.Store(0)
	}
	log.Info("mqtt_connected",
		"broker", cfg.MQTTBrokerHost+":"+cfg.MQTTBrokerPort,
		"detections_topic", cfg.mqttDetectionsTopic(),
		"health_topic", cfg.mqttHealthTopic(),
	)
	// A live broker session is liveness, exactly like an open SSE connection:
	// seed the last-frame clock so a connected-but-quiet startup is not
	// declared down before the first frame. Does not clear an active
	// feed-down — only a real frame does (onFrameArrival).
	if feed != nil {
		feed.onConnected(time.Now())
	}

	// QoS 0 on both: detections are newest-wins by design, and the health
	// topic's retained value is re-delivered on every subscribe anyway.
	for _, topic := range []string{cfg.mqttDetectionsTopic(), cfg.mqttHealthTopic()} {
		if err := waitMQTTToken(client.Subscribe(topic, 0)); err != nil {
			return fmt.Errorf("mqtt subscribe %s: %w", topic, err)
		}
	}

	select {
	case <-ctx.Done():
		return nil
	case err := <-lost:
		if err == nil {
			err = errors.New("connection lost")
		}
		return fmt.Errorf("mqtt session ended: %w", err)
	}
}

func waitMQTTToken(t mqttToken) error {
	if !t.WaitTimeout(mqttOpTimeout) {
		return errors.New("timeout")
	}
	return t.Error()
}

// handleMQTTMessage routes one delivered message. Only the detections topic
// enters the frame path; the health topic is a down-edge
// supplement only; everything else (retained state/*, future topics) is ignored —
// those are not frames and must never reach the machines.
func (p *spatialPipeline) handleMQTTMessage(clock *frameClock, topic string, payload []byte) {
	switch topic {
	case p.cfg.mqttDetectionsTopic():
		if p.metrics != nil {
			p.metrics.mqttMessages.Add(1)
		}
		p.ingestFramePayload(clock, payload, transportMQTT)
	case p.cfg.mqttHealthTopic():
		p.handleDetectorHealth(payload)
	default:
	}
}

// handleDetectorHealth applies the health-topic supplement. "offline" — the
// detector's LWT firing, or its clean-shutdown publish — accelerates the
// feed-down edge through the same connectionDropped path the transport drop
// uses: faster than the 30 s stale timer for process death, and fail-closed
// by construction (idempotent while already down). Every other value,
// "online" included, is log-only: the stale-frame timer stays the liveness
// authority, and only a delivered frame may restore or feed liveness.
func (p *spatialPipeline) handleDetectorHealth(payload []byte) {
	status := strings.TrimSpace(string(payload))
	if status == "offline" {
		p.log.Info("mqtt_detector_health_offline — accelerating feed-down edge")
		if p.feed != nil {
			p.feed.connectionDropped(time.Now())
		}
		return
	}
	p.log.Info("mqtt_detector_health", "status", status)
}
