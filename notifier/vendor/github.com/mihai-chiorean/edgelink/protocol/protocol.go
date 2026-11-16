// Package protocol is the single source of truth for the edgelink wire
// contract: the device-dials-out WebRTC signaling envelope and the two
// Server-Sent-Events data shapes the dashboard consumes.
//
// It is the ONLY package both the rendezvous server and the device bridge
// import; server and bridge never import each other. Consolidating the
// envelope here kills the historic duplication where the server defined a Msg
// type and the bridge defined a parallel msg* set that could silently skew.
//
// The signaling protocol (v0) is described in
// docs/streaming-rendezvous-design.md (the prose source of truth). Keep the Msg
// type and the constants below in sync with that table; this package is the
// machine-checkable Go view of it.
package protocol

import "encoding/json"

// ProtocolVersion is the wire-protocol version. Today both sides assume v0
// implicitly; echoing this in register/hello buys a clean skew-detection point
// later. The v0 posture is assert-and-fail (the fleet and server deploy
// together), not negotiate — see docs/streaming-substrate-extraction.md §9.
const ProtocolVersion = "v0"

// Message type constants — the `type` field of every envelope.
//
// Verb directions (D=device, R=rendezvous, V=viewer):
//
//	register  D→R   {device_id}
//	hello     R→D   {ok, heartbeat_sec}
//	ping      both
//	pong      both
//	watch     V→R   {device_id}
//	start     R→D / R→V   {session_id, src?}
//	sdp       both via R  {session_id, role, sdp}
//	ice       both via R  {session_id, candidate}
//	close     any         {session_id, reason?}
//	error     R→any       {session_id?, code, message}
const (
	TypeRegister = "register"
	TypeHello    = "hello"
	TypePing     = "ping"
	TypePong     = "pong"
	TypeWatch    = "watch"
	TypeStart    = "start"
	TypeSDP      = "sdp"
	TypeICE      = "ice"
	TypeClose    = "close"
	TypeError    = "error"
)

// Error codes carried by an error message (the `code` field).
const (
	CodeBadMessage     = "bad_message"     // malformed/unknown envelope
	CodeDeviceOffline  = "device_offline"  // watch for an unknown/offline device
	CodeUnknownSession = "unknown_session" // sdp/ice/close for a session we don't know
	CodeProtocol       = "protocol"        // protocol violation (e.g. missing register)
	CodePeerGone       = "peer_gone"       // the other side of the session dropped
	CodeInternal       = "internal"        // server-side failure
)

// SDP roles carried by a sdp message (the `role` field).
const (
	RoleOffer  = "offer"
	RoleAnswer = "answer"
)

// Msg is the single JSON envelope used on every signaling WebSocket. Fields are
// omitempty so a relayed message carries only what its type defines. The
// rendezvous never inspects SDP or Candidate — they are forwarded verbatim.
//
// Candidate is json.RawMessage because the rendezvous relays it byte-for-byte
// without parsing. The viewer sends a JSON value (commonly a JSON string), the
// server forwards the raw bytes, and the bridge decodes the string at its
// go2rtc boundary. Keeping it raw here is what lets the relay stay model-blind.
type Msg struct {
	Type      string `json:"type"`
	SessionID string `json:"session_id,omitempty"`
	DeviceID  string `json:"device_id,omitempty"`

	// hello
	OK           bool `json:"ok,omitempty"`
	HeartbeatSec int  `json:"heartbeat_sec,omitempty"`

	// start — Src is the go2rtc stream name the viewer wants (default "relayed").
	// The bridge uses it to build the WHEP URL: /api/webrtc?src=<Src>.
	Src string `json:"src,omitempty"`

	// sdp
	Role string `json:"role,omitempty"` // "offer" | "answer"
	SDP  string `json:"sdp,omitempty"`

	// ice
	Candidate json.RawMessage `json:"candidate,omitempty"` // verbatim, not parsed

	// close / error
	Reason  string `json:"reason,omitempty"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
}

// ErrorMsg builds an error envelope.
func ErrorMsg(sessionID, code, message string) Msg {
	return Msg{Type: TypeError, SessionID: sessionID, Code: code, Message: message}
}

// Marshal JSON-encodes m. It cannot fail for a well-formed Msg (no channel or
// func fields); a marshal error is a programming error and panics so it is
// caught in development rather than silently dropping a control message.
func Marshal(m Msg) []byte {
	b, err := json.Marshal(m)
	if err != nil {
		panic("edgelink/protocol: marshal Msg: " + err.Error())
	}
	return b
}

// Unmarshal decodes one envelope from raw wire bytes.
func Unmarshal(data []byte) (Msg, error) {
	var m Msg
	if err := json.Unmarshal(data, &m); err != nil {
		return Msg{}, err
	}
	return m, nil
}
