package binstate

import "github.com/mihai-chiorean/dwellfsm/internal/binstate/format"

// BuildRecord is one logical record handed to BuildStore: a validated
// identity and its encoded state payload (format.AppendState output). The
// `dwellfsm state import` tool builds these from validated JSONL snapshots.
type BuildRecord struct {
	Identity format.Identity
	Payload  []byte
}
