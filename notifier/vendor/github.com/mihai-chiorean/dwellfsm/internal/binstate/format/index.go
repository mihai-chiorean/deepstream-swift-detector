package format

import (
	"bytes"
	"fmt"
	"iter"
	"math"
)

// Bounded digest-to-entry index primitives (ADR 0011 A.3). The startup index
// stores one compact length-framed identity copy per live stream in a
// chunked, capacity-bounded arena — not six Go strings and not one copy per
// historical record. Each entry stores a checked uint32 virtual arena address
// chunk_index*65536+offset_in_chunk; a key never straddles a chunk. This
// slice ships the pure in-memory structure; the checkpoint/WAL scan that
// feeds it is slice 2.
const indexKeyChunkBytes = 65536

// IndexEntry is the per-identity value the index stores: where the latest
// record for that identity lives.
type IndexEntry struct {
	// Offset is the record's byte offset within its container file.
	Offset int64
	// Length is the complete framed record length (header+payload+trailer).
	Length uint32
	// Sequence is the record sequence that produced this entry; a WAL upsert
	// replaces the entry for the same full identity.
	Sequence uint64
}

// indexSlot flattens IndexEntry's fields rather than embedding the struct:
// embedding pads the entry to its own 24-byte layout and the slot to 40
// bytes, while the flat field order packs a slot into 32 bytes. At the
// 100k-identity evidence scale that 8-byte difference is what keeps index
// metadata inside the ADR 0011 budget of 72 B/identity excluding the key
// copy (gated by the slice-2 scan-budget test).
type indexSlot struct {
	offset   int64
	sequence uint64
	length   uint32
	// keyAddr is the virtual arena address chunk*65536+offset.
	keyAddr uint32
	// next is a 1-based link to the next slot sharing this digest; 0 ends
	// the chain.
	next   uint32
	keyLen uint16
}

func (s *indexSlot) entryValue() IndexEntry {
	return IndexEntry{Offset: s.offset, Length: s.length, Sequence: s.sequence}
}

func (s *indexSlot) setEntry(e IndexEntry) {
	s.offset, s.length, s.sequence = e.Offset, e.Length, e.Sequence
}

// Index is the bounded digest→latest-entry index. Insert enforces the
// identity-count, collision-chain, key-length, and arena-address limits
// before any growth. It is not safe for concurrent use; the owning store
// serializes access (slice 3).
type Index struct {
	lim     Limits
	heads   map[[16]byte]uint32
	slots   []indexSlot
	chunks  [][]byte
	used    int // bytes used in the last chunk
	entries int
}

// NewIndex returns an empty bounded index. lim is validated once here;
// zero-valued fields expand to defaults.
func NewIndex(lim Limits) (*Index, error) {
	if err := lim.Validate(); err != nil {
		return nil, err
	}
	return &Index{
		lim:   lim.normalized(),
		heads: make(map[[16]byte]uint32),
	}, nil
}

// Len returns the number of live identities.
func (x *Index) Len() int {
	return x.entries
}

// Insert upserts the entry for one full identity. framedKey is the
// length-framed six-field identity (Identity.AppendFramedKey); digest is the
// record header's 128-bit key digest, taken as a parameter so tests can force
// exact collision chains (production always passes Identity.Digest()).
//
// A repeated identity under the same digest updates its entry in place (WAL
// latest-state upsert semantics) without growing anything. A true collision
// appends to the digest's chain only below the configured chain cap; the
// identity count and arena address are likewise checked before any growth, so
// a rejected Insert has allocated nothing.
func (x *Index) Insert(digest [16]byte, framedKey []byte, entry IndexEntry) error {
	if len(framedKey) < 12 || len(framedKey) > MaxFramedKeyBytes {
		return fmt.Errorf("%w: framed identity key is %d bytes; valid range is [12,%d]",
			ErrLimit, len(framedKey), MaxFramedKeyBytes)
	}
	chainLen := 0
	for link := x.heads[digest]; link != 0; link = x.slots[link-1].next {
		slot := &x.slots[link-1]
		if x.keyEqual(slot, framedKey) {
			slot.setEntry(entry)
			return nil
		}
		chainLen++
	}
	if chainLen >= x.lim.MaxDigestChain {
		return fmt.Errorf("%w: digest %x already has %d identities; configured chain cap is %d",
			ErrDigestCollisionLimit, digest, chainLen, x.lim.MaxDigestChain)
	}
	if x.entries >= x.lim.MaxIndexedIdentities {
		return fmt.Errorf("%w: index already holds %d identities; configured maximum is %d",
			ErrLimit, x.entries, x.lim.MaxIndexedIdentities)
	}
	addr, err := x.reserveKey(len(framedKey))
	if err != nil {
		return err
	}
	chunk := x.chunks[len(x.chunks)-1]
	copy(chunk[x.used:], framedKey)
	x.used += len(framedKey)
	x.slots = append(x.slots, indexSlot{
		offset:   entry.Offset,
		sequence: entry.Sequence,
		length:   entry.Length,
		keyAddr:  addr,
		next:     x.heads[digest],
		keyLen:   uint16(len(framedKey)),
	})
	x.heads[digest] = uint32(len(x.slots))
	x.entries++
	return nil
}

// reserveKey ensures the tail chunk can hold keyLen bytes without straddling
// a chunk boundary and returns the checked virtual address. Overflow of the
// uint32 virtual address space is rejected before allocation.
func (x *Index) reserveKey(keyLen int) (uint32, error) {
	if len(x.chunks) == 0 || x.used+keyLen > indexKeyChunkBytes {
		nextChunk := uint64(len(x.chunks))
		if nextChunk*indexKeyChunkBytes+uint64(keyLen) > math.MaxUint32+1 {
			return 0, fmt.Errorf("%w: key arena virtual address space exhausted at %d chunks",
				ErrLimit, nextChunk)
		}
		x.chunks = append(x.chunks, make([]byte, indexKeyChunkBytes))
		x.used = 0
	}
	return uint32((len(x.chunks)-1)*indexKeyChunkBytes + x.used), nil
}

// Lookup resolves one full identity. The digest selects the chain; full
// framed-key equality resolves it, so a digest collision never returns
// another identity. Allocation-free.
func (x *Index) Lookup(digest [16]byte, framedKey []byte) (IndexEntry, bool) {
	for link := x.heads[digest]; link != 0; link = x.slots[link-1].next {
		slot := &x.slots[link-1]
		if x.keyEqual(slot, framedKey) {
			return slot.entryValue(), true
		}
	}
	return IndexEntry{}, false
}

// All yields every live identity's length-framed key and latest entry in
// first-insertion order (a WAL upsert updates an identity's entry in place,
// so the order is the order identities were first seen by the feeding scan).
// The yielded key slice is a borrowed view into the index's key arena: it is
// valid only for the duration of that yield and must not be retained or
// modified.
//
// Additive in slice 2 (the read-only scanner/reader layer): iterating live
// identities needs exactly the key copy and entry the index already owns, so
// a borrowed view avoids forcing the caller into a second per-identity copy.
func (x *Index) All() iter.Seq2[[]byte, IndexEntry] {
	return func(yield func([]byte, IndexEntry) bool) {
		for i := range x.slots {
			slot := &x.slots[i]
			if !yield(x.slotKey(slot), slot.entryValue()) {
				return
			}
		}
	}
}

// Slot returns live identity i's length-framed key and latest entry in the
// same first-insertion order All iterates; i must be in [0, Len()). The key
// is a borrowed arena view exactly like All's — valid only while the index
// is alive and never to be modified.
//
// Additive in slice 4 (compaction): the compactor sorts a bounded
// digest+slot scratch slice (20 bytes per identity, inside the ADR 0011
// compaction scratch budget of 40 B/identity) and then resolves each slot
// positionally, so it never copies keys or entries into a second
// per-identity structure.
func (x *Index) Slot(i int) ([]byte, IndexEntry) {
	slot := &x.slots[i]
	return x.slotKey(slot), slot.entryValue()
}

func (x *Index) slotKey(slot *indexSlot) []byte {
	chunk := x.chunks[int(slot.keyAddr)/indexKeyChunkBytes]
	off := int(slot.keyAddr) % indexKeyChunkBytes
	return chunk[off : off+int(slot.keyLen) : off+int(slot.keyLen)]
}

func (x *Index) keyEqual(slot *indexSlot, framedKey []byte) bool {
	return bytes.Equal(x.slotKey(slot), framedKey)
}
