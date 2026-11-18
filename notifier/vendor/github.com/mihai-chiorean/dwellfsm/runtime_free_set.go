package dwellfsm

import (
	"fmt"
	"math/bits"
	"sync/atomic"
)

const registrationFreeSetLevels = 4

// registrationFreeSet is a lazy 64-way hierarchy whose level-zero bits are
// the sole authority for reusable-slot membership. The upper levels summarize
// non-empty child words, so allocation finds one reusable slot in four fixed
// word reads rather than walking a list or scanning the arena.
//
// All word access is atomic. Ordinary mutation is still serialized by
// handleMu, while an exclusive RegistrationSet.Close commit may OR distinct
// prevalidated targets from multiple shard workers. Slice growth happens only
// during locked preparation, before such a commit is published.
type registrationFreeSet struct {
	levels [registrationFreeSetLevels][]uint64
	count  atomic.Uint32
}

type registrationFreeSetPreparation struct {
	levels [registrationFreeSetLevels][]uint64
}

func (s *registrationFreeSet) prepareReservationLocked(index uint32) (registrationFreeSetPreparation, error) {
	preparation := registrationFreeSetPreparation{levels: s.levels}
	if err := s.prepareExclusiveAddLocked(index); err != nil {
		s.levels = preparation.levels
		return registrationFreeSetPreparation{}, err
	}
	return preparation, nil
}

func (s *registrationFreeSet) rollbackPreparationLocked(preparation registrationFreeSetPreparation) {
	s.levels = preparation.levels
}

func registrationFreeSetIndexes(index uint32) (words, bitIndexes [registrationFreeSetLevels]uint32) {
	bitIndex := index
	for level := 0; level < registrationFreeSetLevels; level++ {
		words[level] = bitIndex >> 6
		bitIndexes[level] = bitIndex & 63
		bitIndex = words[level]
	}
	return words, bitIndexes
}

func growRegistrationFreeWords(words []uint64, required uint32) []uint64 {
	if uint32(len(words)) > required {
		return words
	}
	newLen := len(words) * 2
	if newLen == 0 {
		newLen = 1
	}
	if minimum := int(required) + 1; newLen < minimum {
		newLen = minimum
	}
	grown := make([]uint64, newLen)
	for i := range words {
		atomic.StoreUint64(&grown[i], atomic.LoadUint64(&words[i]))
	}
	return grown
}

// prepareExclusiveAddLocked materializes the four-word path needed by a later
// allocation-free add. It must run under the registry's exclusive locks and
// before any parallel exclusive commit starts.
func (s *registrationFreeSet) prepareExclusiveAddLocked(index uint32) error {
	if uint64(index) >= streamHandleSlotMask {
		return fmt.Errorf("%w: reusable-slot index exceeds handle space", ErrRegistrationInvariant)
	}
	words, _ := registrationFreeSetIndexes(index)
	for level := 0; level < registrationFreeSetLevels; level++ {
		s.levels[level] = growRegistrationFreeWords(s.levels[level], words[level])
	}
	return nil
}

func registrationFreeWord(words []uint64, index uint32) uint64 {
	if index >= uint32(len(words)) {
		return 0
	}
	return atomic.LoadUint64(&words[index])
}

func registrationFreeBit(words []uint64, word, bit uint32) bool {
	return registrationFreeWord(words, word)&(uint64(1)<<bit) != 0
}

// validateExclusiveAddLocked proves that target is absent and that each
// summary bit on its exact path agrees before a caller starts any membership
// mutation. The global count/root relationship is checked as well.
func (s *registrationFreeSet) validateExclusiveAddLocked(index uint32) error {
	if uint64(index) >= streamHandleSlotMask {
		return fmt.Errorf("%w: reusable-slot target exceeds handle space", ErrRegistrationInvariant)
	}
	words, _ := registrationFreeSetIndexes(index)
	for level := range registrationFreeSetLevels {
		if words[level] >= uint32(len(s.levels[level])) {
			return fmt.Errorf("%w: reusable-slot target lacks a prepared path at level %d", ErrRegistrationInvariant, level)
		}
	}
	member, err := s.validateTargetLocked(index)
	if err != nil {
		return err
	}
	if member {
		return fmt.Errorf("%w: reusable-slot target is already free", ErrRegistrationInvariant)
	}
	return nil
}

func (s *registrationFreeSet) validateTargetLocked(index uint32) (bool, error) {
	words, bitIndexes := registrationFreeSetIndexes(index)
	leaf := registrationFreeWord(s.levels[0], words[0])
	member := leaf&(uint64(1)<<bitIndexes[0]) != 0
	childNonEmpty := leaf != 0
	for level := 1; level < registrationFreeSetLevels; level++ {
		parent := registrationFreeWord(s.levels[level], words[level])
		parentNamesChild := parent&(uint64(1)<<bitIndexes[level]) != 0
		if parentNamesChild != childNonEmpty {
			return false, fmt.Errorf("%w: reusable-slot summary path disagrees at level %d", ErrRegistrationInvariant, level)
		}
		childNonEmpty = parent != 0
	}
	top := registrationFreeWord(s.levels[registrationFreeSetLevels-1], 0)
	if (s.count.Load() == 0) != (top == 0) {
		return false, fmt.Errorf("%w: reusable-slot root/count disagrees", ErrRegistrationInvariant)
	}
	return member, nil
}

// commitExclusiveAdd publishes one previously prepared and globally
// prevalidated target. Distinct targets may be committed concurrently: leaf
// and summary ORs, plus the count increment, are atomic. Global validation and
// exact claim/route uniqueness make the target OR infallible; a duplicate here
// is an internal proof bug, not a recoverable mid-commit branch.
func (s *registrationFreeSet) commitExclusiveAdd(index uint32) {
	s.commitExclusiveAddNoCount(index)
	s.commitExclusiveCount(1)
}

// commitExclusiveAddNoCount is the parallel Close primitive. Workers publish
// proved-distinct membership paths without contending on the shared count;
// the coordinator adds their aggregate only after joining every worker.
func (s *registrationFreeSet) commitExclusiveAddNoCount(index uint32) {
	words, bitIndexes := registrationFreeSetIndexes(index)
	bit := uint64(1) << bitIndexes[0]
	prior := atomic.OrUint64(&s.levels[0][words[0]], bit)
	if prior&bit != 0 {
		panic("dwellfsm: duplicate prevalidated reusable-slot commit")
	}
	if prior == 0 {
		for level := 1; level < registrationFreeSetLevels; level++ {
			bit = uint64(1) << bitIndexes[level]
			prior = atomic.OrUint64(&s.levels[level][words[level]], bit)
			if prior != 0 {
				break
			}
		}
	}
}

func (s *registrationFreeSet) commitExclusiveCount(delta uint32) { s.count.Add(delta) }

func (s *registrationFreeSet) addLocked(index uint32) error {
	if err := s.prepareExclusiveAddLocked(index); err != nil {
		return err
	}
	if err := s.validateExclusiveAddLocked(index); err != nil {
		return err
	}
	s.commitExclusiveAdd(index)
	return nil
}

func (s *registrationFreeSet) contains(index uint32) bool {
	words, bitIndexes := registrationFreeSetIndexes(index)
	return registrationFreeBit(s.levels[0], words[0], bitIndexes[0])
}

func (s *registrationFreeSet) countValue() uint32 { return s.count.Load() }

func (s *registrationFreeSet) isZeroValue() bool {
	if s.count.Load() != 0 {
		return false
	}
	for level := range registrationFreeSetLevels {
		if s.levels[level] != nil {
			return false
		}
	}
	return true
}

func (s *registrationFreeSet) removeLocked(index uint32) error {
	member, err := s.validateTargetLocked(index)
	if err != nil {
		return err
	}
	if !member || s.count.Load() == 0 {
		return fmt.Errorf("%w: reusable-slot remove target is not free", ErrRegistrationInvariant)
	}
	words, bitIndexes := registrationFreeSetIndexes(index)
	bit := uint64(1) << bitIndexes[0]
	prior := atomic.AndUint64(&s.levels[0][words[0]], ^bit)
	if prior&bit == 0 {
		return fmt.Errorf("%w: reusable-slot remove lost target membership", ErrRegistrationInvariant)
	}
	if prior == bit {
		for level := 1; level < registrationFreeSetLevels; level++ {
			bit = uint64(1) << bitIndexes[level]
			prior = atomic.AndUint64(&s.levels[level][words[level]], ^bit)
			if prior != bit {
				break
			}
		}
	}
	s.count.Add(^uint32(0))
	return nil
}

// peekLocked returns the lowest reusable target by descending one non-empty
// word at each fixed hierarchy level. It does not mutate membership, allowing
// callers to finish all target and scope validation before removeLocked.
func (s *registrationFreeSet) peekLocked(limit uint32) (uint32, bool, error) {
	count := s.count.Load()
	top := registrationFreeWord(s.levels[registrationFreeSetLevels-1], 0)
	if count == 0 {
		if top != 0 {
			return 0, false, fmt.Errorf("%w: empty reusable-slot set has a non-empty root", ErrRegistrationInvariant)
		}
		return 0, false, nil
	}
	if top == 0 {
		return 0, false, fmt.Errorf("%w: non-empty reusable-slot set lost its root", ErrRegistrationInvariant)
	}
	wordIndex := uint32(0)
	var target uint32
	for level := registrationFreeSetLevels - 1; level >= 0; level-- {
		word := registrationFreeWord(s.levels[level], wordIndex)
		if word == 0 {
			return 0, false, fmt.Errorf("%w: reusable-slot hierarchy selected an empty word", ErrRegistrationInvariant)
		}
		bitIndex := uint32(bits.TrailingZeros64(word))
		if level == 0 {
			target = wordIndex<<6 | bitIndex
			break
		}
		wordIndex = wordIndex<<6 | bitIndex
	}
	if target >= limit {
		return 0, false, fmt.Errorf("%w: reusable-slot target exceeds materialized high-water", ErrRegistrationInvariant)
	}
	return target, true, nil
}

func (s *registrationFreeSet) takeLocked(limit uint32) (uint32, bool, error) {
	target, ok, err := s.peekLocked(limit)
	if err != nil || !ok {
		return target, ok, err
	}
	if err := s.removeLocked(target); err != nil {
		return 0, false, err
	}
	return target, true, nil
}

func (s *registrationFreeSet) validateConservationLocked(created, live, retired, capacity uint32) error {
	free := s.count.Load()
	if created > capacity || live > created || free > created || retired > created ||
		uint64(live)+uint64(free)+uint64(retired) != uint64(created) {
		return fmt.Errorf("%w: reusable-slot allocator conservation disagrees", ErrRegistrationInvariant)
	}
	top := registrationFreeWord(s.levels[registrationFreeSetLevels-1], 0)
	if (free == 0) != (top == 0) {
		return fmt.Errorf("%w: reusable-slot root/count disagrees", ErrRegistrationInvariant)
	}
	return nil
}

// certifyPhysicallyEmptyLocked proves that an allocator with a zero logical
// count has no hidden membership or summary bits in any prepared word. A true
// result lets an exclusive grouped Close skip redundant per-target absence and
// summary-path checks while retaining a stronger whole-allocator proof.
func (s *registrationFreeSet) certifyPhysicallyEmptyLocked(created uint32) (bool, error) {
	if s.count.Load() != 0 {
		return false, nil
	}
	if created != 0 {
		words, _ := registrationFreeSetIndexes(created - 1)
		for level := range registrationFreeSetLevels {
			if words[level] >= uint32(len(s.levels[level])) {
				return false, fmt.Errorf("%w: zero-count reusable-slot set lacks prepared high-water at level %d", ErrRegistrationInvariant, level)
			}
		}
	}
	for level := range registrationFreeSetLevels {
		for wordIndex := range s.levels[level] {
			if atomic.LoadUint64(&s.levels[level][wordIndex]) != 0 {
				return false, fmt.Errorf("%w: zero-count reusable-slot set has physical membership at level %d", ErrRegistrationInvariant, level)
			}
		}
	}
	return true, nil
}

// auditLocked recomputes every summary word and the physical membership count.
// Prepared but unused trailing words are permitted only when they remain zero.
func (s *registrationFreeSet) auditLocked(created uint32) error {
	maxWords := [registrationFreeSetLevels]uint32{1 << 18, 1 << 12, 1 << 6, 1}
	for level := range registrationFreeSetLevels {
		if uint32(len(s.levels[level])) > maxWords[level] {
			return fmt.Errorf("%w: reusable-slot level %d exceeds address space", ErrRegistrationInvariant, level)
		}
	}
	if created != 0 {
		words, _ := registrationFreeSetIndexes(created - 1)
		for level := range registrationFreeSetLevels {
			if words[level] >= uint32(len(s.levels[level])) {
				return fmt.Errorf("%w: reusable-slot high-water lacks prepared level %d", ErrRegistrationInvariant, level)
			}
		}
	}
	var physical uint32
	for wordIndex := range s.levels[0] {
		word := atomic.LoadUint64(&s.levels[0][wordIndex])
		physical += uint32(bits.OnesCount64(word))
		if word != 0 {
			highest := uint64(uint32(wordIndex)<<6) + uint64(63-bits.LeadingZeros64(word))
			if highest >= uint64(created) {
				return fmt.Errorf("%w: reusable-slot membership exceeds materialized high-water", ErrRegistrationInvariant)
			}
		}
	}
	if physical != s.count.Load() {
		return fmt.Errorf("%w: reusable-slot physical/count disagrees", ErrRegistrationInvariant)
	}
	for level := 1; level < registrationFreeSetLevels; level++ {
		children := s.levels[level-1]
		parents := s.levels[level]
		for parentIndex := range parents {
			var expected uint64
			base := parentIndex << 6
			for bitIndex := 0; bitIndex < 64 && base+bitIndex < len(children); bitIndex++ {
				if atomic.LoadUint64(&children[base+bitIndex]) != 0 {
					expected |= uint64(1) << bitIndex
				}
			}
			if actual := atomic.LoadUint64(&parents[parentIndex]); actual != expected {
				return fmt.Errorf("%w: reusable-slot physical summary disagrees at level %d", ErrRegistrationInvariant, level)
			}
		}
		for childIndex := len(parents) << 6; childIndex < len(children); childIndex++ {
			if atomic.LoadUint64(&children[childIndex]) != 0 {
				return fmt.Errorf("%w: reusable-slot level %d lacks summary storage", ErrRegistrationInvariant, level)
			}
		}
	}
	return nil
}
