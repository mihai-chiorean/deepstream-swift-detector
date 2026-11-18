package binstate

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// SyncPolicy selects the Save durability contract (ADR 0011 B.1). The zero
// value is invalid so a forgotten policy can never silently select the
// weaker durability mode.
type SyncPolicy uint8

// Sync policies. SyncNever returns from Save once the complete record write
// reached the kernel: a process crash is recoverable but power loss makes no
// availability claim (integrity only — recovery fails closed rather than
// accepting damaged bytes). SyncAlways adds a file sync before Save returns,
// so every nil-returning Save is durable on verified filesystems. The
// internal default is SyncNever, matching the JSONL constructor's stated
// durability/throughput balance.
const (
	SyncUnknown SyncPolicy = iota
	SyncNever
	SyncAlways
)

func (p SyncPolicy) String() string {
	switch p {
	case SyncNever:
		return "sync-never"
	case SyncAlways:
		return "sync-always"
	default:
		return fmt.Sprintf("SyncPolicy(%d)", uint8(p))
	}
}

// maxDiagnosticMessage bounds one copied health diagnostic message (ADR 0011
// resource budget: 256 B default). Health never retains the source error.
const maxDiagnosticMessage = 256

// Diagnostic is one bounded, library-owned health finding. Message is a
// bounded copied prefix of library-controlled text; the store never retains
// or re-formats the originating error value (ADR 0011 Appendix C
// BinaryDiagnostic).
type Diagnostic struct {
	// Code is the stable failure-class code: the name of the sentinel the
	// synchronous caller can errors.Is against.
	Code string
	// Op names the failing operation (save, load, publish stage, ...).
	Op string
	// File is the fixed managed basename involved, never caller data.
	File string
	// Offset is the byte offset when one is known, else -1.
	Offset int64
	// Message is a bounded copied prefix; MessageCut reports truncation.
	Message    string
	MessageCut bool
}

// StoreHealth is the bounded health snapshot (ADR 0011 Appendix C
// BinaryStoreHealth). Fatal latches the first poisoning diagnostic;
// Maintenance latches sticky pre-publication faults that did not change a
// committed Save result; Cleanup latches post-publication cleanup faults.
// Counts saturate at MaxUint64.
type StoreHealth struct {
	Poisoned             bool
	Fatal                Diagnostic
	FatalCount           uint64
	FatalSaturated       bool
	Maintenance          Diagnostic
	MaintenanceCount     uint64
	MaintenanceSaturated bool
	Cleanup              Diagnostic
	CleanupCount         uint64
	CleanupSaturated     bool
}

// CompactionTriggerDisabled is the named sentinel disabling one automatic
// compaction trigger dimension (ADR 0011 B.2: explicit "disabled" sentinel
// values are named rather than overloaded zeros — a zero field means "use
// the default", never "off"). Disabling all three dimensions turns automatic
// compaction off entirely; explicit Compact remains available.
const CompactionTriggerDisabled int64 = -1

// CompactionPolicy configures the automatic compaction triggers (ADR 0011
// B.2). Compaction runs as post-commit Save maintenance at the first of:
//
//  1. the active WAL byte size reaching MaxWALBytes (default 256 MiB);
//  2. the WAL record count reaching MaxWALRecords
//     (default min(1,048,576, max(4,096, 2*MaxIndexedIdentities))); or
//  3. superseded WAL records reaching MaxSuperseded
//     (default max(4,096, 2*live identities), evaluated dynamically).
//
// A zero field selects its default; CompactionTriggerDisabled disables that
// dimension; any other negative or out-of-range value fails OpenStore.
type CompactionPolicy struct {
	MaxWALBytes   int64
	MaxWALRecords int64
	MaxSuperseded int64
}

// Compaction trigger defaults (ADR 0011 B.2).
const (
	defaultCompactionWALBytes = 256 << 20
	// compactionRetryQuantum is the deterministic automatic-retry holdoff:
	// after a failed automatic compaction attempt, the next automatic
	// attempt waits until this many further WAL records have accrued, so a
	// persistent maintenance-class fault cannot make every Save re-run a
	// full compaction. The sticky maintenance health stays latched the
	// whole time, and an explicit Compact call ignores the holdoff.
	compactionRetryQuantum = 4096
)

// validate checks one policy dimension: zero (default) and the named
// disabled sentinel are legal; anything else must be positive.
func (p CompactionPolicy) validate() error {
	for _, dim := range [...]struct {
		name  string
		value int64
	}{
		{"MaxWALBytes", p.MaxWALBytes},
		{"MaxWALRecords", p.MaxWALRecords},
		{"MaxSuperseded", p.MaxSuperseded},
	} {
		if dim.value < 0 && dim.value != CompactionTriggerDisabled {
			return fmt.Errorf("binstate: compaction policy %s=%d is invalid (0 selects the default, CompactionTriggerDisabled disables)",
				dim.name, dim.value)
		}
	}
	return nil
}

// StoreOption configures OpenStore.
type StoreOption func(*storeOptions)

type storeOptions struct {
	limits     format.Limits
	sync       SyncPolicy
	create     bool
	ephemeral  bool
	clock      func() time.Time
	fs         storeFS
	boundary   func(string)
	compaction CompactionPolicy
	initial    pubSource
}

// withInitialSource makes a creating open publish generation 1 from the
// given source instead of an empty checkpoint (the BuildStore destination
// engine). The directory must not already hold a store: an existing CURRENT
// refuses with ErrToolUsage, keeping the output-only tools output-only.
func withInitialSource(src pubSource) StoreOption {
	return func(o *storeOptions) { o.initial = src }
}

// WithStoreLimits overrides the decoder-safety limits used by the open scan
// and every later Save/Load. Zero-valued fields expand to the ADR defaults.
func WithStoreLimits(lim format.Limits) StoreOption {
	return func(o *storeOptions) { o.limits = lim }
}

// WithSyncPolicy selects the Save durability policy. The default is
// SyncNever; SyncUnknown or an out-of-range value fails OpenStore.
func WithSyncPolicy(p SyncPolicy) StoreOption {
	return func(o *storeOptions) { o.sync = p }
}

// WithCreateIfMissing lets OpenStore create a missing store: an absent final
// path component becomes a 0700 directory, and an empty managed directory
// receives a fully synced generation 1 through the complete B.2 publication
// protocol. Without this option a missing directory or manifest fails with
// ErrManifest — creation is always explicit (ADR 0011 B.3).
func WithCreateIfMissing() StoreOption {
	return func(o *storeOptions) { o.create = true }
}

// WithCompactionPolicy overrides the automatic compaction triggers. Zero
// fields select the ADR 0011 B.2 defaults; CompactionTriggerDisabled
// disables a dimension; other invalid values fail OpenStore.
func WithCompactionPolicy(p CompactionPolicy) StoreOption {
	return func(o *storeOptions) { o.compaction = p }
}

// WithEphemeralFilesystem permits a writable open on tmpfs/ramdisk under
// the ADR 0011 B.4 "explicit ephemeral mode": state lives only for the
// mount's lifetime and no power-loss claim exists, so it is valid only with
// SyncNever — SyncAlways on tmpfs stays unsupported because no durability
// exists to buy. Every other unsupported filesystem still fails closed.
func WithEphemeralFilesystem() StoreOption {
	return func(o *storeOptions) { o.ephemeral = true }
}

// withClock injects the SavedAt-stamping clock (test-only; production uses
// time.Now).
func withClock(clock func() time.Time) StoreOption {
	return func(o *storeOptions) { o.clock = clock }
}

// withStoreFS injects the write-side file-operation layer (test-only fault/
// crash/power-loss injection seam; production always uses the direct
// syscall implementation).
func withStoreFS(fs storeFS) StoreOption {
	return func(o *storeOptions) { o.fs = fs }
}

// withBoundaryHook installs a hook invoked at stable internal operation and
// lifecycle boundaries (test-only; the subprocess crash matrix SIGKILLs at
// write-side labels). Production leaves it nil.
func withBoundaryHook(hook func(string)) StoreOption {
	return func(o *storeOptions) { o.boundary = hook }
}

// storeFS is the write-side file-operation seam (ADR 0011 B.5 discipline:
// every mutation is directory-FD-relative). Production uses the direct
// syscall implementation; tests may wrap it to record, fault, tear, or
// crash at exact operation boundaries. Read-side verification (scan, Load
// pread) does not route through this seam: reads cannot change durability.
type storeFS interface {
	// CreateExclusive creates name dirfd-relative with O_EXCL|O_NOFOLLOW,
	// mode 0600, open for read/write.
	CreateExclusive(dir *os.File, name string) (*os.File, error)
	// OpenRW opens an existing managed name dirfd-relative for read/write
	// with the B.5 identity checks, returning the file and its stat size.
	OpenRW(dir *os.File, name string) (*os.File, int64, error)
	// WriteAt writes b fully at off or fails.
	WriteAt(f *os.File, b []byte, off int64) error
	// SyncFile makes f's data and size-retrieval metadata durable.
	SyncFile(f *os.File) error
	// Truncate sets f's size.
	Truncate(f *os.File, size int64) error
	// CloseFile closes f.
	CloseFile(f *os.File) error
	// Rename renames oldName to newName within dir.
	Rename(dir *os.File, oldName, newName string) error
	// Unlink removes name from dir.
	Unlink(dir *os.File, name string) error
	// SyncDir makes dir's entry mutations durable.
	SyncDir(dir *os.File) error
	// StatName no-follow-stats name in dir: regular file, link count 1,
	// directory's device. It returns the (dev,ino) identity for the A.1
	// re-stat-before-unlink checks and ok=false when the name is absent.
	StatName(dir *os.File, name string) (id fileIdentity, ok bool, err error)
}

// fileIdentity is the (dev,ino) pair the orphan-reclamation protocol binds
// between its stat and re-stat (ADR 0011 A.1).
type fileIdentity struct {
	Dev uint64
	Ino uint64
}

type storeState uint8

const (
	storeActive storeState = iota
	storePoisoned
	storeClosed
)

// OpenStoreResult pairs the writable store with its open report. Store is
// non-nil if and only if the error is nil, and the disposition is then
// OpenClean or OpenRecoveredTail (the ADR Appendix C constructor
// invariant).
type OpenStoreResult struct {
	Store  *Store
	Report OpenReport
}

// Store is the exclusive-writer store surface (the internal precursor of the
// public BinaryStore). It holds the exclusive advisory LOCK, the retained
// directory and data descriptors, and the scan-built bounded identity index.
//
// Save, Load, Close, and Health serialize under one cold-path mutex
// (ADR 0011 B.1): Save linearizes when its committed append's index entry
// becomes visible under that mutex, and a Load that proves a stored-byte
// contradiction publishes POISONED under the mutex before returning. After
// poisoning, every data operation fails fast with ErrNeedsRecovery without
// touching disk or the index; Health and Close remain available, and
// close/reopen performs valid-prefix recovery.
type Store struct {
	mu sync.Mutex

	dir        *os.File
	lock       *os.File
	checkpoint *os.File
	wal        *os.File

	fs       storeFS
	boundary func(string)
	clock    func() time.Time

	lim  format.Limits
	sync SyncPolicy

	state      storeState
	generation uint64
	index      *format.Index
	ckRecords  uint64
	// currentBytes, ckID, and walID retain the exact manifest bytes and
	// data-file (dev,ino) identities the open (or last publication)
	// verified; publication step 1 revalidates against them so it can never
	// proceed from a namespace that no longer matches what was proven
	// (ADR 0011 B.2 step 1).
	currentBytes []byte
	ckID         fileIdentity
	walID        fileIdentity
	// nextSeq is the sequence the next appended record receives; zero means
	// the previous record's sequence was MaxUint64 and the WAL is exhausted
	// (writable operations fail before encoding, ADR 0011 ErrBinarySequence).
	nextSeq uint64
	// walSize is the append offset: the verified valid WAL byte length.
	walSize int64
	// walRecords counts complete records in the active WAL; superseded
	// counts the WAL records that are no longer the latest for their
	// identity. Both feed the ADR 0011 B.2 automatic compaction triggers
	// and reset to the delta-carry values at publication.
	walRecords uint64
	superseded uint64
	// compaction is the validated trigger policy; compacting serializes
	// publications (at most one runs at a time, and its long phases run
	// without the store mutex). autoHoldoff is the walRecords threshold the
	// next automatic attempt waits for after a failed one (deterministic
	// bounded retry; explicit Compact ignores it).
	compaction CompactionPolicy
	compacting bool
	// compactDone is signaled when a compaction clears its in-flight flag;
	// Close waits on it so it always serializes behind an in-flight
	// publication even though the phased compactor releases the mutex for
	// its long copy phases (ADR 0011 B.5: Close serializes behind in-flight
	// store calls).
	compactDone sync.Cond
	autoHoldoff uint64

	report OpenReport
	health StoreHealth

	// Pooled append-path buffers: payload encode and record framing reuse
	// capacity across Saves so a warm append allocates nothing.
	payloadBuf []byte
	recordBuf  []byte
	keyBuf     []byte
}

// Report returns the open report.
func (s *Store) Report() OpenReport {
	return s.report
}

// Health returns the bounded health snapshot.
func (s *Store) Health() StoreHealth {
	s.hook("health:before-lock")
	s.mu.Lock()
	defer s.mu.Unlock()
	h := s.health
	h.Poisoned = s.state == storePoisoned
	return h
}

// Save appends one snapshot as a WAL STATE_UPSERT record under the selected
// sync policy (ADR 0011 B.1). A zero SavedAt is stamped with the store clock
// before encoding, matching JSONLStore. Validation and encode errors leave
// the store ACTIVE with no bytes written and no index change; any error
// from the write or sync syscalls is ambiguous — a returned error does not
// prove the record is absent — so it poisons the store, and reopen performs
// valid-prefix recovery. Retrying the same or newer snapshot after reopen is
// safe because WAL identity repetition is latest-state upsert semantics.
//
// Cancellation is observed only before the first write syscall; every
// index/key-arena allocation is performed before that point, so no failure
// can follow a policy-compliant append and cancellation can never make a
// durable upsert look absent.
func (s *Store) Save(ctx context.Context, snap *format.Snapshot) error {
	compact, err := s.saveLocked(ctx, snap)
	if err != nil || !compact {
		return err
	}
	// Automatic compaction is maintenance after the Save linearization
	// point (ADR 0011 B.1): its outcome maps onto the maintenance table —
	// operational faults latch sticky health and leave this Save's nil
	// result standing, while a scrub/candidate contradiction or uncertain
	// publication poisons and surfaces ErrNeedsRecovery from the
	// triggering call. It runs on the triggering caller with the store
	// mutex released for the long copy phases, so concurrent Saves and
	// Loads pause only for the bounded publication critical section.
	if cerr := s.compact(context.Background(), false); cerr != nil && errors.Is(cerr, ErrNeedsRecovery) {
		return cerr
	}
	return nil
}

// saveLocked is the mutex-held append path. It reports whether the commit
// crossed an automatic compaction trigger.
func (s *Store) saveLocked(ctx context.Context, snap *format.Snapshot) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.gateLocked(); err != nil {
		return false, err
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if s.nextSeq == 0 {
		return false, fmt.Errorf("%w: WAL record sequence reached MaxUint64; the generation cannot accept another record",
			format.ErrSequence)
	}

	// Stamp a zero SavedAt with the store clock (JSONL-compatible default);
	// the caller's snapshot is never mutated.
	stamped := *snap
	if stamped.SavedAt.IsZero() {
		stamped.SavedAt = s.clock().UTC()
	}

	payload, err := format.AppendState(s.payloadBuf[:0], &stamped, s.lim)
	s.payloadBuf = payload[:0]
	if err != nil {
		return false, err
	}
	record, err := format.AppendRecord(s.recordBuf[:0], s.nextSeq, stamped.Identity.Digest(), payload, s.lim)
	s.recordBuf = record[:0]
	if err != nil {
		return false, err
	}

	// Final cancellation point: after this, the append is committed to run
	// and only the write/sync syscalls remain (which poison on failure).
	if err := ctx.Err(); err != nil {
		return false, err
	}

	// Preflight and publish the index entry before the first write syscall
	// (ADR 0011 B.1): every index/key-arena allocation happens here, so an
	// allocation failure cannot follow a committed append. On a write/sync
	// fault the store poisons and the entry is unreachable (data operations
	// fail fast before index access); reopen rebuilds the index from bytes.
	s.keyBuf = stamped.Identity.AppendFramedKey(s.keyBuf[:0])
	entry := format.IndexEntry{
		Offset:   s.walSize,
		Length:   uint32(len(record)),
		Sequence: s.nextSeq,
	}
	// A WAL upsert over an identity whose latest record already lives in
	// the WAL supersedes that record (the B.2 staleness trigger tracks
	// exactly the WAL records that are no longer latest).
	prevWasWAL := false
	if prev, ok := s.index.Lookup(stamped.Identity.Digest(), s.keyBuf); ok && prev.Sequence > s.ckRecords {
		prevWasWAL = true
	}
	if err := s.index.Insert(stamped.Identity.Digest(), s.keyBuf, entry); err != nil {
		return false, err
	}

	s.hook("save:write")
	if err := s.fs.WriteAt(s.wal, record, s.walSize); err != nil {
		werr := fmt.Errorf("%w: wal append at offset %d: %w", ErrWrite, s.walSize, err)
		s.poisonLocked(Diagnostic{Code: "write", Op: "save", File: walFileName(s.generation), Offset: s.walSize},
			werr.Error())
		return false, errors.Join(werr, ErrNeedsRecovery)
	}
	if s.sync == SyncAlways {
		s.hook("save:sync")
		if err := s.fs.SyncFile(s.wal); err != nil {
			serr := fmt.Errorf("%w: wal sync after append at offset %d: %w", ErrSync, s.walSize, err)
			s.poisonLocked(Diagnostic{Code: "sync", Op: "save", File: walFileName(s.generation), Offset: s.walSize},
				serr.Error())
			return false, errors.Join(serr, ErrNeedsRecovery)
		}
	}
	s.hook("save:done")

	// Commit point reached: the record satisfies its sync policy and the
	// index entry is already published under the mutex (Save linearization).
	s.walSize += int64(len(record))
	s.walRecords++
	if prevWasWAL {
		s.superseded++
	}
	if s.nextSeq == maxUint64 {
		s.nextSeq = 0 // exhausted; the guard above fails the next Save
	} else {
		s.nextSeq++
	}
	return s.shouldAutoCompactLocked(), nil
}

// shouldAutoCompactLocked evaluates the B.2 automatic triggers against the
// live counters. It is allocation-free (the append alloc gates cover the
// Save path that calls it) and never fires while another publication is in
// flight or before the deterministic post-failure retry holdoff has passed.
func (s *Store) shouldAutoCompactLocked() bool {
	if s.compacting || s.state != storeActive {
		return false
	}
	if s.autoHoldoff > 0 && s.walRecords < s.autoHoldoff {
		return false
	}
	if b := s.compaction.MaxWALBytes; b != CompactionTriggerDisabled {
		if b == 0 {
			b = defaultCompactionWALBytes
		}
		if s.walSize >= b {
			return true
		}
	}
	if r := s.compaction.MaxWALRecords; r != CompactionTriggerDisabled {
		if r == 0 {
			maxIdent := s.lim.MaxIndexedIdentities
			if maxIdent == 0 {
				maxIdent = format.DefaultMaxIndexedIdentities
			}
			r = min(int64(1_048_576), max(int64(4_096), 2*int64(maxIdent)))
		}
		if s.walRecords >= uint64(r) {
			return true
		}
	}
	if v := s.compaction.MaxSuperseded; v != CompactionTriggerDisabled {
		if v == 0 {
			v = max(int64(4_096), 2*int64(s.index.Len()))
		}
		if s.superseded >= uint64(v) {
			return true
		}
	}
	return false
}

// Load returns an owned copy of the latest snapshot for id, or (nil, nil)
// when the store holds no record for it. The indexed record is re-verified
// end to end before it is trusted (ADR 0011 flow B). A verified stored-byte
// contradiction atomically poisons the store under the mutex and returns
// ErrNeedsRecovery joined with the detail; context cancellation and the
// closed transient-read allowlist leave the store ACTIVE.
func (s *Store) Load(ctx context.Context, id format.Identity) (*format.Snapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.gateLocked(); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := id.Validate(); err != nil {
		return nil, err
	}
	var keyBuf [format.MaxFramedKeyBytes]byte
	framedKey := id.AppendFramedKey(keyBuf[:0])
	entry, ok := s.index.Lookup(id.Digest(), framedKey)
	if !ok {
		return nil, nil
	}
	src, name := s.checkpoint, "checkpoint"
	if entry.Sequence > s.ckRecords {
		src, name = s.wal, "wal"
	}
	snap, verdict, err := readIndexedRecord(src, name, entry, s.lim, format.ModeWritable, framedKey)
	if err == nil {
		return snap, nil
	}
	if verdict == readFaultTransient {
		return nil, err
	}
	s.poisonLocked(Diagnostic{Code: "corrupt", Op: "load", File: s.dataFileName(name), Offset: entry.Offset},
		err.Error())
	return nil, errors.Join(err, ErrNeedsRecovery)
}

// Close releases the data and directory descriptors and releases the
// exclusive lock last (ADR 0011 B.5 ordering). Close on a poisoned store
// still releases resources but returns ErrNeedsRecovery joined with any
// close errors; a SyncNever close does not invent an fsync guarantee. A
// second Close returns ErrClosed.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == storeClosed {
		return ErrClosed
	}
	// Serialize behind an in-flight compaction: its long phases run without
	// the mutex, and its descriptors must never be closed under an active
	// publication. Wait releases the mutex, so the compaction's own locked
	// sections (and its completion broadcast) proceed.
	for s.compacting {
		s.hook("close:wait-compaction")
		s.compactDone.Wait()
	}
	if s.state == storeClosed {
		return ErrClosed
	}
	errs := make([]error, 0, 5)
	if s.state == storePoisoned {
		errs = append(errs, ErrNeedsRecovery)
	}
	s.state = storeClosed
	for _, f := range []*os.File{s.checkpoint, s.wal, s.dir} {
		if f != nil {
			if err := f.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	// The advisory lock is released by closing its descriptor; it goes last
	// so no window exists where another writer could mutate files this
	// store still holds open.
	if s.lock != nil {
		if err := s.lock.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// gateLocked rejects data operations on a closed or poisoned store.
func (s *Store) gateLocked() error {
	switch s.state {
	case storeClosed:
		return ErrClosed
	case storePoisoned:
		return ErrNeedsRecovery
	default:
		return nil
	}
}

// poisonLocked latches the first fatal diagnostic and moves the store to
// POISONED under the held mutex (ADR 0011 B.1). Poisoning is never cleared
// in place; the count saturates.
func (s *Store) poisonLocked(d Diagnostic, message string) {
	if s.state == storeActive {
		s.state = storePoisoned
	}
	if s.health.FatalCount == 0 {
		d.Message, d.MessageCut = boundMessage(message)
		s.health.Fatal = d
	}
	s.health.FatalCount, s.health.FatalSaturated = saturatingInc(s.health.FatalCount, s.health.FatalSaturated)
}

// maintenanceLocked latches a sticky pre-publication maintenance diagnostic
// (ADR 0011 B.1 table). It does not change the store state or a committed
// Save result.
func (s *Store) maintenanceLocked(d Diagnostic, message string) {
	if s.health.MaintenanceCount == 0 {
		d.Message, d.MessageCut = boundMessage(message)
		s.health.Maintenance = d
	}
	s.health.MaintenanceCount, s.health.MaintenanceSaturated = saturatingInc(s.health.MaintenanceCount, s.health.MaintenanceSaturated)
}

// clearMaintenanceLocked clears sticky maintenance after a later publication
// durably published and switched to a new generation (ADR 0011 B.1).
func (s *Store) clearMaintenanceLocked() {
	s.health.Maintenance = Diagnostic{}
	s.health.MaintenanceCount = 0
	s.health.MaintenanceSaturated = false
}

// cleanupLocked latches a sticky post-publication cleanup diagnostic.
func (s *Store) cleanupLocked(d Diagnostic, message string) {
	if s.health.CleanupCount == 0 {
		d.Message, d.MessageCut = boundMessage(message)
		s.health.Cleanup = d
	}
	s.health.CleanupCount, s.health.CleanupSaturated = saturatingInc(s.health.CleanupCount, s.health.CleanupSaturated)
}

func (s *Store) hook(label string) {
	if s.boundary != nil {
		s.boundary(label)
	}
}

func (s *Store) dataFileName(kind string) string {
	if kind == "checkpoint" {
		return checkpointFileName(s.generation)
	}
	return walFileName(s.generation)
}

const maxUint64 = ^uint64(0)

func boundMessage(msg string) (string, bool) {
	if len(msg) <= maxDiagnosticMessage {
		return strings.Clone(msg), false
	}
	return strings.Clone(msg[:maxDiagnosticMessage]), true
}

func saturatingInc(count uint64, saturated bool) (uint64, bool) {
	if count == maxUint64 {
		return count, true
	}
	return count + 1, saturated
}

// readVerdict classifies a failed indexed read.
type readVerdict uint8

const (
	readOK readVerdict = iota
	// readFaultTransient is the closed allowlist: scheduler/resource
	// pressure that does not contradict stored bytes.
	readFaultTransient
	// readFaultCorrupt is a verified stored-byte contradiction.
	readFaultCorrupt
)

// readIndexedRecord preads and fully re-verifies the record an index entry
// points at: header CRC and framing, index↔record sequence binding, payload
// CRC, trailer, canonical/semantic state decode in the given mode, identity
// digest recomputation, and full six-field identity equality against
// wantKey. It is the shared verification core of Reader.Load and Store.Load;
// classification of a failure into transient versus corrupt is returned so
// each caller applies its own latch/poison policy.
func readIndexedRecord(
	src *os.File, name string, entry format.IndexEntry,
	lim format.Limits, mode format.Mode, wantKey []byte,
) (*format.Snapshot, readVerdict, error) {
	buf := make([]byte, entry.Length)
	if n, err := src.ReadAt(buf, entry.Offset); n != len(buf) {
		return nil, classifyShortRead(err), readError(name, entry.Offset, len(buf), n, err)
	}
	return verifyIndexedFrame(buf, name, entry, lim, mode, wantKey)
}

// readIndexedFrame is readIndexedRecord with a caller-owned reusable read
// buffer, additionally returning the record's payload bytes as a view into
// that buffer (valid until the next call). It is the compaction copy path's
// verification core: the compactor needs the verified payload bytes
// verbatim, not only the decoded snapshot.
func readIndexedFrame(
	bufp *[]byte, src *os.File, name string, entry format.IndexEntry,
	lim format.Limits, mode format.Mode, wantKey []byte,
) (*format.Snapshot, []byte, readVerdict, error) {
	if cap(*bufp) < int(entry.Length) {
		*bufp = make([]byte, entry.Length)
	}
	buf := (*bufp)[:entry.Length]
	if n, err := src.ReadAt(buf, entry.Offset); n != len(buf) {
		return nil, nil, classifyShortRead(err), readError(name, entry.Offset, len(buf), n, err)
	}
	snap, verdict, err := verifyIndexedFrame(buf, name, entry, lim, mode, wantKey)
	if err != nil {
		return nil, nil, verdict, err
	}
	payload := buf[format.RecordHeaderSize : int(entry.Length)-format.RecordTrailerSize]
	return snap, payload, verdict, nil
}

// verifyIndexedFrame verifies one complete framed record already read from
// the region an index entry promised (see readIndexedRecord).
func verifyIndexedFrame(
	buf []byte, name string, entry format.IndexEntry,
	lim format.Limits, mode format.Mode, wantKey []byte,
) (*format.Snapshot, readVerdict, error) {
	rh, err := format.DecodeRecordHeader(buf[:format.RecordHeaderSize], lim)
	if err != nil {
		return nil, readFaultCorrupt, fmt.Errorf("%s record at offset %d: %w", name, entry.Offset, err)
	}
	if rh.Sequence != entry.Sequence {
		return nil, readFaultCorrupt, fmt.Errorf(
			"%w: %s record at offset %d has sequence %d, index entry claims %d",
			ErrIdentityMismatch, name, entry.Offset, rh.Sequence, entry.Sequence,
		)
	}
	if uint64(format.RecordHeaderSize)+uint64(rh.PayloadLength)+uint64(format.RecordTrailerSize) != uint64(entry.Length) {
		return nil, readFaultCorrupt, fmt.Errorf(
			"%w: %s record at offset %d declares %d payload bytes, index entry frames %d total",
			format.ErrCorrupt, name, entry.Offset, rh.PayloadLength, entry.Length,
		)
	}
	payload := buf[format.RecordHeaderSize : format.RecordHeaderSize+int(rh.PayloadLength)]
	if err := format.VerifyRecordPayload(rh, payload); err != nil {
		return nil, readFaultCorrupt, fmt.Errorf("%s record at offset %d: %w", name, entry.Offset, err)
	}
	if err := format.VerifyRecordTrailer(rh, buf[len(buf)-format.RecordTrailerSize:]); err != nil {
		return nil, readFaultCorrupt, fmt.Errorf("%s record at offset %d: %w", name, entry.Offset, err)
	}
	snap, err := format.DecodeState(payload, format.DecodeStateOptions{Limits: lim, Mode: mode})
	if err != nil {
		return nil, readFaultCorrupt, fmt.Errorf("%s record at offset %d: %w", name, entry.Offset, err)
	}
	if err := format.VerifyRecordIdentity(rh, snap.Identity); err != nil {
		return nil, readFaultCorrupt, fmt.Errorf("%s record at offset %d: %w", name, entry.Offset, err)
	}
	var keyBuf [format.MaxFramedKeyBytes]byte
	if !bytes.Equal(snap.Identity.AppendFramedKey(keyBuf[:0]), wantKey) {
		return nil, readFaultCorrupt, fmt.Errorf(
			"%w: %s record at offset %d decodes a different identity than the index entry resolved",
			ErrIdentityMismatch, name, entry.Offset,
		)
	}
	return &snap, readOK, nil
}

// classifyShortRead maps a short or failed pread inside the verified region.
// The files are immutable under the writer lock, so a short read there is a
// stored-byte contradiction; the closed transient allowlist and a
// concurrently closed descriptor are the only non-fatal classes, and every
// unknown fault defaults to corrupt per the ADR post-open classification.
func classifyShortRead(err error) readVerdict {
	if err != nil && (errors.Is(err, os.ErrClosed) || isTransientRead(err)) {
		return readFaultTransient
	}
	return readFaultCorrupt
}

// readError builds the error for a short or failed pread, mirroring the
// classification of classifyShortRead.
func readError(name string, off int64, want, got int, err error) error {
	if errors.Is(err, os.ErrClosed) {
		return ErrClosed
	}
	if err == nil || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return fmt.Errorf(
			"%w: %s: unexpected EOF at offset %d (wanted %d bytes inside the verified region, got %d)",
			format.ErrCorrupt, name, off, want, got,
		)
	}
	return fmt.Errorf("binstate: %s: read %d bytes at offset %d: %w", name, want, off, err)
}
