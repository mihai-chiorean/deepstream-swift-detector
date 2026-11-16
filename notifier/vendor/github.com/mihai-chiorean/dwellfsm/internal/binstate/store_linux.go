//go:build linux

package binstate

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// OpenStore opens (or, with WithCreateIfMissing, creates) a store directory
// as the exclusive writer: no-follow dirfd path resolution, group/world-
// write rejection, exclusive advisory LOCK, the full-file verification scan
// of CURRENT + checkpoint + WAL in format.ModeWritable, and valid-prefix
// recovery of a physically incomplete final WAL suffix (truncate + sync,
// reported as OpenRecoveredTail). Any verified contradiction — including a
// complete final frame with a bad checksum — fails closed with a typed
// error and no store (ADR 0011 B.3).
func OpenStore(directory string, opts ...StoreOption) (OpenStoreResult, error) {
	o := storeOptions{sync: SyncNever, clock: time.Now, fs: realFS{}}
	for _, opt := range opts {
		opt(&o)
	}
	if err := o.limits.Validate(); err != nil {
		return OpenStoreResult{}, err
	}
	if o.sync != SyncNever && o.sync != SyncAlways {
		return OpenStoreResult{}, fmt.Errorf("binstate: sync policy %d is not a valid policy", o.sync)
	}
	if err := o.compaction.validate(); err != nil {
		return OpenStoreResult{}, err
	}

	dir, err := openStoreDirForWrite(directory, o.create)
	if err != nil {
		return OpenStoreResult{}, err
	}
	s := &Store{
		dir:        dir,
		fs:         o.fs,
		boundary:   o.boundary,
		clock:      o.clock,
		lim:        o.limits,
		sync:       o.sync,
		compaction: o.compaction,
	}
	s.compactDone.L = &s.mu
	ok := false
	defer func() {
		if !ok {
			for _, f := range []*os.File{s.checkpoint, s.wal, s.dir, s.lock} {
				if f != nil {
					_ = f.Close()
				}
			}
		}
	}()

	if err := rejectSharedWritableDir(dir); err != nil {
		return OpenStoreResult{}, err
	}
	if err := checkWritableFilesystem(dir, o.sync, o.ephemeral); err != nil {
		return OpenStoreResult{}, err
	}
	if err := s.acquireExclusiveLock(); err != nil {
		return OpenStoreResult{}, err
	}

	_, currentExists, err := o.fs.StatName(dir, "CURRENT")
	if err != nil {
		return OpenStoreResult{}, err
	}
	if currentExists && o.initial != nil {
		return OpenStoreResult{}, fmt.Errorf(
			"%w: output directory already holds a store; repair/compact/import never mutate an existing store in place",
			ErrToolUsage,
		)
	}
	if !currentExists {
		if !o.create {
			return OpenStoreResult{}, fmt.Errorf("%w: CURRENT does not exist", ErrManifest)
		}
		if err := s.createInitialGeneration(o.initial); err != nil {
			return OpenStoreResult{}, err
		}
		// Creation ran the full publication protocol and left live
		// descriptors; close them and fall through to the common verified
		// open path so a created store is proven exactly like a reopened
		// one.
		for _, f := range []*os.File{s.checkpoint, s.wal} {
			if f != nil {
				_ = f.Close()
			}
		}
		s.checkpoint, s.wal, s.index = nil, nil, nil
	}
	currentBuf, err := readCurrentFile(dir)
	if err != nil {
		return OpenStoreResult{}, err
	}

	cur, err := format.DecodeCurrent(currentBuf)
	if err != nil {
		return OpenStoreResult{}, fmt.Errorf("CURRENT: %w", err)
	}
	if cur.Generation == maxUint64 {
		// A writable path could require publishing generation g+1, and
		// generation arithmetic is checked, never wrapped. Read-only
		// tooling (OpenReader) can still read this store.
		return OpenStoreResult{}, fmt.Errorf(
			"%w: CURRENT selects generation %d; writable open refused", ErrGenerationExhausted, cur.Generation,
		)
	}

	ckName, walName := checkpointFileName(cur.Generation), walFileName(cur.Generation)
	ckFile, ckSize, err := openWritableDataFile(o.fs, dir, ckName)
	if err != nil {
		return OpenStoreResult{}, err
	}
	s.checkpoint = ckFile
	walFile, walSize, err := openWritableDataFile(o.fs, dir, walName)
	if err != nil {
		return OpenStoreResult{}, err
	}
	s.wal = walFile
	s.currentBytes = append([]byte(nil), currentBuf...)
	if s.ckID, err = fileIdent(ckFile); err != nil {
		return OpenStoreResult{}, err
	}
	if s.walID, err = fileIdent(walFile); err != nil {
		return OpenStoreResult{}, err
	}

	orphans, err := countOrphans(dir, ckName, walName)
	if err != nil {
		return OpenStoreResult{}, err
	}

	res, err := scanStore(
		currentBuf,
		fileSource{f: ckFile, size: ckSize},
		fileSource{f: walFile, size: walSize},
		scanConfig{Limits: o.limits, Mode: format.ModeWritable},
	)
	if err != nil {
		return OpenStoreResult{}, err
	}
	if res.Disposition == OpenRecoveredTail {
		// Writable recovery: truncate the physically incomplete suffix to
		// the last valid record boundary and sync the WAL before any later
		// write (ADR 0011 B.1/B.3). The directory entry is unchanged, so no
		// directory sync is claimed at this step.
		if err := o.fs.Truncate(walFile, res.ValidWALBytes); err != nil {
			return OpenStoreResult{}, fmt.Errorf("%w: truncate torn WAL tail to %d bytes: %v",
				ErrWrite, res.ValidWALBytes, err)
		}
		if err := o.fs.SyncFile(walFile); err != nil {
			return OpenStoreResult{}, fmt.Errorf("%w: sync truncated WAL: %v", ErrSync, err)
		}
	}

	s.state = storeActive
	s.generation = res.Current.Generation
	s.index = res.Index
	s.ckRecords = res.CheckpointRecords
	s.walSize = res.ValidWALBytes
	s.walRecords = res.WALRecords
	// Superseded WAL records (the B.2 staleness trigger) = WAL records that
	// are no longer the latest for their identity.
	liveWAL := uint64(0)
	for _, entry := range res.Index.All() {
		if entry.Sequence > res.CheckpointRecords {
			liveWAL++
		}
	}
	s.superseded = res.WALRecords - liveWAL
	if res.LastRecord == maxUint64 {
		s.nextSeq = 0 // exhausted: Save fails before encoding (ErrSequence)
	} else {
		s.nextSeq = res.LastRecord + 1
	}
	s.report = OpenReport{
		Disposition:       res.Disposition,
		Generation:        res.Current.Generation,
		CheckpointRecords: res.CheckpointRecords,
		WALRecords:        res.WALRecords,
		LiveIdentities:    res.Index.Len(),
		LastRecord:        res.LastRecord,
		ValidWALBytes:     res.ValidWALBytes,
		TruncatedBytes:    res.TruncatedBytes,
		OrphanFiles:       orphans,
	}
	ok = true
	return OpenStoreResult{Store: s, Report: s.report}, nil
}

// acquireExclusiveLock creates/opens LOCK dirfd-relative and takes the
// exclusive advisory flock non-blocking. Any other holder — a writable owner
// or a shared read-only tool — is ErrBusy (ADR 0011 B.5 lock table). The
// writable owner always creates LOCK before touching data files.
func (s *Store) acquireExclusiveLock() error {
	fd, err := syscall.Openat(int(s.dir.Fd()), "LOCK",
		syscall.O_RDWR|syscall.O_CREAT|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0o600)
	runtime.KeepAlive(s.dir)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			return fmt.Errorf("%w: managed file %q is a symlink", ErrPathUnsafe, "LOCK")
		}
		return &os.PathError{Op: "openat", Path: "LOCK", Err: err}
	}
	lock := os.NewFile(uintptr(fd), "LOCK")
	if err := checkManagedFile(lock, s.dir, "LOCK"); err != nil {
		_ = lock.Close()
		return err
	}
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		flockErr := err
		runtime.KeepAlive(lock)
		_ = lock.Close()
		// EAGAIN == EWOULDBLOCK on Linux.
		if errors.Is(flockErr, syscall.EAGAIN) {
			return fmt.Errorf("%w: another writer or shared reader holds the lock", ErrBusy)
		}
		return fmt.Errorf("binstate: flock LOCK: %w", flockErr)
	}
	runtime.KeepAlive(lock)
	s.lock = lock
	return nil
}

// createInitialGeneration publishes generation 1 into an empty managed
// directory through the complete B.2 publication protocol (CURRENT last,
// every boundary synced). initial is nil for ordinary creation (an empty
// checkpoint) and a record source for the BuildStore destination engine. A
// retried creation may find generation-1 final names or random temp files
// from an earlier crashed attempt: the exact final names are reclaimed under
// the A.1 identity protocol; any other directory entry refuses creation so
// an existing store's data can never be shadowed.
func (s *Store) createInitialGeneration(initial pubSource) error {
	if err := s.refuseForeignEntries(); err != nil {
		return err
	}
	index, err := format.NewIndex(s.lim)
	if err != nil {
		return err
	}
	s.index = index
	s.state = storeActive
	s.generation = 0
	if initial == nil {
		return s.promoteLocked(nil)
	}
	return s.publishSourceLocked(initial)
}

// refuseForeignEntries rejects creation into a directory holding anything
// but LOCK, temp orphans, and the generation-1 final names a crashed earlier
// creation could have left (ADR 0011 B.3: creation is explicit and never
// guesses about existing data).
func (s *Store) refuseForeignEntries() error {
	ckName, walName := checkpointFileName(1), walFileName(1)
	if _, err := s.dir.Seek(0, 0); err != nil {
		return fmt.Errorf("binstate: rewind store directory: %w", err)
	}
	// Names are streamed in fixed batches so a hostile directory with
	// millions of entries costs one bounded slice, not one string per
	// entry held simultaneously (the countOrphans lesson).
	for {
		names, err := s.dir.Readdirnames(256)
		for _, name := range names {
			switch {
			case name == "LOCK", name == ckName, name == walName:
			case strings.HasPrefix(name, ".tmp-"):
			default:
				return fmt.Errorf("%w: directory holds %q; refusing to create a store beside foreign entries",
					ErrManifest, name)
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("binstate: list store directory: %w", err)
		}
	}
}

// revalidateCurrent proves the namespace still matches exactly what the
// open (or last publication) verified: the retained CURRENT bytes — not
// merely the generation number, so a same-generation manifest swap is a
// contradiction too — and the retained (dev,ino) identities of both named
// data files. For a creation (fromGen 0) it proves CURRENT is still absent.
// Returned errors satisfying the transient-read allowlist are the caller's
// maintenance class; everything else is an observed contradiction.
func (s *Store) revalidateCurrent(fromGen uint64) error {
	if fromGen == 0 {
		_, ok, err := s.fs.StatName(s.dir, "CURRENT")
		if err != nil {
			return err
		}
		if ok {
			return fmt.Errorf("%w: CURRENT appeared under the exclusive lock during creation", ErrManifest)
		}
		return nil
	}
	buf, err := readCurrentFile(s.dir)
	if err != nil {
		return err
	}
	if !bytes.Equal(buf, s.currentBytes) {
		return fmt.Errorf("%w: CURRENT bytes changed under the exclusive lock", ErrManifest)
	}
	for _, dataFile := range []struct {
		name string
		want fileIdentity
	}{
		{checkpointFileName(fromGen), s.ckID},
		{walFileName(fromGen), s.walID},
	} {
		id, ok, err := s.fs.StatName(s.dir, dataFile.name)
		if err != nil {
			return err
		}
		if !ok || id != dataFile.want {
			return fmt.Errorf("%w: %q no longer carries the identity this open verified",
				ErrManifest, dataFile.name)
		}
	}
	return nil
}

// fileIdent captures an open managed file's (dev,ino) identity.
func fileIdent(f *os.File) (fileIdentity, error) {
	var st syscall.Stat_t
	if err := syscall.Fstat(int(f.Fd()), &st); err != nil {
		runtime.KeepAlive(f)
		return fileIdentity{}, &os.PathError{Op: "fstat", Path: f.Name(), Err: err}
	}
	runtime.KeepAlive(f)
	return fileIdentity{Dev: uint64(st.Dev), Ino: st.Ino}, nil
}

// reclaimOrphan removes one exact candidate final name under the A.1
// protocol: no-follow stat with regular-file/link-count/device checks,
// capture (dev,ino), re-stat immediately before unlink, and refuse any
// identity change. It reports whether a name was removed.
func (s *Store) reclaimOrphan(name string) (bool, error) {
	s.hook("promote:reclaim-stat")
	id, ok, err := s.fs.StatName(s.dir, name)
	if err != nil {
		return false, err
	}
	if !ok {
		return false, nil
	}
	s.hook("promote:reclaim-unlink")
	again, ok, err := s.fs.StatName(s.dir, name)
	if err != nil {
		return false, err
	}
	if !ok || again != id {
		return false, fmt.Errorf("%w: orphan %q changed identity between stat and unlink", ErrPathUnsafe, name)
	}
	if err := s.fs.Unlink(s.dir, name); err != nil {
		return false, fmt.Errorf("unlink orphan %s: %w", name, err)
	}
	return true, nil
}

// unlinkChecked removes one old-generation name with the same identity
// discipline as orphan reclamation.
func (s *Store) unlinkChecked(name string) error {
	id, ok, err := s.fs.StatName(s.dir, name)
	if err != nil {
		return err
	}
	if !ok {
		return nil
	}
	again, ok, err := s.fs.StatName(s.dir, name)
	if err != nil {
		return err
	}
	if !ok || again != id {
		return fmt.Errorf("%w: %q changed identity between stat and unlink", ErrPathUnsafe, name)
	}
	if err := s.fs.Unlink(s.dir, name); err != nil {
		return fmt.Errorf("unlink %s: %w", name, err)
	}
	return nil
}

// writeSyncClose writes content at offset zero, syncs, and closes f.
func (s *Store) writeSyncClose(f *os.File, content []byte, kind, writeLabel, syncLabel, closeLabel string) error {
	s.hook(writeLabel)
	if err := s.fs.WriteAt(f, content, 0); err != nil {
		_ = f.Close()
		return fmt.Errorf("write %s: %w", kind, err)
	}
	s.hook(syncLabel)
	if err := s.fs.SyncFile(f); err != nil {
		_ = f.Close()
		return wrapSync(kind, err)
	}
	s.hook(closeLabel)
	if err := s.fs.CloseFile(f); err != nil {
		return fmt.Errorf("close %s: %w", kind, err)
	}
	return nil
}

// buildWALHeaderBytes assembles the empty candidate WAL: header only, first
// sequence continuing the checkpoint's record count.
func (s *Store) buildWALHeaderBytes(gen, firstSeq uint64) ([]byte, error) {
	now := s.clock().UTC()
	return format.AppendContainerHeader(nil, format.ContainerHeader{
		Kind:          format.ContainerWAL,
		Generation:    gen,
		CreatedSec:    now.Unix(),
		CreatedNanos:  uint32(now.Nanosecond()),
		RecordCount:   0,
		FirstSequence: firstSeq,
	})
}

// randomNonce returns 128 bits of random lowercase hex for temp names
// (ADR 0011 B.5).
func randomNonce() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand on Linux cannot fail after boot entropy; treat a
		// failure as unrecoverable environment damage.
		panic(fmt.Sprintf("binstate: crypto/rand failed: %v", err))
	}
	return hex.EncodeToString(b[:])
}

// openStoreDirForWrite resolves the store directory with the no-follow
// component walk; with create, an absent final component is created 0700
// under the resolved parent.
func openStoreDirForWrite(path string, create bool) (*os.File, error) {
	dir, err := openDirNoFollow(path)
	if err == nil || !create || !errors.Is(err, os.ErrNotExist) {
		return dir, err
	}
	clean := filepath.Clean(path)
	parentPath, base := filepath.Split(clean)
	if parentPath == "" {
		parentPath = "."
	}
	if base == "" || base == "." || base == ".." || base == "/" {
		return nil, fmt.Errorf("%w: cannot create store directory at %q", ErrPathUnsafe, path)
	}
	parent, err := openDirNoFollow(parentPath)
	if err != nil {
		return nil, err
	}
	defer parent.Close() //nolint:errcheck // read-only directory descriptor
	if err := syscall.Mkdirat(int(parent.Fd()), base, 0o700); err != nil && !errors.Is(err, syscall.EEXIST) {
		runtime.KeepAlive(parent)
		return nil, &os.PathError{Op: "mkdirat", Path: clean, Err: err}
	}
	runtime.KeepAlive(parent)
	return openDirNoFollow(path)
}

// Filesystem magic numbers for the B.4 support matrix (linux/magic.h).
const (
	fsMagicExt   = 0xEF53     // ext2/ext3/ext4 share EXT*_SUPER_MAGIC
	fsMagicTmpfs = 0x01021994 // TMPFS_MAGIC
)

// checkWritableFilesystem enforces the ADR 0011 B.4 writable support
// matrix before the lock is taken or any data file is touched: durability
// is identified from the filesystem type, never inferred from "fsync
// returned nil". The ext family is the reference local filesystem (the
// crash matrices in this slice are its evidence; other local types fail by
// default until their own matrices pass). tmpfs is writable only in
// explicit ephemeral mode with SyncNever — no power-loss durability exists
// for SyncAlways to buy. Network/FUSE/overlay/unknown types fail closed;
// read-only access through OpenReader remains available on them.
func checkWritableFilesystem(dir *os.File, sync SyncPolicy, ephemeral bool) error {
	var st syscall.Statfs_t
	if err := syscall.Fstatfs(int(dir.Fd()), &st); err != nil {
		runtime.KeepAlive(dir)
		return &os.PathError{Op: "fstatfs", Path: dir.Name(), Err: err}
	}
	runtime.KeepAlive(dir)
	switch int64(st.Type) {
	case fsMagicExt:
		return nil
	case fsMagicTmpfs:
		if !ephemeral {
			return fmt.Errorf(
				"%w: %q is on tmpfs; writable open requires the explicit ephemeral mode (state lives only for the mount)",
				ErrFilesystemUnsupported, dir.Name(),
			)
		}
		if sync == SyncAlways {
			return fmt.Errorf(
				"%w: SyncAlways on tmpfs is unsupported — no power-loss durability exists for the sync to prove",
				ErrFilesystemUnsupported,
			)
		}
		return nil
	default:
		return fmt.Errorf(
			"%w: %q is on filesystem type 0x%x, which is outside the verified writable support matrix",
			ErrFilesystemUnsupported, dir.Name(), st.Type,
		)
	}
}

// rejectSharedWritableDir refuses a writable open of a group- or world-
// writable managed directory (ADR 0011 B.5): the store's namespace safety
// assumes the directory is exclusively controlled by the owner account.
func rejectSharedWritableDir(dir *os.File) error {
	var st syscall.Stat_t
	if err := syscall.Fstat(int(dir.Fd()), &st); err != nil {
		runtime.KeepAlive(dir)
		return &os.PathError{Op: "fstat", Path: dir.Name(), Err: err}
	}
	runtime.KeepAlive(dir)
	if st.Mode&0o022 != 0 {
		return fmt.Errorf("%w: store directory %q is group/world-writable (mode %04o); writable open refused",
			ErrPathUnsafe, dir.Name(), st.Mode&0o777)
	}
	return nil
}

// openWritableDataFile opens one managed data file read/write through the
// fs seam. A missing named file is ErrManifest (CURRENT promises a complete
// generation).
func openWritableDataFile(fs storeFS, dir *os.File, name string) (*os.File, int64, error) {
	f, size, err := fs.OpenRW(dir, name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, 0, fmt.Errorf("%w: CURRENT names %q, which does not exist", ErrManifest, name)
		}
		return nil, 0, err
	}
	return f, size, nil
}

func wrapSync(what string, err error) error {
	return fmt.Errorf("%w: %s: %w", ErrSync, what, err)
}

// realFS is the production write-side file layer: direct dirfd-relative
// syscalls per ADR 0011 B.5.
type realFS struct{}

func (realFS) CreateExclusive(dir *os.File, name string) (*os.File, error) {
	fd, err := syscall.Openat(int(dir.Fd()), name,
		syscall.O_RDWR|syscall.O_CREAT|syscall.O_EXCL|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0o600)
	runtime.KeepAlive(dir)
	if err != nil {
		return nil, &os.PathError{Op: "openat-create", Path: name, Err: err}
	}
	return os.NewFile(uintptr(fd), name), nil
}

func (realFS) OpenRW(dir *os.File, name string) (*os.File, int64, error) {
	return openManagedFileMode(dir, name,
		syscall.O_RDWR|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK)
}

func (realFS) WriteAt(f *os.File, b []byte, off int64) error {
	n, err := f.WriteAt(b, off)
	if err != nil {
		return err
	}
	if n != len(b) {
		return fmt.Errorf("short write: %d of %d bytes", n, len(b))
	}
	return nil
}

func (realFS) SyncFile(f *os.File) error {
	err := syscall.Fdatasync(int(f.Fd()))
	runtime.KeepAlive(f)
	if err != nil {
		return &os.PathError{Op: "fdatasync", Path: f.Name(), Err: err}
	}
	return nil
}

func (realFS) Truncate(f *os.File, size int64) error { return f.Truncate(size) }

func (realFS) CloseFile(f *os.File) error { return f.Close() }

func (realFS) Rename(dir *os.File, oldName, newName string) error {
	err := syscall.Renameat(int(dir.Fd()), oldName, int(dir.Fd()), newName)
	runtime.KeepAlive(dir)
	if err != nil {
		return &os.LinkError{Op: "renameat", Old: oldName, New: newName, Err: err}
	}
	return nil
}

func (realFS) Unlink(dir *os.File, name string) error {
	err := syscall.Unlinkat(int(dir.Fd()), name)
	runtime.KeepAlive(dir)
	if err != nil {
		return &os.PathError{Op: "unlinkat", Path: name, Err: err}
	}
	return nil
}

func (realFS) SyncDir(dir *os.File) error {
	err := syscall.Fsync(int(dir.Fd()))
	runtime.KeepAlive(dir)
	if err != nil {
		return &os.PathError{Op: "fsync", Path: dir.Name(), Err: err}
	}
	return nil
}

func (realFS) StatName(dir *os.File, name string) (fileIdentity, bool, error) {
	fd, err := syscall.Openat(int(dir.Fd()), name,
		syscall.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK, 0)
	runtime.KeepAlive(dir)
	if err != nil {
		if errors.Is(err, syscall.ENOENT) {
			return fileIdentity{}, false, nil
		}
		if errors.Is(err, syscall.ELOOP) {
			return fileIdentity{}, false, fmt.Errorf("%w: %q is a symlink", ErrPathUnsafe, name)
		}
		return fileIdentity{}, false, &os.PathError{Op: "openat", Path: name, Err: err}
	}
	f := os.NewFile(uintptr(fd), name)
	defer f.Close() //nolint:errcheck // stat-only descriptor
	if err := checkManagedFile(f, dir, name); err != nil {
		return fileIdentity{}, false, err
	}
	var st syscall.Stat_t
	if err := syscall.Fstat(int(f.Fd()), &st); err != nil {
		runtime.KeepAlive(f)
		return fileIdentity{}, false, &os.PathError{Op: "fstat", Path: name, Err: err}
	}
	runtime.KeepAlive(f)
	return fileIdentity{Dev: uint64(st.Dev), Ino: st.Ino}, true, nil
}

// checkManagedFile applies the B.5 identity checks to an already-open
// managed file: regular, link count 1, on the directory's device.
func checkManagedFile(f, dir *os.File, name string) error {
	var st, dirSt syscall.Stat_t
	if err := syscall.Fstat(int(f.Fd()), &st); err != nil {
		return &os.PathError{Op: "fstat", Path: name, Err: err}
	}
	if err := syscall.Fstat(int(dir.Fd()), &dirSt); err != nil {
		return &os.PathError{Op: "fstat", Path: dir.Name(), Err: err}
	}
	runtime.KeepAlive(f)
	runtime.KeepAlive(dir)
	if st.Mode&syscall.S_IFMT != syscall.S_IFREG {
		return fmt.Errorf("%w: managed file %q is not a regular file (mode 0x%x)",
			ErrPathUnsafe, name, st.Mode&syscall.S_IFMT)
	}
	if st.Nlink != 1 {
		return fmt.Errorf("%w: managed file %q has link count %d, want 1", ErrPathUnsafe, name, st.Nlink)
	}
	if st.Dev != dirSt.Dev {
		return fmt.Errorf("%w: managed file %q is on device %d, directory is on %d",
			ErrPathUnsafe, name, st.Dev, dirSt.Dev)
	}
	return nil
}
