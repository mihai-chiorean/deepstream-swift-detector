//go:build linux

package binstate

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"

	"github.com/mihai-chiorean/dwellfsm/internal/binstate/format"
)

// OpenReader opens a store directory read-only: no-follow dirfd path
// resolution, shared advisory LOCK, and the full-file verification scan of
// CURRENT + checkpoint + WAL in format.ModeReadOnly (unknown optional TLVs
// are verified, preserved, and exposed; unknown required TLVs and
// unsupported versions are refused). On success the Reader holds the shared
// lock and its descriptors until Close; the report records what the scan
// proved, including a recovered torn tail. On failure no Reader is returned
// and nothing was mutated — the read-only layer never truncates, creates, or
// repairs anything.
func OpenReader(directory string, opts ...ReaderOption) (OpenReaderResult, error) {
	var o readerOptions
	for _, opt := range opts {
		opt(&o)
	}
	if err := o.limits.Validate(); err != nil {
		return OpenReaderResult{}, err
	}
	mode := o.mode
	if mode == format.ModeUnknown {
		mode = format.ModeReadOnly
	}

	dir, err := openDirNoFollow(directory)
	if err != nil {
		return OpenReaderResult{}, err
	}
	r := &Reader{dir: dir, lim: o.limits, scanMode: mode}
	ok := false
	defer func() {
		if !ok {
			r.closed.Store(true) // bypass Close's single-shot guard bookkeeping
			for _, f := range []*os.File{r.checkpoint, r.wal, r.dir, r.lock} {
				if f != nil {
					_ = f.Close()
				}
			}
		}
	}()

	sharedLock, err := r.acquireSharedLock()
	if err != nil {
		return OpenReaderResult{}, err
	}

	var currentBuf []byte
	if o.selectGen != 0 {
		// Explicit generation selection (state repair --select-generation):
		// synthesize the manifest the selected pair implies instead of
		// reading CURRENT. The full verification scan below holds the pair
		// to every remaining cross-artifact rule.
		currentBuf, err = synthesizeCurrent(dir, o.selectGen)
	} else {
		currentBuf, err = readCurrentFile(dir)
	}
	if err != nil {
		return OpenReaderResult{}, err
	}
	cur, err := format.DecodeCurrent(currentBuf)
	if err != nil {
		return OpenReaderResult{}, fmt.Errorf("CURRENT: %w", err)
	}

	ckName, walName := checkpointFileName(cur.Generation), walFileName(cur.Generation)
	ckFile, ckSize, err := openNamedDataFile(dir, ckName)
	if err != nil {
		return OpenReaderResult{}, err
	}
	r.checkpoint = ckFile
	walFile, walSize, err := openNamedDataFile(dir, walName)
	if err != nil {
		return OpenReaderResult{}, err
	}
	r.wal = walFile

	orphans, err := countOrphans(dir, ckName, walName)
	if err != nil {
		return OpenReaderResult{}, err
	}

	res, err := scanStore(
		currentBuf,
		fileSource{f: ckFile, size: ckSize},
		fileSource{f: walFile, size: walSize},
		scanConfig{Limits: o.limits, Mode: mode},
	)
	if err != nil {
		return OpenReaderResult{}, err
	}

	r.index = res.Index
	r.ckRecords = res.CheckpointRecords
	r.report = OpenReport{
		Disposition:       res.Disposition,
		Generation:        res.Current.Generation,
		CheckpointRecords: res.CheckpointRecords,
		WALRecords:        res.WALRecords,
		LiveIdentities:    res.Index.Len(),
		LastRecord:        res.LastRecord,
		ValidWALBytes:     res.ValidWALBytes,
		TruncatedBytes:    res.TruncatedBytes,
		OrphanFiles:       orphans,
		SharedLock:        sharedLock,
	}
	ok = true
	return OpenReaderResult{Reader: r, Report: r.report}, nil
}

// acquireSharedLock opens LOCK no-follow and takes the shared advisory flock
// non-blocking. An exclusively held lock (a live writable owner) is ErrBusy.
// A missing LOCK file proves no cooperating v1 writer exists (writable open
// creates LOCK before touching data), and a read-only open must not mutate
// the store by creating one: the reader proceeds unlocked and reports it.
func (r *Reader) acquireSharedLock() (bool, error) {
	lock, _, err := openManagedFile(r.dir, "LOCK")
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_SH|syscall.LOCK_NB); err != nil {
		flockErr := err
		runtime.KeepAlive(lock)
		_ = lock.Close()
		// EAGAIN == EWOULDBLOCK on Linux.
		if errors.Is(flockErr, syscall.EAGAIN) {
			return false, fmt.Errorf("%w: a writable owner holds the exclusive lock", ErrBusy)
		}
		return false, fmt.Errorf("binstate: flock LOCK: %w", flockErr)
	}
	runtime.KeepAlive(lock)
	r.lock = lock
	return true, nil
}

// openDirNoFollow resolves the store directory by walking every path
// component with O_DIRECTORY|O_NOFOLLOW opens from the root (or CWD for a
// relative path), per ADR 0011 B.5: no component may be a symlink or magic
// link, and the final directory FD is retained for every later
// directory-relative open.
func openDirNoFollow(path string) (*os.File, error) {
	const dirFlags = syscall.O_RDONLY | syscall.O_DIRECTORY | syscall.O_NOFOLLOW | syscall.O_CLOEXEC
	clean := filepath.Clean(path)
	start, rest := ".", clean
	if filepath.IsAbs(clean) {
		start, rest = "/", strings.TrimPrefix(clean, "/")
	}
	fd, err := syscall.Open(start, dirFlags, 0)
	if err != nil {
		return nil, &os.PathError{Op: "open", Path: start, Err: err}
	}
	for rest != "" {
		var comp string
		comp, rest, _ = strings.Cut(rest, "/")
		if comp == "" || comp == "." {
			continue
		}
		next, err := syscall.Openat(fd, comp, dirFlags, 0)
		_ = syscall.Close(fd)
		if err != nil {
			if errors.Is(err, syscall.ELOOP) || errors.Is(err, syscall.ENOTDIR) {
				return nil, fmt.Errorf("%w: path component %q of %q is not a plain directory: %v",
					ErrPathUnsafe, comp, clean, err)
			}
			return nil, &os.PathError{Op: "openat", Path: clean + "/" + comp, Err: err}
		}
		fd = next
	}
	return os.NewFile(uintptr(fd), clean), nil
}

// openManagedFile opens one managed basename dirfd-relative read-only with
// O_NOFOLLOW|O_CLOEXEC and verifies the B.5 identity checks: regular file,
// link count exactly 1, and the directory's device. It returns the open file
// and its stat size.
func openManagedFile(dir *os.File, name string) (*os.File, int64, error) {
	// O_NONBLOCK prevents a FIFO planted at a managed name from blocking
	// the open forever; it is a no-op for the regular files fstat then
	// requires, and this layer never reads with the descriptor in a mode
	// where it matters (pread on regular files ignores it).
	return openManagedFileMode(dir, name,
		syscall.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK)
}

// openManagedFileMode is openManagedFile with caller-selected open flags:
// the writable store opens data files O_RDWR through the same identity
// checks (ADR 0011 B.5).
func openManagedFileMode(dir *os.File, name string, flags int) (*os.File, int64, error) {
	fd, err := syscall.Openat(int(dir.Fd()), name, flags, 0)
	runtime.KeepAlive(dir)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			return nil, 0, fmt.Errorf("%w: managed file %q is a symlink", ErrPathUnsafe, name)
		}
		return nil, 0, &os.PathError{Op: "openat", Path: name, Err: err}
	}
	f := os.NewFile(uintptr(fd), name)
	var st, dirSt syscall.Stat_t
	if err := syscall.Fstat(fd, &st); err != nil {
		_ = f.Close()
		return nil, 0, &os.PathError{Op: "fstat", Path: name, Err: err}
	}
	if err := syscall.Fstat(int(dir.Fd()), &dirSt); err != nil {
		_ = f.Close()
		return nil, 0, &os.PathError{Op: "fstat", Path: dir.Name(), Err: err}
	}
	runtime.KeepAlive(dir)
	if st.Mode&syscall.S_IFMT != syscall.S_IFREG {
		_ = f.Close()
		return nil, 0, fmt.Errorf("%w: managed file %q is not a regular file (mode 0x%x)",
			ErrPathUnsafe, name, st.Mode&syscall.S_IFMT)
	}
	if st.Nlink != 1 {
		_ = f.Close()
		return nil, 0, fmt.Errorf("%w: managed file %q has link count %d, want 1",
			ErrPathUnsafe, name, st.Nlink)
	}
	if st.Dev != dirSt.Dev {
		_ = f.Close()
		return nil, 0, fmt.Errorf("%w: managed file %q is on device %d, directory is on %d",
			ErrPathUnsafe, name, st.Dev, dirSt.Dev)
	}
	return f, st.Size, nil
}

// openNamedDataFile opens one of the two data files CURRENT names. A missing
// named file is ErrManifest: the manifest promises a complete generation, so
// a broken name relationship refuses the store rather than guessing.
func openNamedDataFile(dir *os.File, name string) (*os.File, int64, error) {
	f, size, err := openManagedFile(dir, name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, 0, fmt.Errorf("%w: CURRENT names %q, which does not exist", ErrManifest, name)
		}
		return nil, 0, err
	}
	return f, size, nil
}

// readCurrentFile reads the fixed 48-byte CURRENT manifest. A missing or
// size-invalid CURRENT is ErrManifest: generation selection is impossible
// and normal open never guesses from directory contents.
func readCurrentFile(dir *os.File) ([]byte, error) {
	f, size, err := openManagedFile(dir, "CURRENT")
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("%w: CURRENT does not exist", ErrManifest)
		}
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only descriptor; close cannot lose data
	if size != format.CurrentSize {
		return nil, fmt.Errorf("%w: CURRENT is %d bytes, the v1 manifest is exactly %d",
			ErrManifest, size, format.CurrentSize)
	}
	buf := make([]byte, format.CurrentSize)
	if n, err := f.ReadAt(buf, 0); n != len(buf) {
		if err == nil {
			err = fmt.Errorf("short read: %d of %d bytes", n, len(buf))
		}
		return nil, fmt.Errorf("binstate: read CURRENT: %w", err)
	}
	return buf, nil
}

// synthesizeCurrent builds the 48-byte manifest the selected generation's
// pair implies: the checkpoint's exact stat size and the WAL first sequence
// its record count requires. Only the checkpoint container header is read
// here; the caller's full verification scan enforces everything else. The
// source directory is never mutated.
func synthesizeCurrent(dir *os.File, gen uint64) ([]byte, error) {
	name := checkpointFileName(gen)
	f, size, err := openManagedFile(dir, name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("%w: selected generation %d has no %s", ErrManifest, gen, name)
		}
		return nil, err
	}
	defer f.Close() //nolint:errcheck // read-only descriptor
	var hdrBuf [format.ContainerHeaderSize]byte
	if n, rerr := f.ReadAt(hdrBuf[:], 0); n != len(hdrBuf) {
		if rerr == nil {
			rerr = fmt.Errorf("short read: %d of %d bytes", n, len(hdrBuf))
		}
		return nil, fmt.Errorf("%w: selected checkpoint %s: %v", format.ErrCorrupt, name, rerr)
	}
	h, err := format.DecodeContainerHeader(hdrBuf[:])
	if err != nil {
		return nil, fmt.Errorf("selected checkpoint %s: %w", name, err)
	}
	if h.Kind != format.ContainerCheckpoint {
		return nil, fmt.Errorf("%w: %s carries a %s container magic", format.ErrCorrupt, name, h.Kind)
	}
	if h.Generation != gen {
		return nil, fmt.Errorf("%w: %s declares generation %d, selected %d",
			format.ErrCorrupt, name, h.Generation, gen)
	}
	if h.RecordCount == ^uint64(0) {
		return nil, fmt.Errorf("%w: selected checkpoint record count cannot be continued by a WAL sequence",
			format.ErrSequence)
	}
	return format.AppendCurrent(nil, format.Current{
		Generation:       gen,
		CheckpointBytes:  uint64(size),
		WALFirstSequence: h.RecordCount + 1,
	})
}

// countOrphans counts directory entries that look like generation data or
// temp files but are not the two names CURRENT selects. Orphans are
// findings for the report, never data authority, and the read-only layer
// never removes them.
func countOrphans(dir *os.File, ckName, walName string) (int, error) {
	// Names are streamed in fixed batches so a hostile directory with
	// millions of entries costs one bounded slice, not one string per
	// entry held simultaneously; only the count is retained. The stream is
	// rewound first: an earlier listing (creation's foreign-entry check)
	// may have consumed it.
	if _, err := dir.Seek(0, 0); err != nil {
		return 0, fmt.Errorf("binstate: rewind store directory: %w", err)
	}
	orphans := 0
	for {
		names, err := dir.Readdirnames(256)
		for _, name := range names {
			switch {
			case name == ckName || name == walName:
			case strings.HasPrefix(name, ".tmp-"),
				strings.HasPrefix(name, "checkpoint-"),
				strings.HasPrefix(name, "wal-"):
				orphans++
			}
		}
		if err != nil {
			runtime.KeepAlive(dir)
			if errors.Is(err, io.EOF) {
				return orphans, nil
			}
			return 0, fmt.Errorf("binstate: list store directory: %w", err)
		}
	}
}

// isTransientRead is the closed post-open transient-read allowlist (ADR 0011
// section 7): scheduler/resource pressure that does not contradict stored
// bytes. Everything else defaults to fatal.
func isTransientRead(err error) bool {
	// EAGAIN == EWOULDBLOCK on Linux.
	return errors.Is(err, syscall.EAGAIN) ||
		errors.Is(err, syscall.ENOMEM) ||
		errors.Is(err, syscall.EMFILE) ||
		errors.Is(err, syscall.ENFILE)
}

// fileSource adapts a pread-capable file plus its stat size to the scanner's
// source abstraction.
type fileSource struct {
	f    *os.File
	size int64
}

func (s fileSource) ReadAt(p []byte, off int64) (int, error) { return s.f.ReadAt(p, off) }
func (s fileSource) Size() int64                             { return s.size }
