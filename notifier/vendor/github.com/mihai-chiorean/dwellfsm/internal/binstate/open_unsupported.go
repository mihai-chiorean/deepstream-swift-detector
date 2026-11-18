//go:build !linux

package binstate

import "fmt"

// OpenReader fails closed on platforms without the tested no-follow dirfd
// path layer and shared advisory locking (ADR 0011 B.4 support matrix: only
// Linux is implemented; macOS/Windows stay unsupported until their lock,
// path, and crash matrices exist).
func OpenReader(directory string, _ ...ReaderOption) (OpenReaderResult, error) {
	return OpenReaderResult{}, fmt.Errorf(
		"%w: read-only binary store access is implemented on Linux only (directory %q)",
		ErrLockUnsupported, directory,
	)
}

// isTransientRead never matches on unsupported platforms; no Reader can be
// constructed here.
func isTransientRead(error) bool { return false }
