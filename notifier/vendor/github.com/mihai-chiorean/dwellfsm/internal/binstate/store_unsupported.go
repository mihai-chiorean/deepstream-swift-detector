//go:build !linux

package binstate

import "fmt"

// OpenStore fails closed on platforms without the tested no-follow dirfd
// path layer, exclusive advisory locking, and crash matrix (ADR 0011 B.4
// support matrix: only Linux is implemented; macOS/Windows stay unsupported
// until their lock, path, sync, and crash matrices exist).
func OpenStore(directory string, _ ...StoreOption) (OpenStoreResult, error) {
	return OpenStoreResult{}, fmt.Errorf(
		"%w: writable binary store access is implemented on Linux only (directory %q)",
		ErrLockUnsupported, directory,
	)
}
