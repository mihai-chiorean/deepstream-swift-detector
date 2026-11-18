//go:build !linux

package binstate

import "fmt"

// BuildStore fails closed on platforms without the writable store
// implementation (ADR 0011 B.4 support matrix).
func BuildStore(directory string, _ []BuildRecord, _ ...StoreOption) (OpenStoreResult, error) {
	return OpenStoreResult{}, fmt.Errorf(
		"%w: store creation is implemented on Linux only (directory %q)", ErrLockUnsupported, directory,
	)
}

// BuildStoreFromReader fails closed on platforms without the writable store
// implementation (ADR 0011 B.4 support matrix).
func BuildStoreFromReader(directory string, _ *Reader, _ ...StoreOption) (OpenStoreResult, error) {
	return OpenStoreResult{}, fmt.Errorf(
		"%w: store creation is implemented on Linux only (directory %q)", ErrLockUnsupported, directory,
	)
}
