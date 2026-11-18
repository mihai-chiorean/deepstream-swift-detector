//go:build !linux

package binstate

import (
	"context"
	"fmt"
)

// Compact fails closed on platforms without the writable store
// implementation (ADR 0011 B.4 support matrix); no Store can be constructed
// here, so this exists only to keep the shared surface compiling.
func (s *Store) Compact(context.Context) error {
	return fmt.Errorf("%w: compaction is implemented on Linux only", ErrLockUnsupported)
}

func (s *Store) compact(context.Context, bool) error {
	return fmt.Errorf("%w: compaction is implemented on Linux only", ErrLockUnsupported)
}
