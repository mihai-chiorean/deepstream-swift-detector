// atomicfile_linux.go — the plain atomic checkpoint writer. It replaces the retired root-anchored dirfd walk and
// nlink/owner/mode revalidation choreography: on this single-user device
// anyone who could plant symlinks in the private checkpoint directory could
// rewrite the (unkeyed-digest) checkpoint itself, so the write path defended a
// principal the read path correctly declines to model. What actually matters —
// durability and atomicity — is fully preserved: randomized exclusive temp,
// write, fsync file, rename, fsync directory; O_NOFOLLOW on load; size cap;
// owner-only 0600/0700 modes.
package restartcheckpoint

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// saveCrashHook is the death-injection seam for the writer's
// acceptance tests: a test CHILD PROCESS os.Exit()s at a named step, so deferred
// cleanup does not run — the same file-state a SIGKILL leaves behind.
// Production leaves it nil.
var saveCrashHook func(step string)

const (
	saveStepTempCreated  = "temp-created"
	saveStepFileSynced   = "file-synced"
	saveStepBeforeRename = "before-rename"
	saveStepAfterRename  = "after-rename"
)

func crashPoint(step string) {
	if saveCrashHook != nil {
		saveCrashHook(step)
	}
}

// validateCheckpointPath rejects paths that cannot name a checkpoint:
// relative or unclean paths, a filesystem-root parent, and an invalid final
// component. This is configuration validation, not attack defense.
func validateCheckpointPath(path string) error {
	if path == "" || !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return errors.New("checkpoint path must be a clean absolute path")
	}
	if filepath.Dir(path) == "/" {
		return errors.New("checkpoint parent must not be filesystem root")
	}
	base := filepath.Base(path)
	if base == "" || base == "." || base == ".." || strings.ContainsRune(base, '/') {
		return errors.New("checkpoint filename is invalid")
	}
	return nil
}

// prepareParent creates the checkpoint parent when absent and tightens it to
// owner-only 0700 — the ~15-line startup MkdirAll+Chmod that replaced
// PrepareParent's dirfd migration. Checkpoints carry derived residential
// geometry, so a pre-checkpoint 0755 directory is restricted, never widened.
func prepareParent(path string) error {
	if err := validateCheckpointPath(path); err != nil {
		return err
	}
	parent := filepath.Dir(path)
	if err := os.MkdirAll(parent, 0o700); err != nil {
		return fmt.Errorf("create checkpoint directory: %w", err)
	}
	if err := os.Chmod(parent, 0o700); err != nil {
		return fmt.Errorf("restrict checkpoint parent: %w", err)
	}
	return nil
}

// loadSecure reads the checkpoint without following a final-component symlink
// (O_NOFOLLOW is retained from the old layer — it guards misconfiguration,
// costs nothing, and keeps Load read-only) and enforces the size cap before
// reading.
func loadSecure(path string) ([]byte, error) {
	if err := validateCheckpointPath(path); err != nil {
		return nil, fmt.Errorf("%w: unsafe checkpoint path: %v", ErrCorrupt, err)
	}
	file, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, ErrMissing
		}
		return nil, fmt.Errorf("%w: %v", ErrCorrupt, err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("load checkpoint: %w", err)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: checkpoint target is not a regular file", ErrCorrupt)
	}
	if info.Size() > MaxFileBytes {
		return nil, fmt.Errorf("%w: file exceeds %d bytes", ErrCorrupt, MaxFileBytes)
	}
	payload, err := io.ReadAll(io.LimitReader(file, MaxFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("load checkpoint: %w", err)
	}
	return payload, nil
}

// saveSecure is the plain atomic writer: randomized exclusive temp at 0600,
// write, fsync file, rename over the target, fsync directory.
//
// The temp name randomization (os.CreateTemp, O_EXCL under the hood) is a
// crash-safety requirement, not hygiene: a kill between create and rename
// leaves the temp file behind, and with a FIXED temp name every subsequent
// save would then fail on the O_EXCL collision — one crash converting into
// permanent checkpoint loss. With randomized names, residue is inert and the
// next save always gets a fresh name (the death-injection tests pin
// exactly this).
func saveSecure(path string, payload []byte) error {
	if err := validateCheckpointPath(path); err != nil {
		return err
	}
	parent := filepath.Dir(path)
	if err := os.MkdirAll(parent, 0o700); err != nil {
		return fmt.Errorf("create checkpoint directory: %w", err)
	}
	temp, err := os.CreateTemp(parent, ".notifier-checkpoint-*")
	if err != nil {
		return fmt.Errorf("create exclusive checkpoint temp: %w", err)
	}
	tempName := temp.Name()
	renamed := false
	defer func() {
		_ = temp.Close()
		if !renamed {
			_ = os.Remove(tempName)
		}
	}()
	crashPoint(saveStepTempCreated)
	if _, err := temp.Write(payload); err != nil {
		return fmt.Errorf("write checkpoint temp: %w", err)
	}
	if err := temp.Sync(); err != nil {
		return fmt.Errorf("sync checkpoint temp: %w", err)
	}
	crashPoint(saveStepFileSynced)
	if err := temp.Close(); err != nil {
		return fmt.Errorf("close checkpoint temp: %w", err)
	}
	crashPoint(saveStepBeforeRename)
	if err := os.Rename(tempName, path); err != nil {
		return fmt.Errorf("replace checkpoint: %w", err)
	}
	renamed = true
	crashPoint(saveStepAfterRename)
	if err := syncDir(parent); err != nil {
		return fmt.Errorf("sync checkpoint directory: %w", err)
	}
	return nil
}

// removeSecure unlinks the checkpoint and fsyncs its parent so the removal is
// durable across a crash. A missing file (or missing parent) is success:
// invalidation is idempotent.
func removeSecure(path string) error {
	if err := validateCheckpointPath(path); err != nil {
		return err
	}
	if err := os.Remove(path); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if err := syncDir(filepath.Dir(path)); err != nil {
		return fmt.Errorf("sync checkpoint directory: %w", err)
	}
	return nil
}

func syncDir(parent string) error {
	dir, err := os.OpenFile(parent, os.O_RDONLY|syscall.O_DIRECTORY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return err
	}
	syncErr := dir.Sync()
	closeErr := dir.Close()
	if syncErr != nil {
		return syncErr
	}
	return closeErr
}
