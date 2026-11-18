// atomicfile_test.go — acceptance for the plain atomic writer. The death-injection tests re-exec this test binary
// and os.Exit() the CHILD at each writer step, so deferred cleanup never runs
// — the honest file-state a SIGKILL leaves. Every timeline must leave the
// visible path as either the old or the new checkpoint AND leave the next
// save able to succeed: no crash point may wedge future saves with temp
// residue.
package restartcheckpoint

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

func TestSaveAtomicWritesOwnerOnlyAndRoundTrips(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	path := filepath.Join(dir, "checkpoint.json")
	payload, err := Encode(time.Now(), testBinding, testState{Count: 9})
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveAtomic(path, payload); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Fatalf("mode=%#o, want 0600", got)
	}
	parentInfo, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := parentInfo.Mode().Perm(); got != 0o700 {
		t.Fatalf("created parent mode=%#o, want 0700", got)
	}
	var got testState
	if _, err := Load(path, testBinding, time.Now(), time.Minute, &got); err != nil || got.Count != 9 {
		t.Fatalf("load state=%+v err=%v", got, err)
	}
	if matches, err := filepath.Glob(filepath.Join(dir, ".notifier-checkpoint-*")); err != nil || len(matches) != 0 {
		t.Fatalf("clean save left temp remnants=%v err=%v", matches, err)
	}
}

func TestLoadRejectsNonRegularTargetsWithoutFollowingSymlinks(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	path := filepath.Join(dir, "checkpoint.json")
	payload, err := Encode(time.Now(), testBinding, testState{Count: 9})
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveAtomic(path, payload); err != nil {
		t.Fatal(err)
	}

	var got testState
	symlink := filepath.Join(dir, "symlink.json")
	if err := os.Symlink(path, symlink); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(symlink, testBinding, time.Now(), time.Minute, &got); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("Load final symlink err=%v, want corrupt (O_NOFOLLOW retained)", err)
	}

	directory := filepath.Join(dir, "directory.json")
	if err := os.Mkdir(directory, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(directory, testBinding, time.Now(), time.Minute, &got); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("Load directory err=%v, want corrupt", err)
	}
}

func TestPrepareParentRestrictsExistingDirectoryThenLoadReportsMissing(t *testing.T) {
	parent := filepath.Join(t.TempDir(), "notifier")
	if err := os.Mkdir(parent, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(parent, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(parent, "state-v1.json")
	if err := PrepareParent(path); err != nil {
		t.Fatal(err)
	}
	if err := PrepareParent(path); err != nil {
		t.Fatalf("idempotent prepare: %v", err)
	}
	info, err := os.Stat(parent)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o700 {
		t.Fatalf("prepared parent mode=%#o, want 0700", got)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("prepare created checkpoint target: %v", err)
	}
	var got testState
	if _, err := Load(path, testBinding, time.Now(), time.Minute, &got); !errors.Is(err, ErrMissing) || errors.Is(err, ErrCorrupt) {
		t.Fatalf("load after prepare err=%v, want missing only", err)
	}
}

func TestCheckpointPathValidationFailsClosed(t *testing.T) {
	payload, err := Encode(time.Now(), testBinding, testState{Count: 3})
	if err != nil {
		t.Fatal(err)
	}
	for name, path := range map[string]string{
		"filesystem-root-parent": "/sev-root-parent-checkpoint-test",
		"relative":               "relative/state.json",
		"unclean":                "/tmp/../tmp/state.json/../state.json",
	} {
		t.Run(name, func(t *testing.T) {
			if err := SaveAtomic(path, payload); err == nil {
				t.Fatalf("SaveAtomic accepted %s path", name)
			}
			if err := PrepareParent(path); !errors.Is(err, ErrCorrupt) {
				t.Fatalf("PrepareParent %s err=%v, want corrupt", name, err)
			}
			var got testState
			if _, err := Load(path, testBinding, time.Now(), time.Minute, &got); !errors.Is(err, ErrCorrupt) {
				t.Fatalf("Load %s err=%v, want corrupt", name, err)
			}
		})
	}
}

func TestRemoveDurableInvalidatesRegularCheckpoint(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "state")
	path := filepath.Join(dir, "checkpoint.json")
	payload, err := Encode(time.Now(), testBinding, testState{Count: 9})
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveAtomic(path, payload); err != nil {
		t.Fatal(err)
	}
	if err := RemoveDurable(path); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stat after invalidation err=%v, want not-exist", err)
	}
	if err := RemoveDurable(path); err != nil {
		t.Fatalf("repeated invalidation: %v", err)
	}
	if err := RemoveDurable(filepath.Join(t.TempDir(), "absent", "state.json")); err != nil {
		t.Fatalf("invalidation with absent parent: %v", err)
	}
}

func TestStaleTempResidueNeverBlocksSaves(t *testing.T) {
	// A crash between temp create and rename leaves a temp file behind. With
	// randomized exclusive names that residue must be inert: the next save
	// picks a fresh name and succeeds (avoiding the fixed-name O_EXCL
	// wedge).
	dir := filepath.Join(t.TempDir(), "state")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	residue := filepath.Join(dir, ".notifier-checkpoint-stale-residue")
	if err := os.WriteFile(residue, []byte("dead process leftovers"), 0o600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "checkpoint.json")
	payload, err := Encode(time.Now(), testBinding, testState{Count: 11})
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveAtomic(path, payload); err != nil {
		t.Fatalf("residue blocked the save: %v", err)
	}
	var got testState
	if _, err := Load(path, testBinding, time.Now(), time.Minute, &got); err != nil || got.Count != 11 {
		t.Fatalf("load state=%+v err=%v", got, err)
	}
}

// TestSaveAtomicDeathInjectionHelper is the re-exec child. It is a no-op
// unless the death-injection environment is set by the parent test below.
func TestSaveAtomicDeathInjectionHelper(t *testing.T) {
	step := os.Getenv("CHECKPOINT_SAVE_DEATH_STEP")
	if step == "" {
		t.Skip("death-injection child process only")
	}
	payload, err := os.ReadFile(os.Getenv("CHECKPOINT_SAVE_DEATH_PAYLOAD_FILE"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(3)
	}
	saveCrashHook = func(s string) {
		if s == step {
			// A real kill runs no deferred cleanup; neither does os.Exit.
			os.Exit(42)
		}
	}
	if err := SaveAtomic(os.Getenv("CHECKPOINT_SAVE_DEATH_PATH"), payload); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(3)
	}
	os.Exit(3) // the step never fired — the injection point is broken
}

func TestSaveAtomicDeathInjectionKeepsVisiblePathValidAndFutureSavesWorking(t *testing.T) {
	if os.Getenv("CHECKPOINT_SAVE_DEATH_STEP") != "" {
		t.Skip("not the parent process")
	}
	savedAt := time.Date(2026, 8, 28, 12, 0, 0, 0, time.UTC)
	dir := filepath.Join(t.TempDir(), "state")
	path := filepath.Join(dir, "checkpoint.json")
	oldPayload, err := Encode(savedAt, testBinding, testState{Count: 1})
	if err != nil {
		t.Fatal(err)
	}

	for stepIndex, testCase := range []struct {
		step        string
		wantNew     bool
		wantResidue bool
	}{
		{step: saveStepTempCreated, wantNew: false, wantResidue: true},
		{step: saveStepFileSynced, wantNew: false, wantResidue: true},
		{step: saveStepBeforeRename, wantNew: false, wantResidue: true},
		// After the rename the temp IS the visible path: the new checkpoint
		// is durable even though the directory fsync never ran (the entry
		// may be lost on power failure, which restores the old checkpoint —
		// still "old or new", never a partial).
		{step: saveStepAfterRename, wantNew: true, wantResidue: false},
	} {
		t.Run(testCase.step, func(t *testing.T) {
			if err := SaveAtomic(path, oldPayload); err != nil {
				t.Fatal(err)
			}
			newCount := 10 + stepIndex
			newPayload, err := Encode(savedAt.Add(time.Second), testBinding, testState{Count: newCount})
			if err != nil {
				t.Fatal(err)
			}
			payloadFile := filepath.Join(t.TempDir(), "payload.json")
			if err := os.WriteFile(payloadFile, newPayload, 0o600); err != nil {
				t.Fatal(err)
			}

			child := exec.Command(os.Args[0], "-test.run=TestSaveAtomicDeathInjectionHelper$")
			child.Env = append(os.Environ(),
				"CHECKPOINT_SAVE_DEATH_STEP="+testCase.step,
				"CHECKPOINT_SAVE_DEATH_PATH="+path,
				"CHECKPOINT_SAVE_DEATH_PAYLOAD_FILE="+payloadFile,
			)
			output, err := child.CombinedOutput()
			var exitErr *exec.ExitError
			if !errors.As(err, &exitErr) || exitErr.ExitCode() != 42 {
				t.Fatalf("child did not die at %s: err=%v output=%s", testCase.step, err, output)
			}

			// The visible path is EITHER the old or the new checkpoint and
			// always decodes with a valid integrity digest — never a partial.
			var visible testState
			if _, err := Load(path, testBinding, savedAt.Add(2*time.Second), time.Minute, &visible); err != nil {
				t.Fatalf("visible checkpoint unreadable after %s death: %v", testCase.step, err)
			}
			wantCount := 1
			if testCase.wantNew {
				wantCount = newCount
			}
			if visible.Count != wantCount {
				t.Fatalf("visible checkpoint after %s death = %+v, want count %d", testCase.step, visible, wantCount)
			}

			residue, err := filepath.Glob(filepath.Join(dir, ".notifier-checkpoint-*"))
			if err != nil {
				t.Fatal(err)
			}
			if testCase.wantResidue && len(residue) == 0 {
				t.Fatalf("%s death left no temp residue — the injection did not exercise the crash window", testCase.step)
			}

			// No crash point may wedge future saves: the very next save must
			// succeed despite the residue, and its content must win.
			followUp, err := Encode(savedAt.Add(3*time.Second), testBinding, testState{Count: 100 + stepIndex})
			if err != nil {
				t.Fatal(err)
			}
			if err := SaveAtomic(path, followUp); err != nil {
				t.Fatalf("save after %s death: %v", testCase.step, err)
			}
			var recovered testState
			if _, err := Load(path, testBinding, savedAt.Add(4*time.Second), time.Minute, &recovered); err != nil || recovered.Count != 100+stepIndex {
				t.Fatalf("follow-up save after %s death: state=%+v err=%v", testCase.step, recovered, err)
			}
		})
	}
}
