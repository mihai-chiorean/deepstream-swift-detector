package dwellfsm

import (
	"fmt"
	"log/slog"
)

// shardExitMode is why a shard worker loop returned.
type shardExitMode uint8

const (
	shardExitNormal shardExitMode = iota
	shardExitTerminal
	shardExitUnexpected
)

// runShardWorker owns one shard's worker goroutine for the Runtime's lifetime.
// It installs the terminal-failure boundary, runs the queue loop through its
// stopping and final-drain phases, and settles the shard on the way out.
func (r *Runtime) runShardWorker(idx int, sh *shard) {
	normalExit := false
	terminalExit := false
	defer func() {
		if rv := recover(); rv != nil {
			cause := fmt.Errorf("%w: shard %d outer panic: %v", ErrRuntimeWorkerTerminal, idx, rv)
			sh.workerCause.Store(&runtimeWorkerCause{err: cause})
			r.recordSnapshotTerminalFailure(idx, snapshotShardWorker, cause)
			r.markRuntimeTerminal(cause)
			terminalExit = true
		} else if !normalExit && !terminalExit {
			cause := fmt.Errorf("%w: shard %d exited unexpectedly", ErrRuntimeWorkerTerminal, idx)
			sh.workerCause.Store(&runtimeWorkerCause{err: cause})
			r.recordSnapshotTerminalFailure(idx, snapshotShardWorker, cause)
			r.markRuntimeTerminal(cause)
			terminalExit = true
		}
		if terminalExit {
			// A control may already be queued and wait for terminal completion
			// before it can end admission. Salvage until the barrier first, then
			// drain the now-stable queue without callbacks.
			r.salvageTerminalUntilAdmissionsDone(sh)
		}
		close(sh.workerDone)
		sh.closeSnapshots()
		r.wg.Done()
	}()

	// Logger.With may run hostile user code; the outer recovery is installed
	// before this call, matching the default worker's historical boundary.
	log := r.logger.With("shard", idx)
	switch r.runShardQueue(sh, log) {
	case shardExitNormal:
		normalExit = true
	case shardExitTerminal:
		terminalExit = true
	case shardExitUnexpected:
		// Leave both exit flags false so the outer defer publishes the
		// established unexpected-worker terminal transition.
	}
}

// runShardQueue is the running phase: serve work until the Runtime stops.
func (r *Runtime) runShardQueue(sh *shard, log *slog.Logger) shardExitMode {
	for {
		select {
		case work, ok := <-sh.queue:
			if !ok {
				return shardExitUnexpected
			}
			if sh.terminal.Load() {
				r.salvageTerminalWork(sh, work)
				return shardExitTerminal
			}
			r.handleWork(sh, work, log)
			sh.signalIfIdle()
		case <-r.stopCh:
			return r.runShardQueueStopping(sh, log)
		}
	}
}

// runShardQueueStopping serves work after stop is signalled and waits for the
// admission barrier before the final drain.
func (r *Runtime) runShardQueueStopping(sh *shard, log *slog.Logger) shardExitMode {
	for {
		select {
		case work, ok := <-sh.queue:
			if !ok {
				return shardExitUnexpected
			}
			if sh.terminal.Load() {
				r.salvageTerminalWork(sh, work)
				return shardExitTerminal
			}
			r.handleWork(sh, work, log)
			sh.signalIfIdle()
		case <-r.terminalCh:
			return shardExitTerminal
		case <-r.admissionsDone:
			return r.finishStableDrain(sh, log)
		}
	}
}

// finishStableDrain empties a queue no producer can still write to, then
// persists the shard's final state.
func (r *Runtime) finishStableDrain(sh *shard, log *slog.Logger) shardExitMode {
	for {
		select {
		case work, ok := <-sh.queue:
			if !ok {
				return shardExitUnexpected
			}
			if sh.terminal.Load() {
				r.salvageTerminalWork(sh, work)
				return shardExitTerminal
			}
			r.handleWork(sh, work, log)
		case <-r.terminalCh:
			return shardExitTerminal
		default:
			r.persistShardState(sh, log)
			return shardExitNormal
		}
	}
}
