package dwellfsm

import (
	"context"
	"time"
	"unsafe"
)

// StreamStatus combines last-known truth, evidence validity, and source
// freshness without flattening them into one ambiguous state enum.
type StreamStatus struct {
	MachineStatus
	LastActive time.Time
	Freshness  Freshness
}

// Status returns the status of a resident stream without loading persisted
// state, creating a Machine, refreshing activity, or changing freshness.
func (r *Runtime) Status(ctx context.Context, id StreamID) (StreamStatus, error) {
	if err := id.Validate(); err != nil {
		return StreamStatus{}, err
	}
	if !r.beginAdmission() {
		return StreamStatus{}, ErrRuntimeDraining
	}
	defer r.endAdmission()
	return r.requestStatus(ctx, r.shardFor(id), id, nil)
}

// HandleStatus returns the status of a resident registered stream. A stale or
// foreign handle is rejected before residency is inspected; a live detached
// route returns ErrNotFound and remains detached.
func (r *Runtime) HandleStatus(ctx context.Context, handle StreamHandle) (StreamStatus, error) {
	if !r.beginAdmission() {
		return StreamStatus{}, ErrRuntimeDraining
	}
	defer r.endAdmission()
	reg, err := r.resolveRegistration(handle)
	if err != nil {
		return StreamStatus{}, err
	}
	return r.requestStatus(ctx, reg.shard, reg.id, reg)
}

func (r *Runtime) requestStatus(ctx context.Context, sh *shard, id StreamID, reg *streamRegistration) (StreamStatus, error) {
	response := make(chan runtimeStatusResult, 1)
	request := &runtimeStatusRequest{response: response, reg: reg, id: id}
	work := shardWork{kind: shardWorkStatus, payload: unsafe.Pointer(request)}
	select {
	case sh.queue <- work:
	case <-ctx.Done():
		return StreamStatus{}, ctx.Err()
	case <-r.terminalCh:
		return StreamStatus{}, r.workerTerminalErrorNow(sh)
	case <-r.stopCh:
		return StreamStatus{}, ErrRuntimeDraining
	}
	select {
	case result := <-response:
		return result.status, result.err
	case <-ctx.Done():
		return StreamStatus{}, ctx.Err()
	case <-r.terminalCh:
		select {
		case result := <-response:
			return result.status, result.err
		default:
			return StreamStatus{}, r.workerTerminalErrorNow(sh)
		}
	}
}

func (r *Runtime) handleStatus(sh *shard, request *runtimeStatusRequest) {
	if request == nil || request.response == nil {
		r.markRuntimeTerminal(ErrRuntimeWorkerTerminal)
		return
	}
	if request.reg != nil {
		if request.reg.slot == nil || request.reg.slot.active.Load() != request.reg {
			request.response <- runtimeStatusResult{err: ErrStaleStreamHandle}
			return
		}
		if request.reg.machineState == nil {
			request.response <- runtimeStatusResult{err: ErrNotFound}
			return
		}
	}
	ss := sh.streams[request.id]
	if ss == nil || ss.machine == nil || (request.reg != nil && request.reg.machineState != ss) {
		request.response <- runtimeStatusResult{err: ErrNotFound}
		return
	}
	freshness := ss.freshness
	if r.staleAfter <= 0 {
		freshness = FreshnessFresh
	}
	request.response <- runtimeStatusResult{status: StreamStatus{
		MachineStatus: ss.machine.Status(),
		LastActive:    ss.lastActive,
		Freshness:     freshness,
	}}
}
