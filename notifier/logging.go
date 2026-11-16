package main

import (
	"io"
	"sync"
	"sync/atomic"
	"time"
)

const defaultLogQueueSize = 256

// nonBlockingLogWriter keeps container-log backpressure off the notifier's
// single SSE ingest goroutine. One worker owns the potentially blocking
// destination write; callers enqueue a copy into a bounded channel and drop
// newest when it is full.
//
// Logging is diagnostic. Detector frames, dwell state, and alerts must continue
// even if containerd stops draining stderr.
type nonBlockingLogWriter struct {
	dst         io.Writer
	queue       chan []byte
	dropped     atomic.Uint64
	writeErrors atomic.Uint64
	done        chan struct{}
	closeOnce   sync.Once
	mu          sync.RWMutex
	closed      bool
}

func newNonBlockingLogWriter(dst io.Writer, queueSize int) *nonBlockingLogWriter {
	if queueSize < 1 {
		queueSize = 1
	}
	w := &nonBlockingLogWriter{
		dst:   dst,
		queue: make(chan []byte, queueSize),
		done:  make(chan struct{}),
	}
	go w.run()
	return w
}

func (w *nonBlockingLogWriter) Write(p []byte) (int, error) {
	entry := append([]byte(nil), p...)
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.closed {
		w.dropped.Add(1)
		return len(p), nil
	}
	select {
	case w.queue <- entry:
	default:
		w.dropped.Add(1)
	}
	// The caller must never inherit a stderr failure or block on its recovery.
	return len(p), nil
}

func (w *nonBlockingLogWriter) run() {
	defer close(w.done)
	for entry := range w.queue {
		if _, err := w.dst.Write(entry); err != nil {
			w.writeErrors.Add(1)
		}
	}
}

// Close stops accepting new entries and gives the worker up to timeout to
// drain. It returns false instead of inheriting a permanently blocked stderr
// write, preserving the notifier's bounded shutdown contract.
func (w *nonBlockingLogWriter) Close(timeout time.Duration) bool {
	w.closeOnce.Do(func() {
		w.mu.Lock()
		w.closed = true
		close(w.queue)
		w.mu.Unlock()
	})

	if timeout <= 0 {
		select {
		case <-w.done:
			return true
		default:
			return false
		}
	}

	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-w.done:
		return true
	case <-timer.C:
		return false
	}
}

func (w *nonBlockingLogWriter) droppedCount() uint64 {
	return w.dropped.Load()
}

func (w *nonBlockingLogWriter) writeErrorCount() uint64 {
	return w.writeErrors.Load()
}
