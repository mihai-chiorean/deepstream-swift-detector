package main

import (
	"bytes"
	"sync"
	"testing"
	"time"
)

type blockingLogDestination struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func (w *blockingLogDestination) Write(p []byte) (int, error) {
	w.once.Do(func() { close(w.started) })
	<-w.release
	return len(p), nil
}

func TestNonBlockingLogWriter_DropsInsteadOfBlockingIngest(t *testing.T) {
	dst := &blockingLogDestination{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
	writer := newNonBlockingLogWriter(dst, 1)

	_, _ = writer.Write([]byte("worker blocks on this entry"))
	select {
	case <-dst.started:
	case <-time.After(time.Second):
		t.Fatal("log worker did not reach blocking destination")
	}

	// Fill the sole buffered slot while the worker is blocked.
	_, _ = writer.Write([]byte("buffered"))

	returned := make(chan struct{})
	go func() {
		_, _ = writer.Write([]byte("must be dropped"))
		close(returned)
	}()

	select {
	case <-returned:
	case <-time.After(100 * time.Millisecond):
		t.Fatal("log write blocked behind the destination")
	}
	if got := writer.droppedCount(); got != 1 {
		t.Fatalf("dropped = %d, want 1", got)
	}
	close(dst.release)
	if !writer.Close(time.Second) {
		t.Fatal("writer did not close after destination was released")
	}
}

type failingLogDestination struct{}

func (failingLogDestination) Write([]byte) (int, error) {
	return 0, errTestLogWrite
}

type testLogWriteError struct{}

func (testLogWriteError) Error() string { return "write failed" }

var errTestLogWrite error = testLogWriteError{}

func TestNonBlockingLogWriter_CountsDestinationErrors(t *testing.T) {
	writer := newNonBlockingLogWriter(failingLogDestination{}, 1)
	_, _ = writer.Write([]byte("entry"))

	if !writer.Close(time.Second) {
		t.Fatal("writer did not drain failing destination")
	}
	if got := writer.writeErrorCount(); got != 1 {
		t.Fatalf("write errors = %d, want 1", got)
	}
}

func TestNonBlockingLogWriter_CloseDrainsHealthyDestination(t *testing.T) {
	var dst bytes.Buffer
	writer := newNonBlockingLogWriter(&dst, 2)
	_, _ = writer.Write([]byte("first\n"))
	_, _ = writer.Write([]byte("second\n"))

	if !writer.Close(time.Second) {
		t.Fatal("Close timed out with healthy destination")
	}
	if got, want := dst.String(), "first\nsecond\n"; got != want {
		t.Fatalf("destination = %q, want %q", got, want)
	}
}

func TestNonBlockingLogWriter_CloseTimesOutOnBlockedDestination(t *testing.T) {
	dst := &blockingLogDestination{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
	writer := newNonBlockingLogWriter(dst, 1)
	_, _ = writer.Write([]byte("blocked"))
	select {
	case <-dst.started:
	case <-time.After(time.Second):
		t.Fatal("log worker did not reach blocking destination")
	}

	if writer.Close(20 * time.Millisecond) {
		t.Fatal("Close succeeded while destination remained blocked")
	}
	close(dst.release)
	if !writer.Close(time.Second) {
		t.Fatal("writer did not close after destination was released")
	}
}
