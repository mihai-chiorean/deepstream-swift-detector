package dwellfsm

import (
	"context"
	"log/slog"
	"reflect"
	"runtime"
	"runtime/debug"
)

// SafeGo starts fn in a new goroutine with panic recovery. If fn panics,
// the panic is logged with the stack trace and the goroutine exits cleanly.
// The process is not crashed. The caller is responsible for detecting the
// goroutine's exit (e.g., via a done channel) and respawning if necessary.
//
// name is a human-readable label for logging (e.g., "shard-3-worker").
// logger may be nil; if so, panics are silently swallowed.
func SafeGo(name string, logger *slog.Logger, fn func()) {
	go func() {
		defer func() {
			if r := recover(); r != nil {
				safeLogError(
					logger, "panic recovered in goroutine",
					"goroutine", name,
					"panic", safePanicMessage(r),
					"stack", string(debug.Stack()),
				)
			}
		}()
		fn()
	}()
}

// recoverPanic is a deferred function that recovers a panic, logs it, and
// calls onRecover(recoveredValue). Use inside long-running goroutines where
// the caller needs to take action after a panic (e.g., increment a counter,
// notify a supervision channel).
//
// Usage:
//
//	defer recoverPanic("my-goroutine", logger, func(r any) { restartsTotal++ })
func recoverPanic(name string, logger *slog.Logger, onRecover func(r any)) {
	if r := recover(); r != nil {
		stack := debug.Stack()
		// Correctness/supervision bookkeeping must happen before best-effort
		// logging: a custom slog.Handler is user code and may itself panic.
		// Contain callback panics as well so recovery never creates a second
		// escaping panic.
		if onRecover != nil {
			func() {
				defer func() { _ = recover() }()
				onRecover(r)
			}()
		}
		safeLogError(
			logger, "panic recovered",
			"goroutine", name,
			"panic", safePanicMessage(r),
			"stack", string(stack),
		)
	}
}

// safeLogError treats logging as best-effort user code. slog.Handler methods
// are allowed to be custom implementations; a panic there must not defeat the
// recovery boundary that is trying to report an earlier panic.
func safeLogError(logger *slog.Logger, msg string, args ...any) {
	if logger == nil {
		return
	}
	defer func() { _ = recover() }()
	logger.Error(msg, args...)
}

func safeLogDebug(logger *slog.Logger, msg string, args ...any) {
	if logger == nil {
		return
	}
	defer func() { _ = recover() }()
	logger.Debug(msg, args...)
}

// safeLogWarn is safeLogError at warning level: restore rejection and
// quarantine reporting runs after authoritative bookkeeping, so a panicking
// custom handler must not be able to unwind the shard worker.
func safeLogWarn(logger *slog.Logger, msg string, args ...any) {
	if logger == nil {
		return
	}
	defer func() { _ = recover() }()
	logger.Warn(msg, args...)
}

// WithPanicRecovery wraps a Sink to catch any panic from inner.Emit and
// convert it into an error. This prevents a misbehaving sink from crashing
// the process.
func WithPanicRecovery(inner Sink) Sink {
	return SinkFunc(func(ctx context.Context, e Event) (retErr error) {
		defer func() {
			if r := recover(); r != nil {
				retErr = panicErr{value: r, stack: debug.Stack()}
			}
		}()
		return inner.Emit(ctx, e)
	})
}

// panicErr is the error type returned when withPanicRecovery catches a panic.
type panicErr struct {
	value any
	stack []byte
}

func (p panicErr) Error() string {
	return "dwellfsm: sink panic: " + asString(p.value)
}

func asString(v any) string {
	switch s := v.(type) {
	case string:
		return s
	case error:
		return s.Error()
	default:
		return "unknown panic value"
	}
}

// panicMessageCap bounds every rendered panic/error message retained or
// logged by a recovery boundary (matches the ADR 0011 bounded-diagnostic
// posture: 256-byte copied prefixes).
const panicMessageCap = 256

// boundPanicMessage truncates a message to panicMessageCap bytes.
func boundPanicMessage(msg string) string {
	if len(msg) <= panicMessageCap {
		return msg
	}
	return msg[:panicMessageCap] + "… (truncated)"
}

// safePanicMessage renders a recovered panic value into a bounded string
// without invoking arbitrary user code: only plain strings and Go-runtime
// errors (nil dereference, index bounds — library-owned, bounded) are
// rendered; every other value gets a fixed placeholder, because calling an
// arbitrary value's Error()/String()/Format could panic, block, or return
// unbounded data from inside the deferred recover — escaping the
// classifying boundary with no terminal-class accounting, or retaining
// unbounded text (ADR 0011 §5 exactly-once classification plus the
// Appendix C rule against formatting arbitrary component errors; codex
// slice-5 rounds 2 and 5). The nested recover is defense in depth.
func safePanicMessage(rv any) (msg string) {
	defer func() {
		if recover() != nil {
			msg = "panic value withheld (formatter panicked)"
		}
	}()
	switch v := rv.(type) {
	case string:
		return boundPanicMessage(v)
	case runtime.Error:
		// runtime.Error is an exported interface a hostile type can
		// implement with a blocking Error(); render only values whose
		// concrete type actually lives in package runtime (reflection on
		// the type calls no user code) — codex slice-5 round-6 P0.
		if isGoRuntimeValue(rv) {
			return boundPanicMessage(v.Error())
		}
		return "panic value withheld (arbitrary type)"
	default:
		return "panic value withheld (arbitrary type)"
	}
}

// isGoRuntimeValue reports whether rv's concrete type is declared in the Go
// runtime package itself (e.g. nil-dereference and bounds errors).
func isGoRuntimeValue(rv any) bool {
	t := reflect.TypeOf(rv)
	if t == nil {
		return false
	}
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	return t.PkgPath() == "runtime"
}

// safeErrorText renders a retained error defensively: bounded and
// recover-guarded. It exists for the legacy snapshot-persistence surface,
// where retaining and reporting the store's Save cause through Drain's
// ErrSnapshotPersistence join is the shipped contract (AGENTS invariant
// 13) — the guard only keeps a hostile Error() from panicking Drain or
// retaining unbounded text.
func safeErrorText(err error) (msg string) {
	defer func() {
		if recover() != nil {
			msg = "error text withheld (formatter panicked)"
		}
	}()
	return boundPanicMessage(err.Error())
}
