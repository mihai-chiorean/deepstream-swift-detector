// CUDAWatchdogTests.swift
// Unit tests for CUDAWatchdog — Change 1 of the CUDA-700 mitigation.
//
// Tests verify:
//   1. isCUDAFatal returns the matched signal for known CUDA-700 strings.
//   2. isCUDAFatal returns nil for routine GStreamer disconnect/EOS messages.
//   3. check() calls onCUDAFatal exactly once on a match.
//   4. check() does not call onCUDAFatal for routine messages.

import Testing
import Logging
import DetectorCore

@Suite("CUDAWatchdog")
struct CUDAWatchdogTests {

    // MARK: - isCUDAFatal matcher

    @Test("matches cudaErrorIllegalAddress")
    func matchesCudaErrorIllegalAddress() {
        let msg = "nvbufsurftransform_copy.cpp:438 => cudaErrorIllegalAddress while converting buffer"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == "cudaErrorIllegalAddress")
    }

    @Test("matches error: 700 (lower-case CUDA numeric)")
    func matchesErrorColon700() {
        let msg = "Failed to make stream wait on event, error: 700 at line 84"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == "error: 700")
    }

    @Test("matches err_no:700 (TRT/Myelin format)")
    func matchesErrNo700() {
        let msg = "Failed to make stream wait on event, cuda err_no:700"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == "err_no:700")
    }

    @Test("matches Cuda Driver illegal memory access wording")
    func matchesCudaDriverIllegalMemory() {
        let msg = "IExecutionContext::enqueueV3: Cuda Driver (an illegal memory access was encountered)"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == "Cuda Driver (an illegal memory access")
    }

    @Test("does not match 404 Not Found")
    func noMatchFor404() {
        let msg = "rtspsrc: 404 Not Found (session)"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == nil)
    }

    @Test("does not match EOS message")
    func noMatchForEOS() {
        let msg = "End of stream reached"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == nil)
    }

    @Test("does not match connection refused")
    func noMatchForConnectionRefused() {
        let msg = "GStreamer: Could not connect to server, connection refused"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == nil)
    }

    @Test("does not match MyelinGraphContext Error 700 (downstream symptom)")
    func noMatchForMyelinError700() {
        // Myelin stream-destroy 700 is the *downstream* symptom; we intentionally
        // do not match it here — we want to catch the root-cause allocation failure,
        // not the cascade.  This confirms the matcher is tight.
        let msg = "MyelinGraphContext::84 Error 700 destroying stream"
        #expect(CUDAWatchdog.isCUDAFatal(msg) == nil)
    }

    @Test("does not match empty string")
    func noMatchForEmpty() {
        #expect(CUDAWatchdog.isCUDAFatal("") == nil)
    }

    // MARK: - check() exit injection

    @Test("check() calls onCUDAFatal exactly once on CUDA-700 message")
    func checkCallsExitOnMatch() {
        var callCount = 0
        let logger = Logger(label: "test")
        CUDAWatchdog.check(
            message: "cudaMemset2DAsync failed with error cudaErrorIllegalAddress",
            source: "test-inference",
            logger: logger,
            onCUDAFatal: { callCount += 1 }
        )
        #expect(callCount == 1)
    }

    @Test("check() does not call onCUDAFatal for routine disconnect message")
    func checkDoesNotCallExitForRoutineMessage() {
        var callCount = 0
        let logger = Logger(label: "test")
        CUDAWatchdog.check(
            message: "rtspsrc: 404 Not Found — will reconnect",
            source: "test-inference",
            logger: logger,
            onCUDAFatal: { callCount += 1 }
        )
        #expect(callCount == 0)
    }

    @Test("check() does not call onCUDAFatal for EOS")
    func checkDoesNotCallExitForEOS() {
        var callCount = 0
        let logger = Logger(label: "test")
        CUDAWatchdog.check(
            message: "End of stream reached",
            source: "test-motion-diff",
            logger: logger,
            onCUDAFatal: { callCount += 1 }
        )
        #expect(callCount == 0)
    }

    @Test("check() picks up err_no:700 format and calls exit")
    func checkPicksUpErrNo700() {
        var called = false
        let logger = Logger(label: "test")
        CUDAWatchdog.check(
            message: "cuda err_no:700 during TRT engine teardown",
            source: "test",
            logger: logger,
            onCUDAFatal: { called = true }
        )
        #expect(called)
    }
}
