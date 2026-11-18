// EWMA background subtraction and blob detection, as implemented in
// sev_motion_diff.c. DetectorTests does not link CGStreamer, so the algorithm
// is restated in Swift below; keep the two in step by hand.

import Testing
import DetectorCore

// MARK: - Algorithm restatement

private let W = 320
private let H = 180
private let PIXELS = W * H

// Tap (320×180) to source (1920×1080) scale.
private let SCALE_X: Float = 1920.0 / 320.0
private let SCALE_Y: Float = 1080.0 / 180.0

/// Swift restatement of the sev_motion_diff.c detector; one instance holds the
/// state the C code keeps in static arrays.
private final class EWMADetector {

    var mean: [Float]
    var fg: [Bool]
    var initialised: Bool = false

    let alpha: Float
    let threshold: Float
    let minArea: Int

    init(alpha: Float = 0.05, threshold: Float = 20, minArea: Int = 500) {
        self.alpha = alpha
        self.threshold = threshold
        self.minArea = minArea
        self.mean = [Float](repeating: 0, count: PIXELS)
        self.fg = [Bool](repeating: false, count: PIXELS)
    }

    /// Mirrors motion_new_sample(): returns the largest qualifying blob, if any.
    func feed(luma: [UInt8]) -> MotionEvent? {
        precondition(luma.count == PIXELS)

        if !initialised {
            for i in 0..<PIXELS { mean[i] = Float(luma[i]) }
            initialised = true
            return nil  // seed frame — no event
        }

        // EWMA update + foreground mask.
        let oneMinusAlpha = 1.0 - alpha
        for i in 0..<PIXELS {
            let cur = Float(luma[i])
            mean[i] = oneMinusAlpha * mean[i] + alpha * cur
            let diff = abs(cur - mean[i])
            fg[i] = diff > threshold
        }

        // Two-pass connected-component labelling (4-connectivity, union-find).
        var label = [Int](repeating: 0, count: PIXELS)
        var parent = [Int](repeating: 0, count: PIXELS)

        func find(_ i: Int) -> Int {
            var root = i
            while parent[root] != root { root = parent[root] }
            var j = i
            while parent[j] != root { let next = parent[j]; parent[j] = root; j = next }
            return root
        }

        func union(_ a: Int, _ b: Int) {
            let ra = find(a), rb = find(b)
            if ra != rb { parent[ra] = rb }
        }

        var nextLabel = 1
        for i in 0..<PIXELS { parent[i] = i }

        // Pass 1: provisional labels.
        for y in 0..<H {
            for x in 0..<W {
                let i = y * W + x
                guard fg[i] else { label[i] = 0; continue }

                let left  = (x > 0 && fg[i - 1])     ? label[i - 1]     : 0
                let above = (y > 0 && fg[i - W])      ? label[i - W]     : 0

                if left == 0 && above == 0 {
                    label[i] = nextLabel
                    nextLabel += 1
                } else if left != 0 && above == 0 {
                    label[i] = left
                } else if left == 0 && above != 0 {
                    label[i] = above
                } else {
                    union(left, above)
                    label[i] = find(left)
                }
            }
        }

        // Per-component stats (area, bbox, peak).
        struct CompStats {
            var area: Int = 0
            var minX: Int = W
            var minY: Int = H
            var maxX: Int = -1
            var maxY: Int = -1
            var peak: UInt8 = 0
        }

        var stats = [Int: CompStats]()

        // Pass 2: accumulate.
        for y in 0..<H {
            for x in 0..<W {
                let i = y * W + x
                guard fg[i] else { continue }
                let root = find(label[i])
                label[i] = root

                var s = stats[root] ?? CompStats()
                s.area += 1
                if x < s.minX { s.minX = x }
                if y < s.minY { s.minY = y }
                if x > s.maxX { s.maxX = x }
                if y > s.maxY { s.maxY = y }

                let diff = abs(Float(luma[i]) - mean[i])
                let d8 = UInt8(min(diff, 255))
                if d8 > s.peak { s.peak = d8 }

                stats[root] = s
            }
        }

        guard let (_, bestStats) = stats.max(by: { $0.value.area < $1.value.area }) else {
            return nil
        }

        // Scale tap area → source-frame area.
        let srcArea = Int(Float(bestStats.area) * SCALE_X * SCALE_Y)
        guard srcArea >= minArea else { return nil }

        return MotionEvent(
            t: 0,
            blobBbox: MotionEvent.BlobBbox(
                x: Float(bestStats.minX) * SCALE_X,
                y: Float(bestStats.minY) * SCALE_Y,
                w: Float(bestStats.maxX - bestStats.minX + 1) * SCALE_X,
                h: Float(bestStats.maxY - bestStats.minY + 1) * SCALE_Y
            ),
            areaPx: srcArea,
            peakIntensity: bestStats.peak
        )
    }
}

// MARK: - Helpers

private func uniformLuma(_ value: UInt8) -> [UInt8] {
    [UInt8](repeating: value, count: PIXELS)
}

/// Build a 320×180 luma frame with a rectangular patch at tap-space coords
/// set to `blobValue`; rest filled with `bgValue`.
private func patchLuma(
    bgValue: UInt8,
    blobValue: UInt8,
    blobX: Int, blobY: Int,
    blobW: Int, blobH: Int
) -> [UInt8] {
    var frame = [UInt8](repeating: bgValue, count: PIXELS)
    for y in blobY..<(blobY + blobH) {
        for x in blobX..<(blobX + blobW) {
            frame[y * W + x] = blobValue
        }
    }
    return frame
}

@Suite("EWMAMotionDiff")
struct EWMAUnitTests {

    @Test("All-background frame after warm-up emits no event")
    func allBackgroundNoEvent() {
        let det = EWMADetector(alpha: 0.5, threshold: 20, minArea: 500)

        let bg = uniformLuma(128)
        let seedResult = det.feed(luma: bg)
        #expect(seedResult == nil, "Seed frame must never emit an event")

        for _ in 0..<5 {
            let result = det.feed(luma: bg)
            #expect(result == nil, "Uniform luma should never exceed threshold after convergence")
        }
    }

    @Test("Single bright blob produces event with tight bbox")
    func singleBlobTightBbox() {
        let det = EWMADetector(alpha: 0.05, threshold: 20, minArea: 500)

        let bg = uniformLuma(80)
        for _ in 0..<30 {
            _ = det.feed(luma: bg)
        }

        // 40×30 tap px scales to 43,200 source px, far above minArea.
        let blobX = 10; let blobY = 5
        let blobW = 40; let blobH = 30
        let frame = patchLuma(bgValue: 80, blobValue: 180, blobX: blobX, blobY: blobY, blobW: blobW, blobH: blobH)

        var ev: MotionEvent? = nil
        // With alpha 0.05 the background lags, so the patch stays foreground.
        for _ in 0..<3 {
            ev = det.feed(luma: frame)
        }

        #expect(ev != nil, "Expected a MotionEvent for a large bright blob")

        if let ev {
            let expectedX = Float(blobX) * SCALE_X
            let expectedY = Float(blobY) * SCALE_Y
            let expectedW = Float(blobW) * SCALE_X
            let expectedH = Float(blobH) * SCALE_Y

            // One tap pixel of rounding slack.
            #expect(abs(ev.blobBbox.x - expectedX) <= SCALE_X + 1,
                    "bbox.x \(ev.blobBbox.x) should be near \(expectedX)")
            #expect(abs(ev.blobBbox.y - expectedY) <= SCALE_Y + 1,
                    "bbox.y \(ev.blobBbox.y) should be near \(expectedY)")
            #expect(abs(ev.blobBbox.w - expectedW) <= SCALE_X + 1,
                    "bbox.w \(ev.blobBbox.w) should be near \(expectedW)")
            #expect(abs(ev.blobBbox.h - expectedH) <= SCALE_Y + 1,
                    "bbox.h \(ev.blobBbox.h) should be near \(expectedH)")

            #expect(ev.areaPx >= 500, "area_px must be at least minArea")
            #expect(ev.peakIntensity > 0, "peak_intensity must be nonzero for a real blob")
        }
    }

    @Test("Blob below MOTION_MIN_BLOB_AREA emits no event")
    func tinyBlobNoEvent() {
        let det = EWMADetector(alpha: 0.05, threshold: 20, minArea: 500)

        let bg = uniformLuma(80)
        for _ in 0..<30 {
            _ = det.feed(luma: bg)
        }

        // 2×2 tap px scales to 144 source px, below minArea.
        let frame = patchLuma(bgValue: 80, blobValue: 220, blobX: 50, blobY: 50, blobW: 2, blobH: 2)
        var ev: MotionEvent? = nil
        for _ in 0..<3 {
            ev = det.feed(luma: frame)
        }
        #expect(ev == nil, "Blob below minArea must not emit a MotionEvent")
    }
}
