// File-format tests for the WSHM per-trigger capture file written by
// sev_shm_writer.c. DetectorTests does not link CGStreamer, so these tests
// drive a Swift mirror of the writer and parse its output; they pin the
// format contract, not the C implementation.

import Testing
import Foundation

#if canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

// MARK: - File format constants (mirrors sev_shm_writer.c)

private let WSHM_MAGIC: [UInt8] = [UInt8(ascii: "W"), UInt8(ascii: "S"),
                                    UInt8(ascii: "H"), UInt8(ascii: "M")]
private let WSHM_VERSION: UInt16 = 1
private let FRAME_FLAG_PREROLL: UInt32 = 0x01

// 40-byte packed header, little-endian:
//   0..3   magic[4]
//   4..5   version uint16
//   6..7   reserved uint16
//   8..23  trigger_uuid[16]
//   24..25 width uint16
//   26..27 height uint16
//   28..31 format_fourcc uint32
//   32..35 frame_count uint32
//   36..39 reserved2 uint32
private let HEADER_SIZE = 40
private let FRAME_RECORD_HEADER_SIZE = 16  // 8 + 4 + 4

// MARK: - Pure-Swift writer for format validation

/// Swift mirror of sev_shm_writer.c that produces the same file layout.
private final class SwiftShmWriter {

    let width: Int
    let height: Int
    let frameBytes: Int
    let ringbufCapacity: Int
    let sampleIntervalNs: UInt64

    private var ring: [(rgb: [UInt8], tsNs: UInt64)] = []

    private var captureFrames: [(tsNs: UInt64, rgb: [UInt8], preroll: Bool)] = []
    private var capturing: Bool = false
    private var lastWrittenNs: UInt64 = 0

    init(width: Int, height: Int, ringbufCapacity: Int, sampleFPS: Int) {
        self.width = width
        self.height = height
        self.frameBytes = width * height * 3
        self.ringbufCapacity = ringbufCapacity
        self.sampleIntervalNs = UInt64(1_000_000_000 / sampleFPS)
        self.ring.reserveCapacity(ringbufCapacity)
    }

    func pushFrame(rgb: [UInt8], tsNs: UInt64) {
        if ring.count >= ringbufCapacity {
            ring.removeFirst()
        }
        ring.append((rgb: rgb, tsNs: tsNs))

        if capturing {
            let shouldWrite: Bool
            if lastWrittenNs == 0 {
                shouldWrite = true
            } else {
                let elapsed = tsNs > lastWrittenNs ? tsNs - lastWrittenNs : 0
                shouldWrite = elapsed >= sampleIntervalNs
            }
            if shouldWrite {
                captureFrames.append((tsNs: tsNs, rgb: rgb, preroll: false))
                lastWrittenNs = tsNs
            }
        }
    }

    func startCapture(startNs: UInt64) {
        capturing = true
        lastWrittenNs = 0

        let preroll = ring.filter { $0.tsNs >= startNs }.sorted { $0.tsNs < $1.tsNs }
        captureFrames = preroll.map { (tsNs: $0.tsNs, rgb: $0.rgb, preroll: true) }
    }

    /// Write the file to `path` and return the frame count.
    func finalize(to path: String, uuidBytes: [UInt8]) -> Int {
        let fd = Glibc.open(path, O_WRONLY | O_CREAT | O_TRUNC, mode_t(0o644))
        guard fd >= 0 else { return -1 }
        defer { Glibc.close(fd) }

        var header = [UInt8](repeating: 0, count: HEADER_SIZE)
        header[0] = WSHM_MAGIC[0]; header[1] = WSHM_MAGIC[1]
        header[2] = WSHM_MAGIC[2]; header[3] = WSHM_MAGIC[3]
        let ver = WSHM_VERSION
        header[4] = UInt8(ver & 0xFF); header[5] = UInt8(ver >> 8)
        for i in 0..<16 {
            header[8 + i] = i < uuidBytes.count ? uuidBytes[i] : 0
        }
        let w = UInt16(width)
        header[24] = UInt8(w & 0xFF); header[25] = UInt8(w >> 8)
        let h = UInt16(height)
        header[26] = UInt8(h & 0xFF); header[27] = UInt8(h >> 8)
        // format_fourcc = 'RGB ' = 0x20424752 little-endian
        header[28] = 0x52; header[29] = 0x47; header[30] = 0x42; header[31] = 0x20
        let frameCount = UInt32(captureFrames.count)
        header[32] = UInt8(frameCount & 0xFF)
        header[33] = UInt8((frameCount >> 8) & 0xFF)
        header[34] = UInt8((frameCount >> 16) & 0xFF)
        header[35] = UInt8((frameCount >> 24) & 0xFF)

        _ = header.withUnsafeBytes { Glibc.write(fd, $0.baseAddress, HEADER_SIZE) }

        for frame in captureFrames {
            var recHeader = [UInt8](repeating: 0, count: FRAME_RECORD_HEADER_SIZE)
            // Record header: capture_ns_wall u64, payload_bytes u32, flags u32.
            var ts = frame.tsNs
            for i in 0..<8 { recHeader[i] = UInt8(ts & 0xFF); ts >>= 8 }
            var pb = UInt32(frameBytes)
            for i in 0..<4 { recHeader[8 + i] = UInt8(pb & 0xFF); pb >>= 8 }
            var flags: UInt32 = frame.preroll ? FRAME_FLAG_PREROLL : 0
            for i in 0..<4 { recHeader[12 + i] = UInt8(flags & 0xFF); flags >>= 8 }

            _ = recHeader.withUnsafeBytes { Glibc.write(fd, $0.baseAddress, FRAME_RECORD_HEADER_SIZE) }
            _ = frame.rgb.withUnsafeBytes { Glibc.write(fd, $0.baseAddress, frameBytes) }
        }

        capturing = false
        return captureFrames.count
    }
}

// MARK: - File parser

private struct ParsedFrame {
    let tsNs: UInt64
    let payloadBytes: UInt32
    let flags: UInt32
}

private struct ParsedFile {
    let magic: [UInt8]       // 4 bytes
    let version: UInt16
    let width: UInt16
    let height: UInt16
    let fourcc: UInt32
    let frameCount: UInt32
    let frames: [ParsedFrame]
}

private func parseFile(_ path: String, expectedFrameBytes: Int) -> ParsedFile? {
    let fd = Glibc.open(path, O_RDONLY, 0)
    guard fd >= 0 else { return nil }
    defer { Glibc.close(fd) }

    var header = [UInt8](repeating: 0, count: HEADER_SIZE)
    let n = header.withUnsafeMutableBytes { Glibc.read(fd, $0.baseAddress, HEADER_SIZE) }
    guard n == HEADER_SIZE else { return nil }

    let magic = Array(header[0..<4])
    let version = UInt16(header[4]) | (UInt16(header[5]) << 8)
    let width   = UInt16(header[24]) | (UInt16(header[25]) << 8)
    let height  = UInt16(header[26]) | (UInt16(header[27]) << 8)
    let fourcc  = UInt32(header[28]) | (UInt32(header[29]) << 8) |
                  (UInt32(header[30]) << 16) | (UInt32(header[31]) << 24)
    let frameCount = UInt32(header[32]) | (UInt32(header[33]) << 8) |
                     (UInt32(header[34]) << 16) | (UInt32(header[35]) << 24)

    var frames: [ParsedFrame] = []
    for _ in 0..<frameCount {
        var recHeader = [UInt8](repeating: 0, count: FRAME_RECORD_HEADER_SIZE)
        let rn = recHeader.withUnsafeMutableBytes { Glibc.read(fd, $0.baseAddress, FRAME_RECORD_HEADER_SIZE) }
        guard rn == FRAME_RECORD_HEADER_SIZE else { break }

        let tsNs = UInt64(recHeader[0]) | (UInt64(recHeader[1]) << 8) |
                   (UInt64(recHeader[2]) << 16) | (UInt64(recHeader[3]) << 24) |
                   (UInt64(recHeader[4]) << 32) | (UInt64(recHeader[5]) << 40) |
                   (UInt64(recHeader[6]) << 48) | (UInt64(recHeader[7]) << 56)
        let payloadBytes = UInt32(recHeader[8]) | (UInt32(recHeader[9]) << 8) |
                           (UInt32(recHeader[10]) << 16) | (UInt32(recHeader[11]) << 24)
        let flags = UInt32(recHeader[12]) | (UInt32(recHeader[13]) << 8) |
                    (UInt32(recHeader[14]) << 16) | (UInt32(recHeader[15]) << 24)

        let skipBytes = Int(payloadBytes)
        if skipBytes > 0 {
            let skipResult = lseek(fd, off_t(skipBytes), SEEK_CUR)
            guard skipResult >= 0 else { break }
        }

        frames.append(ParsedFrame(tsNs: tsNs, payloadBytes: payloadBytes, flags: flags))
    }

    return ParsedFile(magic: magic, version: version, width: width, height: height,
                      fourcc: fourcc, frameCount: frameCount, frames: frames)
}

// MARK: - NV12→RGB conversion (mirrors sev_shm_writer.c:nv12_to_rgb)
//
// BT.601 limited-range formula:
//   Y' = (Y - 16) * 298
//   R  = clamp((Y' + 409*(V-128) + 128) >> 8, 0, 255)
//   G  = clamp((Y' - 100*(U-128) - 208*(V-128) + 128) >> 8, 0, 255)
//   B  = clamp((Y' + 516*(U-128) + 128) >> 8, 0, 255)
private func swiftNV12toRGB(
    yPlane: [UInt8],
    uvPlane: [UInt8],
    yStride: Int,
    uvStride: Int,
    width: Int,
    height: Int
) -> [UInt8] {
    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    for row in 0..<height {
        for col in 0..<width {
            let yIdx  = row * yStride + col
            let uvIdx = (row / 2) * uvStride + (col / 2) * 2
            let Y = Int(yPlane[yIdx])
            let U = Int(uvPlane[uvIdx])
            let V = Int(uvPlane[uvIdx + 1])
            let Yp = (Y - 16) * 298
            let R  = max(0, min(255, (Yp + 409 * (V - 128) + 128) >> 8))
            let G  = max(0, min(255, (Yp - 100 * (U - 128) - 208 * (V - 128) + 128) >> 8))
            let B  = max(0, min(255, (Yp + 516 * (U - 128) + 128) >> 8))
            let rgbIdx = (row * width + col) * 3
            rgb[rgbIdx + 0] = UInt8(R)
            rgb[rgbIdx + 1] = UInt8(G)
            rgb[rgbIdx + 2] = UInt8(B)
        }
    }
    return rgb
}

// MARK: - Tests

@Suite("ShmWriter file format tests")
struct ShmWriterTests {

    // Tiny frames; the format does not depend on resolution.
    static let W = 4
    static let H = 2
    static let frameBytes = W * H * 3  // 24

    private func makeFrame(_ value: UInt8) -> [UInt8] {
        [UInt8](repeating: value, count: Self.frameBytes)
    }

    // 100 frames into a 75-frame ring, capture from frame 50, 25 more frames.
    @Test func shmWriterPrerollAndSampling() throws {
        let tmpDir = "/tmp/shm_writer_test_\(Int.random(in: 0..<1_000_000))"
        _ = mkdir(tmpDir, 0o755)
        defer { _ = rmdir(tmpDir) }

        let fps: UInt64 = 25                           // source frame rate (synthetic)
        let frameIntervalNs: UInt64 = 1_000_000_000 / fps  // 40 ms
        let sampleFPS = 5
        let capacity = 75
        let writer = SwiftShmWriter(
            width: Self.W, height: Self.H,
            ringbufCapacity: capacity,
            sampleFPS: sampleFPS
        )

        let baseNs: UInt64 = 1_000_000_000
        var frame50Ns: UInt64 = 0
        for i in 0..<100 {
            let tsNs = baseNs + UInt64(i) * frameIntervalNs
            writer.pushFrame(rgb: makeFrame(UInt8(i & 0xFF)), tsNs: tsNs)
            if i == 50 { frame50Ns = tsNs }
        }

        writer.startCapture(startNs: frame50Ns)

        for i in 0..<25 {
            let tsNs = baseNs + UInt64(100 + i) * frameIntervalNs
            writer.pushFrame(rgb: makeFrame(UInt8((100 + i) & 0xFF)), tsNs: tsNs)
        }

        let filePath = "\(tmpDir)/sev-frames-test.bin"
        let uuidBytes: [UInt8] = Array(0..<16)
        let frameCount = writer.finalize(to: filePath, uuidBytes: uuidBytes)
        defer { _ = unlink(filePath) }

        let parsed = try #require(parseFile(filePath, expectedFrameBytes: Self.frameBytes))

        #expect(parsed.magic == WSHM_MAGIC, "magic mismatch")
        #expect(parsed.version == WSHM_VERSION, "version mismatch")
        #expect(parsed.width == UInt16(Self.W), "width mismatch")
        #expect(parsed.height == UInt16(Self.H), "height mismatch")
        #expect(parsed.fourcc == 0x20424752, "fourcc mismatch: \(String(parsed.fourcc, radix: 16))")

        #expect(Int(parsed.frameCount) == frameCount, "frame_count in header != returned count")
        #expect(frameCount > 0, "no frames written")

        // The ring holds frames 25..99; those at or after frame 50 are preroll.
        let expectedPreroll = 50  // frames 50..99 (index 50 inclusive)
        let prerollFrames = parsed.frames.filter { ($0.flags & FRAME_FLAG_PREROLL) != 0 }
        #expect(prerollFrames.count == expectedPreroll,
                "expected \(expectedPreroll) preroll frames, got \(prerollFrames.count)")

        // 25 fps input sampled at 5 fps: one live frame per five inputs.
        let liveFrames = parsed.frames.filter { ($0.flags & FRAME_FLAG_PREROLL) == 0 }
        let expectedLive = 25 / (Int(fps) / sampleFPS)  // 25 / 5 = 5
        #expect(liveFrames.count == expectedLive,
                "expected \(expectedLive) live frames, got \(liveFrames.count)")

        var lastTs: UInt64 = 0
        for frame in parsed.frames {
            #expect(frame.tsNs >= lastTs,
                    "timestamp not monotonic: \(frame.tsNs) < \(lastTs)")
            lastTs = frame.tsNs
        }

        for (i, frame) in parsed.frames.enumerated() {
            #expect(Int(frame.payloadBytes) == Self.frameBytes,
                    "frame \(i): payload_bytes \(frame.payloadBytes) != \(Self.frameBytes)")
        }
    }

    // Empty ring at trigger time: live frames only.
    @Test func shmWriterNoPreroll() throws {
        let tmpDir = "/tmp/shm_writer_no_preroll_\(Int.random(in: 0..<1_000_000))"
        _ = mkdir(tmpDir, 0o755)
        defer { _ = rmdir(tmpDir) }

        let writer = SwiftShmWriter(
            width: Self.W, height: Self.H,
            ringbufCapacity: 75,
            sampleFPS: 5
        )

        let startNs: UInt64 = 2_000_000_000
        writer.startCapture(startNs: startNs)

        for i in 0..<5 {
            let tsNs = startNs + UInt64(i) * 200_000_000  // 200 ms apart = 5 fps
            writer.pushFrame(rgb: makeFrame(UInt8(i)), tsNs: tsNs)
        }

        let filePath = "\(tmpDir)/sev-frames-nopreroll.bin"
        let frameCount = writer.finalize(to: filePath, uuidBytes: [UInt8](repeating: 0, count: 16))
        defer { _ = unlink(filePath) }

        let parsed = try #require(parseFile(filePath, expectedFrameBytes: Self.frameBytes))

        let prerollFrames = parsed.frames.filter { ($0.flags & FRAME_FLAG_PREROLL) != 0 }
        #expect(prerollFrames.count == 0, "expected 0 preroll, got \(prerollFrames.count)")

        // Frames 200 ms apart meet the 200 ms sample interval exactly.
        #expect(Int(parsed.frameCount) == frameCount)
        #expect(frameCount == 5, "expected 5 live frames, got \(frameCount)")
    }

    @Test func shmHeaderSizeIs36Bytes() throws {
        let tmpDir = "/tmp/shm_writer_headersize_\(Int.random(in: 0..<1_000_000))"
        _ = mkdir(tmpDir, 0o755)
        defer { _ = rmdir(tmpDir) }

        let writer = SwiftShmWriter(width: Self.W, height: Self.H,
                                     ringbufCapacity: 4, sampleFPS: 5)
        writer.startCapture(startNs: 0)

        let filePath = "\(tmpDir)/sev-frames-size.bin"
        _ = writer.finalize(to: filePath, uuidBytes: [UInt8](repeating: 0xAB, count: 16))
        defer { _ = unlink(filePath) }

        let attrs = try FileManager.default.attributesOfItem(atPath: filePath)
        let fileSize = attrs[.size] as? Int ?? -1
        // An empty capture is the header alone.
        #expect(fileSize == 40, "expected 40-byte header, got \(fileSize)")
    }

    @Test func shmWriterSingleFrame() throws {
        let tmpDir = "/tmp/shm_writer_single_\(Int.random(in: 0..<1_000_000))"
        _ = mkdir(tmpDir, 0o755)
        defer { _ = rmdir(tmpDir) }

        let writer = SwiftShmWriter(width: Self.W, height: Self.H,
                                     ringbufCapacity: 10, sampleFPS: 5)
        let tsNs: UInt64 = 5_000_000_000
        writer.pushFrame(rgb: makeFrame(0xAA), tsNs: tsNs)
        writer.startCapture(startNs: tsNs)  // Preroll: just this one frame.

        let filePath = "\(tmpDir)/sev-frames-single.bin"
        let count = writer.finalize(to: filePath, uuidBytes: [UInt8](repeating: 0, count: 16))
        defer { _ = unlink(filePath) }

        #expect(count == 1, "expected 1 frame, got \(count)")
        let parsed = try #require(parseFile(filePath, expectedFrameBytes: Self.frameBytes))
        #expect(parsed.frameCount == 1)
        #expect((parsed.frames[0].flags & FRAME_FLAG_PREROLL) != 0, "should be preroll")
        #expect(parsed.frames[0].tsNs == tsNs)
        #expect(Int(parsed.frames[0].payloadBytes) == Self.frameBytes)
    }

    // Checks the BT.601 formula as mirrored above; it does not exercise the C code.
    @Test func nv12ToRGBConversion() {
        let tolerance = 4

        // RGB of pixel (0,0) in a uniform 2×2 NV12 frame.
        func pixelRGB(y: UInt8, u: UInt8, v: UInt8) -> (Int, Int, Int) {
            let w = 2; let h = 2
            let yPlane  = [UInt8](repeating: y, count: w * h)
            // One interleaved U,V pair per 2×2 block.
            let uvPlane: [UInt8] = [u, v]
            let rgb = swiftNV12toRGB(
                yPlane: yPlane, uvPlane: uvPlane,
                yStride: w, uvStride: w, width: w, height: h
            )
            return (Int(rgb[0]), Int(rgb[1]), Int(rgb[2]))
        }

        let (wr, wg, wb) = pixelRGB(y: 235, u: 128, v: 128)
        #expect(abs(wr - 255) <= tolerance, "white R: \(wr)")
        #expect(abs(wg - 255) <= tolerance, "white G: \(wg)")
        #expect(abs(wb - 255) <= tolerance, "white B: \(wb)")

        let (kr, kg, kb) = pixelRGB(y: 16, u: 128, v: 128)
        #expect(abs(kr - 0) <= tolerance, "black R: \(kr)")
        #expect(abs(kg - 0) <= tolerance, "black G: \(kg)")
        #expect(abs(kb - 0) <= tolerance, "black B: \(kb)")

        let (rr, rg, rb) = pixelRGB(y: 81, u: 90, v: 240)
        #expect(abs(rr - 255) <= tolerance, "red R: \(rr)")
        #expect(abs(rg -   0) <= tolerance, "red G: \(rg)")
        #expect(abs(rb -   0) <= tolerance, "red B: \(rb)")

        // Neighbours in one 2×2 block share chroma but keep their own luma.
        let cw = 4; let ch = 2
        var yPlane = [UInt8](repeating: 0, count: cw * ch)
        for row in 0..<ch {
            for col in 0..<cw {
                yPlane[row * cw + col] = (row + col) % 2 == 0 ? 235 : 16
            }
        }
        let uvPlane = [UInt8](repeating: 128, count: (cw / 2) * (ch / 2) * 2)
        let rgb = swiftNV12toRGB(
            yPlane: yPlane, uvPlane: uvPlane,
            yStride: cw, uvStride: cw / 2 * 2, width: cw, height: ch
        )
        let r00 = Int(rgb[0]); let g00 = Int(rgb[1]); let b00 = Int(rgb[2])
        let r10 = Int(rgb[3]); let g10 = Int(rgb[4]); let b10 = Int(rgb[5])
        #expect(r00 > 200, "checkerboard bright R: \(r00)")
        #expect(r10 < 50,  "checkerboard dark R: \(r10)")
        #expect(g00 > 200, "checkerboard bright G: \(g00)")
        #expect(g10 < 50,  "checkerboard dark G: \(g10)")
        #expect(b00 > 200, "checkerboard bright B: \(b00)")
        #expect(b10 < 50,  "checkerboard dark B: \(b10)")
    }
}
