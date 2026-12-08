//
//  RoFormerTests.swift
//  VocalIsolationTests
//
//  Created by David Sherlock on 2026.
//
//  The BS-RoFormer port against upstream: the spectrogram layout and the
//  masked inverse on fixtures in the repo, then — with STEMS_ROFORMER_REFS
//  (four stems) or STEMS_ROFORMER_SW_REFS (six) pointing at a folder written
//  by Tools/reference_roformer.py and the asset installed — every chunk
//  through the model and whole clips end to end.
//

import Foundation
import Testing
@testable import VocalIsolation

private func fixture(_ name: String, _ ext: String) throws -> [Float] {
    let url = try #require(Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "RoFormer"))
    return try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

private func floats(at path: String) throws -> [Float] {
    try Data(contentsOf: URL(fileURLWithPath: path)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

/// 10·log10(Σs² / Σ(s − ŝ)²), the whole-signal SDR.
private func sdr(_ reference: [Float], _ got: [Float]) -> Double {
    var num = 0.0, den = 0.0
    for i in reference.indices { let r = Double(reference[i]); num += r * r; let d = r - Double(got[i]); den += d * d }
    return den == 0 ? .infinity : 10 * log10(num / den)
}

private func psnr(_ reference: [Float], _ got: [Float]) -> Double {
    precondition(reference.count == got.count)
    var err = 0.0, lo = Double.infinity, hi = -Double.infinity
    for i in reference.indices {
        let d = Double(reference[i]) - Double(got[i]); err += d * d
        lo = min(lo, Double(reference[i])); hi = max(hi, Double(reference[i]))
    }
    let rms = (err / Double(reference.count)).squareRoot()
    return rms == 0 ? .infinity : 20 * log10((hi - lo) / rms)
}

/// The reference harness's folder for a configuration (`Tools/reference_roformer.py`):
/// `$STEMS_ROFORMER_REFS` for the four-stem model, `$STEMS_ROFORMER_SW_REFS` for SW.
private func referenceFolder(_ c: RoFormerSeparator.Configuration) -> String? {
    ProcessInfo.processInfo.environment[c == .sixStem ? "STEMS_ROFORMER_SW_REFS" : "STEMS_ROFORMER_REFS"]
}

private func installedAsset(_ c: RoFormerSeparator.Configuration) -> URL? {
    let url = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("stems").appendingPathComponent(c.assetName)
    return FileManager.default.fileExists(atPath: url.path) ? url : nil
}

/// Clip folders in a reference folder, sorted.
private func clips(in refs: String) -> [String] {
    ((try? FileManager.default.contentsOfDirectory(atPath: refs)) ?? []).filter {
        FileManager.default.fileExists(atPath: "\(refs)/\($0)/audio_44k.wav")
    }.sorted()
}

struct RoFormerTests {

    // MARK: - No model needed

    @Test func spectrogramLayoutMatchesUpstream() throws {
        let input = try fixture("short_in", "f32")                 // [2][44100]
        let reference = try fixture("short_x", "f32")              // [101][4100]
        let stft = try #require(RoFormerSTFT(hop: 441))
        let n = input.count / 2
        let (x, frames) = stft.spectrogram([Array(input[0..<n]), Array(input[n..<(2 * n)])])
        #expect(frames == 101)
        #expect(x.count == reference.count)
        let db = psnr(reference, x)
        print("ROFORMER spectrogram PSNR \(db) dB")
        #expect(db > 90)
    }

    @Test func maskedInverseMatchesUpstream() throws {
        let input = try fixture("short_in", "f32")
        let mask = try fixture("mask", "f32")                      // [101][4100], one stem
        let reference = try fixture("masked_out", "f32")           // [2][44100]
        let stft = try #require(RoFormerSTFT(hop: 441))
        let n = input.count / 2
        let (x, frames) = stft.spectrogram([Array(input[0..<n]), Array(input[n..<(2 * n)])])
        let out = stft.inverse(spectrogram: x, mask: mask, frames: frames, length: n)
        let db = psnr(reference, out[0] + out[1])
        print("ROFORMER masked inverse PSNR \(db) dB")
        #expect(db > 90)
    }

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem])
    func fadeWindowIsUpstreams(_ c: RoFormerSeparator.Configuration) {
        let w = RoFormerSeparator.fadeWindow(chunk: c.chunk, fade: c.fade)
        #expect(w.count == c.chunk)
        #expect(w[0] == 0); #expect(w[c.fade - 1] == 1); #expect(w[c.chunk / 2] == 1)
        #expect(w[c.chunk - c.fade] == 1); #expect(w[c.chunk - 1] == 0)
    }

    /// The YAML values each asset was exported at: a wrong hop or chunk is a silent shape mismatch.
    @Test func configurationsMatchTheirYAML() {
        let four = RoFormerSeparator.Configuration.fourStem
        #expect(four.step == 242_550 && four.border == 242_550 && four.fade == 48_510 && four.frames == 1101 && four.batchSize == 2)
        let six = RoFormerSeparator.Configuration.sixStem
        #expect(six.step == 294_400 && six.border == 294_400 && six.fade == 58_880 && six.frames == 1151 && six.batchSize == 1)
        #expect(six.sources == ["bass", "drums", "other", "vocals", "guitar", "piano"])
        #expect(RoFormerSeparator.sources == four.sources && RoFormerSeparator.assetName == four.assetName)
    }

    /// hop 512 (SW): the layout against torch.stft on a quarter second of the fixture.
    @Test func hop512SpectrogramMatchesUpstream() throws {
        let input = try fixture("short_in", "f32")
        let reference = try fixture("short_x_hop512", "f32")      // [22][4100]
        let stft = try #require(RoFormerSTFT(hop: 512))
        let (x, frames) = stft.spectrogram([Array(input[0..<11_025]), Array(input[44_100..<55_125])])
        #expect(frames == 22 && x.count == reference.count)
        let db = psnr(reference, x)
        print("ROFORMER hop-512 spectrogram PSNR \(db) dB")
        #expect(db > 90)
    }

    /// hop 512 (SW): torch.stft's frame count, and the masked inverse of an all-ones
    /// mask with the DC bin kept reconstructs the input (COLA of the periodic Hann).
    @Test func hop512RoundTrips() throws {
        let stft = try #require(RoFormerSTFT(hop: 512))
        let n = 44_100
        let left = (0..<n).map { Float(sin(Double($0) * 0.013) * 0.5) }
        let right = (0..<n).map { Float(cos(Double($0) * 0.0071) * 0.3) }
        let (x, frames) = stft.spectrogram([left, right])
        #expect(frames == 1 + n / 512)
        var ones = [Float](repeating: 0, count: x.count)
        for k in stride(from: 0, to: ones.count, by: 2) { ones[k] = 1 }   // 1 + 0i
        let out = stft.inverse(spectrogram: x, mask: ones, frames: frames, length: n, zeroDC: false)
        #expect(psnr(left, out[0]) > 100 && psnr(right, out[1]) > 100)
    }

    // MARK: - Model (skipped unless the asset is installed and references exist)

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem])
    func chunksMatchUpstream(_ c: RoFormerSeparator.Configuration) async throws {
        guard let refs = referenceFolder(c), let asset = installedAsset(c) else { return }
        let separator = try await RoFormerSeparator(contentsOf: asset, configuration: c)
        let L = c.chunk, S = c.sources.count
        for clip in clips(in: refs) {
            let dir = "\(refs)/\(clip)/chunks"
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir) else { continue }
            var worst = Double.infinity
            for name in names.filter({ $0.hasSuffix("_in.f32") }).sorted() {
                let mix = try floats(at: "\(dir)/\(name)")
                let stems = try await separator.separateChunk([Array(mix[0..<L]), Array(mix[L..<(2 * L)])])
                let reference = try floats(at: "\(dir)/\(name.replacingOccurrences(of: "_in", with: "_out"))")   // [S][2][L]
                #expect(reference.count == S * 2 * L)
                let flat = stems.flatMap { $0.flatMap { $0 } }
                var per: [String] = []
                for s in 0..<S {
                    let db = psnr(Array(reference[(s * 2 * L)..<((s + 1) * 2 * L)]), Array(flat[(s * 2 * L)..<((s + 1) * 2 * L)]))
                    per.append(String(format: "%@ %.0f", c.sources[s], db)); worst = min(worst, db)
                }
                print("ROFORMER\(S) \(clip) chunk \(name.replacingOccurrences(of: "_in.f32", with: "")): \(per.joined(separator: ", ")) dB")
            }
            print("ROFORMER\(S) \(clip): worst chunk-stem PSNR \(worst) dB, verification recomputed \(separator.recomputedChunks)")
            #expect(worst > 60)
        }
    }

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem])
    func clipsMatchUpstream(_ c: RoFormerSeparator.Configuration) async throws {
        guard let refs = referenceFolder(c), let asset = installedAsset(c) else { return }
        let separator = try await RoFormerSeparator(contentsOf: asset, configuration: c)
        let S = c.sources.count
        for clip in clips(in: refs) where FileManager.default.fileExists(atPath: "\(refs)/\(clip)/stems.f32") {
            let (channels, rate) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(refs)/\(clip)/audio_44k.wav"))
            #expect(rate == 44_100)
            let stems = try await separator.separateAt44k([channels[0], channels[1]])
            let reference = try floats(at: "\(refs)/\(clip)/stems.f32")
            let n = channels[0].count
            #expect(reference.count == S * 2 * n)
            for (s, name) in c.sources.enumerated() {
                let ref = Array(reference[(s * 2 * n)..<((s + 1) * 2 * n)]), got = stems[s][0] + stems[s][1]
                let db = psnr(ref, got)
                print("ROFORMER\(S) \(clip) \(name): PSNR \(db) dB, SDR \(sdr(ref, got)) dB over \(n) samples")
                #expect(db > 60, "\(clip) \(name)")
            }
            print("ROFORMER\(S) \(clip): verification recomputed \(separator.recomputedChunks) chunk(s)")
        }
    }

    /// A whole song against the Python runner (MSST `demix`, any device), with the time it took:
    /// `$STEMS_ROFORMER_SW_TRACK` is a folder holding `mixture.wav` and the runner's `<stem>.wav`s.
    @Test func wholeTrackMatchesRunner() async throws {
        let c = RoFormerSeparator.Configuration.sixStem
        guard let dir = ProcessInfo.processInfo.environment["STEMS_ROFORMER_SW_TRACK"], let asset = installedAsset(c) else { return }
        let separator = try await RoFormerSeparator(contentsOf: asset, configuration: c)
        let (channels, rate) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(dir)/mixture.wav"))
        let start = Date()
        let stems = try await separator.separate(channels, sampleRate: rate)
        let seconds = Date().timeIntervalSince(start), minutes = Double(channels[0].count) / rate / 60
        print(String(format: "ROFORMER6 track: %.1f s for %.2f min = %.1f s per audio-minute, recomputed %d", seconds, minutes, seconds / minutes, separator.recomputedChunks))
        for name in c.sources {
            let (reference, _) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(dir)/\(name).wav"))
            let got = try #require(stems[name])
            let db = sdr(reference[0] + reference[1], got[0] + got[1])
            print("ROFORMER6 track \(name): SDR \(db) dB to the runner")
            #expect(db > 40, "\(name)")
        }
    }
}
