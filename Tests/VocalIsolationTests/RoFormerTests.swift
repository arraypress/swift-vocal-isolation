//
//  RoFormerTests.swift
//  VocalIsolationTests
//
//  Created by David Sherlock on 2026.
//
//  The BS-RoFormer port against upstream: the spectrogram layout and the
//  masked inverse on fixtures in the repo, then — with STEMS_ROFORMER_REFS
//  (four stems), STEMS_ROFORMER_SW_REFS (six), STEMS_MEL_ROFORMER_FV4_REFS
//  (Mel-Band FV4 vocals), STEMS_MEL_ROFORMER_DEREVERB_ECHO_REFS (Mel-Band
//  de-reverb/de-echo) or STEMS_BS_ROFORMER_DEREVERB_ANVUEW_REFS (anvuew's
//  BS-RoFormer de-reverb) pointing at a folder written by
//  Tools/reference_roformer.py and the asset installed — every chunk through
//  the model and whole clips end to end.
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
/// `$STEMS_ROFORMER_REFS` for the four-stem model, `$STEMS_ROFORMER_SW_REFS` for SW,
/// `$STEMS_MEL_ROFORMER_FV4_REFS` for FV4 (written at `--num-overlap 8`, the default),
/// `$STEMS_MEL_ROFORMER_DEREVERB_ECHO_REFS` for de-reverb/de-echo (the YAML's overlap, 4),
/// `$STEMS_BS_ROFORMER_DEREVERB_ANVUEW_REFS` for anvuew's de-reverb (the YAML's overlap, 2).
private func referenceFolder(_ c: RoFormerSeparator.Configuration) -> String? {
    let key = switch c {
    case .sixStem: "STEMS_ROFORMER_SW_REFS"
    case .melVocalsFV4: "STEMS_MEL_ROFORMER_FV4_REFS"
    case .melDereverbEcho: "STEMS_MEL_ROFORMER_DEREVERB_ECHO_REFS"
    case .bsDereverbAnvuew: "STEMS_BS_ROFORMER_DEREVERB_ANVUEW_REFS"
    default: "STEMS_ROFORMER_REFS"
    }
    return ProcessInfo.processInfo.environment[key]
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

/// Serialized: the model tests each load an asset of 0.5–0.9 GB and share the GPU, and two
/// Core AI jobs at once break verification (see CLAUDE.md) — one model at a time.
@Suite(.serialized)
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

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem, .melVocalsFV4, .melDereverbEcho, .bsDereverbAnvuew])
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
        // voc_gabox.yaml: chunk 352,800, hop 441, batch 1; num_overlap 8 (not the YAML's 1).
        let fv4 = RoFormerSeparator.Configuration.melVocalsFV4
        #expect(fv4.step == 44_100 && fv4.border == 308_700 && fv4.fade == 35_280 && fv4.frames == 801 && fv4.batchSize == 1)
        #expect(fv4.sources == ["vocals"] && fv4.outputs == ["vocals", "instrumental"])
        #expect(four.outputs == four.sources && six.residual == nil)
        // config_dereverb_echo_mbr_v2.yaml: chunk 352,800, hop 441, num_overlap 4, batch 1; target dry.
        let echo = RoFormerSeparator.Configuration.melDereverbEcho
        #expect(echo.step == 88_200 && echo.border == 264_600 && echo.fade == 35_280 && echo.frames == 801 && echo.batchSize == 1)
        #expect(echo.sources == ["dry"] && echo.outputs == ["dry", "reverb"] && echo.assetName != fv4.assetName)
        // anvuew's config.yaml: chunk 448,000, model hop 512, num_overlap 2, batch 2; target noreverb.
        let anvuew = RoFormerSeparator.Configuration.bsDereverbAnvuew
        #expect(anvuew.step == 224_000 && anvuew.border == 224_000 && anvuew.fade == 44_800 && anvuew.frames == 876 && anvuew.batchSize == 2)
        #expect(anvuew.sources == ["dry"] && anvuew.outputs == ["dry", "reverb"] && anvuew.assetName != echo.assetName)
    }

    /// `overlapping` changes only the step, and is how a caller reaches upstream's YAML value.
    @Test func overlapIsAdjustable() {
        let fv4 = RoFormerSeparator.Configuration.melVocalsFV4
        let yaml = fv4.overlapping(1), sixteen = fv4.overlapping(16)
        #expect(yaml.step == 352_800 && yaml.border == 0)
        #expect(sixteen.step == 22_050 && sixteen.border == 330_750)
        #expect(sixteen.overlapping(8) == fv4 && yaml != fv4)
        #expect(sixteen.assetName == fv4.assetName && sixteen.frames == fv4.frames && sixteen.residual == "instrumental")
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

    /// The chunk plan is the 1.5.0 loop's walk: same starts, lengths, and per-batch fade rule.
    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem, .melVocalsFV4, .melVocalsFV4.overlapping(2), .melDereverbEcho, .bsDereverbAnvuew])
    func planIsDemixsWalk(_ c: RoFormerSeparator.Configuration) {
        for length in [c.chunk / 3, c.chunk, 2 * c.chunk + 7, 9 * c.step + 1, 40 * c.step] {
            var expected: [RoFormerSeparator.Planned] = [], batch: [(Int, Int)] = [], i = 0
            while i < length {                                   // the 1.5.0 loop, verbatim in shape
                batch.append((i, min(c.chunk, length - i))); i += c.step
                if batch.count >= c.batchSize || i >= length {
                    let fade: RoFormerSeparator.Fade = i - c.step == 0 ? .noFadeIn : i >= length ? .noFadeOut : .both
                    expected += batch.map { .init(start: $0.0, length: $0.1, fade: fade) }; batch.removeAll()
                }
            }
            #expect(RoFormerSeparator.plan(c, length: length) == expected)
        }
    }

    /// The first pass of skipping tiles the recording: every sample lies in a chunk it runs.
    @Test(arguments: [RoFormerSeparator.Configuration.sixStem, .melVocalsFV4, .melVocalsFV4.overlapping(3)])
    func firstPassCoversEverySample(_ c: RoFormerSeparator.Configuration) {
        for length in [c.chunk + 5, 7 * c.chunk + c.step / 2, 31 * c.step] {
            let plan = RoFormerSeparator.plan(c, length: length)
            var covered = [Bool](repeating: false, count: length)
            for j in RoFormerSeparator.coarse(plan, overlap: c.overlap) {
                for n in plan[j].start..<(plan[j].start + plan[j].length) { covered[n] = true }
            }
            #expect(covered.allSatisfy { $0 })
        }
    }

    /// A chunk runs when a loud block lies in its span or within the margin of it; the rest,
    /// first-pass chunks included, are skipped.
    @Test func skippingKeepsChunksNearSound() {
        let c = RoFormerSeparator.Configuration.melVocalsFV4          // step 1 s, chunk 8 s
        let length = 40 * c.step
        let plan = RoFormerSeparator.plan(c, length: length)
        let first = RoFormerSeparator.coarse(plan, overlap: c.overlap)
        let loudAt = 200 * 4_410                                     // one loud block (a tenth of a second) at 20 s
        var outputs: [Int: [[[Float]]]] = [:]
        for j in first {
            var stem = [[Float]](repeating: [Float](repeating: 1e-5, count: c.chunk), count: 2)   // −100 dBFS
            let p = plan[j]
            if (p.start..<(p.start + p.length)).contains(loudAt) {
                for ch in 0..<2 { for n in 0..<4_410 { stem[ch][loudAt - p.start + n] = 0.1 } }
            }
            outputs[j] = [stem]
        }
        let skipping = RoFormerSeparator.Skipping(threshold: -60, margin: 2)
        let active = RoFormerSeparator.activeChunks(plan, outputs: outputs, length: length, skipping: skipping)
        let reach = Int(2 * RoFormerSeparator.sampleRate)
        for (j, p) in plan.enumerated() {
            let near = p.start - reach <= loudAt + 4_409 && loudAt <= p.start + p.length - 1 + reach
            #expect(active[j] == near, "chunk \(j) at \(p.start)")
        }
        #expect(active.contains(false) && active.contains(true))
    }

    // MARK: - Model (skipped unless the asset is installed and references exist)

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem, .melVocalsFV4, .melDereverbEcho, .bsDereverbAnvuew])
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

    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem, .melVocalsFV4, .melDereverbEcho, .bsDereverbAnvuew])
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

    /// Test-time augmentation against MSST's `apply_tta` (`--use_tta`), on every clip whose
    /// references were written with `reference_roformer.py --tta` (`stems_tta.f32`). Also prints
    /// how far TTA moves the result from the plain pass, here and upstream.
    @Test(arguments: [RoFormerSeparator.Configuration.fourStem, .sixStem, .melVocalsFV4, .melDereverbEcho, .bsDereverbAnvuew])
    func augmentedClipsMatchUpstream(_ c: RoFormerSeparator.Configuration) async throws {
        guard let refs = referenceFolder(c), let asset = installedAsset(c) else { return }
        let separator = try await RoFormerSeparator(contentsOf: asset, configuration: c, augmenting: true)
        let S = c.sources.count
        for clip in clips(in: refs) where FileManager.default.fileExists(atPath: "\(refs)/\(clip)/stems_tta.f32") {
            let (channels, _) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(refs)/\(clip)/audio_44k.wav"))
            let start = Date()
            let stems = try await separator.separateAt44k([channels[0], channels[1]])
            let took = Date().timeIntervalSince(start)
            let reference = try floats(at: "\(refs)/\(clip)/stems_tta.f32"), plain = try floats(at: "\(refs)/\(clip)/stems.f32")
            let n = channels[0].count
            #expect(reference.count == S * 2 * n)
            for (s, name) in c.sources.enumerated() {
                let range = (s * 2 * n)..<((s + 1) * 2 * n)
                let ref = Array(reference[range]), got = stems[s][0] + stems[s][1]
                print(String(format: "ROFORMER%d TTA %@ %@: SDR %.1f dB, PSNR %.1f dB to upstream; plain to TTA upstream %.1f dB, here %.1f dB",
                             S, clip, name, sdr(ref, got), psnr(ref, got), sdr(ref, Array(plain[range])), sdr(got, Array(plain[range]))))
                #expect(psnr(ref, got) > 60, "\(clip) \(name)")
            }
            print(String(format: "ROFORMER%d TTA %@: %.1f s, verification recomputed %d", S, clip, took, separator.recomputedChunks))
        }
    }

    /// Augmenting under the gate (FV4): the gate is decided once, on the plain mix, and the
    /// augmented passes replay it — the voiced seconds are the ungated average, the rest is
    /// exactly silence and the mix, and the stems still sum to the input.
    @Test func augmentingUnderTheGateKeepsTheVoice() async throws {
        let c = RoFormerSeparator.Configuration.melVocalsFV4.overlapping(4)
        guard let asset = installedAsset(c), let refs = referenceFolder(.melVocalsFV4), let clip = clips(in: refs).first else { return }
        let (channels, rate) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(refs)/\(clip)/audio_44k.wav"))
        let voiced = Int(rate * 6), n = Int(rate * 14)
        let mix = (0..<2).map { Array(channels[$0].prefix(voiced)) + [Float](repeating: 0, count: n - voiced) }
        let full = try await RoFormerSeparator(contentsOf: asset, configuration: c, verifying: false, augmenting: true)
        let reference = try await full.separate(mix, sampleRate: rate)
        let gated = try await RoFormerSeparator(contentsOf: asset, configuration: c, verifying: false, skipping: .standard, augmenting: true)
        let stems = try await gated.separate(mix, sampleRate: rate)
        print("ROFORMER TTA skipping: \(gated.skippedChunks) chunk(s) never run, over three passes")
        #expect(gated.skippedChunks > 0)
        let vocals = try #require(stems["vocals"]), instrumental = try #require(stems["instrumental"])
        let want = try #require(reference["vocals"])
        let quietFrom = voiced + Int(rate * (RoFormerSeparator.Skipping.standard.margin + 0.1))
        for ch in 0..<2 {
            #expect(sdr(Array(want[ch].prefix(voiced)), Array(vocals[ch].prefix(voiced))) > 100)
            #expect(vocals[ch][quietFrom...].allSatisfy { $0 == 0 })
            #expect((0..<n).map { abs(vocals[ch][$0] + instrumental[ch][$0] - mix[ch][$0]) }.max()! < 1e-6)
            #expect((quietFrom..<n).allSatisfy { instrumental[ch][$0] == mix[ch][$0] })
        }
    }

    /// FV4's instrumental (and the de-reverb model's reverb) is what MSST's
    /// `--extract_instrumental` writes: the input minus the predicted stem, at the input's
    /// rate — so the two stems sum back to the input exactly.
    @Test(arguments: [RoFormerSeparator.Configuration.melVocalsFV4, .melDereverbEcho, .bsDereverbAnvuew])
    func residualStemCompletesTheMix(_ c: RoFormerSeparator.Configuration) async throws {
        guard let asset = installedAsset(c), let refs = referenceFolder(c), let clip = clips(in: refs).first else { return }
        let separator = try await RoFormerSeparator(contentsOf: asset, configuration: c)
        let (channels, rate) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(refs)/\(clip)/audio_44k.wav"))
        let n = Int(rate * 6)                                       // six seconds: one batch of chunks is enough
        let mix = [Array(channels[0].prefix(n)), Array(channels[1].prefix(n))]
        let stems = try await separator.separate(mix, sampleRate: rate)
        #expect(stems.sources == c.outputs)
        let residualName = try #require(c.residual)
        let predicted = try #require(stems[c.sources[0]]), residual = try #require(stems[residualName])
        for ch in 0..<2 {
            let worst = (0..<n).map { abs(predicted[ch][$0] + residual[ch][$0] - mix[ch][$0]) }.max() ?? 0
            #expect(worst < 1e-6)
        }
    }

    /// Skipping (FV4): six voiced seconds then eight silent ones. The silent chunks are never
    /// run, the vocal there is exactly silence and the instrumental exactly the mix, and the
    /// voiced seconds come out as the full run makes them.
    @Test func skippingLeavesTheVoiceAsTheFullRunMakesIt() async throws {
        let c = RoFormerSeparator.Configuration.melVocalsFV4.overlapping(4)   // fewer chunks, same rule
        guard let asset = installedAsset(c), let refs = referenceFolder(.melVocalsFV4), let clip = clips(in: refs).first else { return }
        let (channels, rate) = try VocalIsolator.readAudio(URL(fileURLWithPath: "\(refs)/\(clip)/audio_44k.wav"))
        let voiced = Int(rate * 6), n = Int(rate * 14)
        let mix = (0..<2).map { Array(channels[$0].prefix(voiced)) + [Float](repeating: 0, count: n - voiced) }
        let full = try await RoFormerSeparator(contentsOf: asset, configuration: c, verifying: false)
        let reference = try await full.separate(mix, sampleRate: rate)
        let gated = try await RoFormerSeparator(contentsOf: asset, configuration: c, verifying: false, skipping: .standard)
        let stems = try await gated.separate(mix, sampleRate: rate)
        print("ROFORMER skipping: \(gated.skippedChunks) chunk(s) never run")
        #expect(gated.skippedChunks > 0)
        let vocals = try #require(stems["vocals"]), instrumental = try #require(stems["instrumental"])
        let want = try #require(reference["vocals"])
        let quietFrom = voiced + Int(rate * (RoFormerSeparator.Skipping.standard.margin + 0.1))
        for ch in 0..<2 {
            #expect(sdr(Array(want[ch].prefix(voiced)), Array(vocals[ch].prefix(voiced))) > 100)
            #expect(vocals[ch][quietFrom...].allSatisfy { $0 == 0 })
            #expect((0..<n).map { abs(vocals[ch][$0] + instrumental[ch][$0] - mix[ch][$0]) }.max()! < 1e-6)
            #expect((quietFrom..<n).allSatisfy { instrumental[ch][$0] == mix[ch][$0] })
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
