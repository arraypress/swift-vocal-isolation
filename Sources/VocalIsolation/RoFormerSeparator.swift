//
//  RoFormerSeparator.swift
//  VocalIsolation
//
//  Created by David Sherlock on 2026.
//
//  BS-RoFormer (Lu, Wang, Kong, Hung — ByteDance, ICASSP 2024) on Core AI:
//  ZFTurbo's MIT weights for drums, bass, other and vocals, or the SW
//  checkpoint's six stems (adds guitar and piano; licence unknown, so its
//  asset is built locally and never published). Mel-Band RoFormer runs here
//  too (Gabox's FV4 vocal model and Sucial's de-reverb/de-echo model, likewise
//  local only): its asset takes the
//  same spectrogram and returns the mask in the same layout — the mel-band
//  gather and the averaging of overlapping band masks are inside the graph —
//  so only the configuration differs. The
//  band-split transformer lives in the .aimodel at the model's chunk; the
//  spectrogram, the complex mask, the inverse and the chunked inference are
//  upstream's `demix` line for line — chunks at a 50% step,
//  reflect padding by a border, a linear fade window whose first and last
//  batches lose their fade-in and fade-out, sum over count. Batches are
//  replayed as upstream forms them because the fade rule is per batch.
//

import CoreAI
import Foundation
import os

/// Stems from a stereo mix, with BS-RoFormer: four (the MUSDB model) or six
/// (SW, with guitar and piano); vocals and instrumental with Mel-Band
/// RoFormer FV4; or a vocal's dry part and its reverb with Mel-Band RoFormer
/// De-Reverb/De-Echo — see ``Configuration``.
public final class RoFormerSeparator: Sendable {

    /// One RoFormer checkpoint: its asset, stems and the YAML's inference values.
    public struct Configuration: Sendable, Equatable {
        public let assetName: String
        /// The output order of the checkpoint's `training.instruments`.
        public let sources: [String]
        /// `config.audio.chunk_size`.
        public let chunk: Int
        /// `config.model.stft_hop_length`.
        public let hop: Int
        /// `config.inference.num_overlap`: the step is chunk / overlap.
        public let overlap: Int
        /// `config.inference.batch_size`: how many chunks share one fade decision.
        public let batchSize: Int
        /// A stem the model does not predict but the separation adds as the mix minus
        /// every predicted stem (MSST `inference.py --extract_instrumental`), at the
        /// input's own rate. Nil: only the model's stems.
        public let residual: String?

        init(assetName: String, sources: [String], chunk: Int, hop: Int, overlap: Int, batchSize: Int, residual: String? = nil) {
            precondition(overlap >= 1 && overlap <= chunk, "num_overlap is 1 … chunk")
            self.assetName = assetName; self.sources = sources; self.chunk = chunk; self.hop = hop
            self.overlap = overlap; self.batchSize = batchSize; self.residual = residual
        }

        /// The same checkpoint at another `num_overlap` (step = chunk / overlap): more is
        /// smoother and proportionally slower. 1 means no overlap at all.
        public func overlapping(_ overlap: Int) -> Configuration {
            Configuration(assetName: assetName, sources: sources, chunk: chunk, hop: hop,
                          overlap: overlap, batchSize: batchSize, residual: residual)
        }

        /// The stems a separation returns: the model's, then ``residual``.
        public var outputs: [String] { sources + (residual.map { [$0] } ?? []) }

        public var step: Int { chunk / overlap }
        public var fade: Int { chunk / 10 }
        public var border: Int { chunk - step }
        /// Spectrogram frames per chunk, the asset's fixed input length.
        public var frames: Int { RoFormerSTFT.frames(forSamples: chunk, hop: hop) }

        /// ZFTurbo's MUSDB18 model (`model_bs_roformer_ep_17_sdr_9.6568`, MIT): drums,
        /// bass, other, vocals. 11-second chunks, hop 441, batches of two.
        public static let fourStem = Configuration(
            assetName: "stems-bs_roformer-float32.aimodel", sources: ["drums", "bass", "other", "vocals"],
            chunk: 485_100, hop: 441, overlap: 2, batchSize: 2)

        /// BS-RoFormer SW (`BS-Rofo-SW-Fixed`, licence unknown — local use only, never
        /// published): bass, drums, other, vocals, guitar, piano. 13.35-second chunks,
        /// hop 512, batches of one. Built by `Tools/export_roformer_sw.py`.
        public static let sixStem = Configuration(
            assetName: "stems-bs_roformer_sw-float32.aimodel", sources: ["bass", "drums", "other", "vocals", "guitar", "piano"],
            chunk: 588_800, hop: 512, overlap: 2, batchSize: 1)

        /// Gabox's Mel-Band RoFormer vocal model FV4 (`voc_fv4.ckpt` with `voc_gabox.yaml`;
        /// no licence declared — personal use only, never published): vocals, plus the
        /// instrumental as mix − vocals. 8-second chunks, hop 441, batches of one. The YAML
        /// says `num_overlap: 1`; the default here is 8, the overlap FV4 is run at by its
        /// users (UVR's "overlap" is this `num_overlap`) — see ``overlapping(_:)``.
        /// Built by `Tools/export_melroformer_fv4.py`.
        public static let melVocalsFV4 = Configuration(
            assetName: "stems-mel_roformer_fv4-float32.aimodel", sources: ["vocals"],
            chunk: 352_800, hop: 441, overlap: 8, batchSize: 1, residual: "instrumental")

        /// Sucial's Mel-Band RoFormer De-Reverb/De-Echo, the fused checkpoint his model card
        /// recommends (`dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt` with
        /// `config_dereverb_echo_mbr_v2.yaml`; CC BY-NC-SA 4.0 — non-commercial, never
        /// published): a vocal in, its dry part out, plus the reverb and echo as input − dry
        /// (the YAML's second instrument, `other`, here named `reverb`). For isolated vocals
        /// only. 8-second chunks, hop 441, num_overlap 4 (the YAML's), batches of one. Built by
        /// `Tools/export_melroformer_dereverb_echo.py`.
        public static let melDereverbEcho = Configuration(
            assetName: "stems-mel_roformer_dereverb_echo-float32.aimodel", sources: ["dry"],
            chunk: 352_800, hop: 441, overlap: 4, batchSize: 1, residual: "reverb")

        /// anvuew's BS-RoFormer De-Reverb, the stereo one (`dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`
        /// with its `config.yaml`; GPL-3.0 — never published here, built locally): a vocal in, its
        /// dry part out (the YAML's `noreverb`, here `dry`), plus the reverb as input − dry. For
        /// isolated vocals only; it also takes out harmonies and effects off the centre. dim 256,
        /// depth 12, 62 bands; 448,000-sample chunks (10.2 s), model hop **512** (the YAML's
        /// `audio.hop_length: 441` is unused), num_overlap 2, batches of **two** (the YAML's).
        /// Built by `Tools/export_bsroformer_dereverb_anvuew.py`.
        public static let bsDereverbAnvuew = Configuration(
            assetName: "stems-bs_roformer_dereverb_anvuew-float32.aimodel", sources: ["dry"],
            chunk: 448_000, hop: 512, overlap: 2, batchSize: 2, residual: "reverb")
    }

    /// The four-stem model's asset, the default configuration.
    public static let assetName = Configuration.fourStem.assetName
    /// The four-stem model's stems, the default configuration.
    public static let sources = Configuration.fourStem.sources
    public static let sampleRate = 44_100.0

    public struct Stems: Sendable {
        public let stems: [[[Float]]]
        public let sampleRate: Double
        /// The names of ``stems``, in order: the configuration's ``Configuration/outputs``.
        public let sources: [String]
        public subscript(_ name: String) -> [[Float]]? { sources.firstIndex(of: name).map { stems[$0] } }
    }

    /// Chunks that may be left out: see ``RoFormerSeparator/init(contentsOf:configuration:verifying:skipping:)``.
    public struct Skipping: Sendable, Equatable {
        /// A tenth-of-a-second block is active when any predicted stem's RMS in it, in the
        /// first pass, is above this (dBFS, both channels together).
        public var threshold: Double
        /// Seconds kept on each side of every active block, so onsets, tails and the
        /// crossfades around them come from fully overlapped chunks.
        public var margin: Double
        public init(threshold: Double = -60, margin: Double = 2) { self.threshold = threshold; self.margin = margin }
        /// −60 dBFS and two seconds of margin: measured to leave the vocal regions as the
        /// full run makes them (see CLAUDE.md).
        public static let standard = Skipping()
    }

    public let configuration: Configuration
    public var sources: [String] { configuration.sources }
    public let url: URL
    public let verifying: Bool
    public let skipping: Skipping?
    /// Test-time augmentation: see ``RoFormerSeparator/init(contentsOf:configuration:verifying:skipping:augmenting:)``.
    public let augmenting: Bool
    /// How many chunks verification caught and recomputed, for reporting.
    public var recomputedChunks: Int { recomputed.withLock { $0 } }
    /// How many chunks ``skipping`` never ran, over every separation (and every augmented pass) so far.
    public var skippedChunks: Int { skipped.withLock { $0 } }
    private let recomputed = OSAllocatedUnfairLock(initialState: 0)
    private let skipped = OSAllocatedUnfairLock(initialState: 0)
    private let function: InferenceFunction
    private let stft: RoFormerSTFT
    private let windows: [Fade: [Float]]

    /// - Parameters:
    ///   - verifying: run every chunk twice and keep a result two runs agree on bit for bit.
    ///   - skipping: run every `overlap`-th chunk first (they tile the recording), then only the
    ///     chunks within ``Skipping/margin`` of a block where some stem is above
    ///     ``Skipping/threshold``; the rest contribute silence. Nil (the default) runs every chunk,
    ///     upstream's `demix`. Meant for vocal models: with a ``Configuration/residual`` the
    ///     skipped regions' vocals are silence and the instrumental is the mix itself.
    ///   - augmenting: test-time augmentation, MSST's `--use_tta` (`apply_tta`): separate the mix,
    ///     the mix with its channels swapped and the mix with its polarity inverted, swap and
    ///     invert those results back, and average the three — three times the model time. With
    ///     ``skipping``, the gate is decided once, on the plain mix's first pass, and the two
    ///     augmented passes run exactly the chunks that pass kept, so the voiced regions are the
    ///     ungated average bit for bit and the rest stays silence. A ``Configuration/residual`` is
    ///     the input minus the averaged stems, as MSST's `--extract_instrumental` after TTA: the
    ///     outputs still sum to the input. False (the default) is one pass, as 1.6.0.
    public init(contentsOf url: URL, configuration: Configuration = .fourStem, verifying: Bool = true,
                skipping: Skipping? = nil, augmenting: Bool = false) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw VocalIsolationError.modelNotFound(url.path) }
        guard let stft = RoFormerSTFT(hop: configuration.hop) else { throw VocalIsolationError.dspSetupFailed }
        self.url = url
        self.configuration = configuration
        let base = Self.fadeWindow(chunk: configuration.chunk, fade: configuration.fade)
        var noFadeIn = base, noFadeOut = base
        for n in 0..<configuration.fade { noFadeIn[n] = 1; noFadeOut[configuration.chunk - configuration.fade + n] = 1 }
        self.windows = [.both: base, .noFadeIn: noFadeIn, .noFadeOut: noFadeOut]
        self.stft = stft
        self.verifying = verifying
        self.skipping = skipping
        self.augmenting = augmenting
        var options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        options.expectFrequentReshapes = true
        let model: AIModel
        do { model = try await AIModel(contentsOf: url, options: options) } catch {
            throw VocalIsolationError.modelUnavailable("\(url.lastPathComponent): \(error)")
        }
        guard let function = try model.loadFunction(named: "main") else {
            throw VocalIsolationError.modelUnavailable("no main function in \(url.lastPathComponent)")
        }
        self.function = function
        // A wrong asset for the configuration would otherwise fail on the first chunk.
        guard case .ndArray(let x) = function.descriptor.inputDescriptor(of: "x"),
              x.shape == [1, configuration.frames, RoFormerSTFT.width] else {
            throw VocalIsolationError.modelUnavailable("\(url.lastPathComponent) does not take x [1, \(configuration.frames), \(RoFormerSTFT.width)]: is it \(configuration.assetName)?")
        }
    }

    // MARK: - Whole recordings

    public func separate(_ channels: [[Float]], sampleRate: Double, progress: ((Double) -> Void)? = nil) async throws -> Stems {
        guard let first = channels.first, !first.isEmpty else { throw VocalIsolationError.emptyAudio }
        var stereo = channels.count >= 2 ? [channels[0], channels[1]] : [channels[0], channels[0]]
        if sampleRate != Self.sampleRate { stereo = stereo.map { VocalIsolator.resample($0, from: sampleRate, to: Self.sampleRate) } }
        var stems = try await separateAt44k(stereo, progress: progress)
        if sampleRate != Self.sampleRate {
            stems = stems.map { stem in stem.map { ch in
                let back = VocalIsolator.resample(ch, from: Self.sampleRate, to: sampleRate)
                return Array(back.prefix(first.count)) + [Float](repeating: 0, count: max(0, first.count - back.count))
            } }
        }
        if configuration.residual != nil {
            let input = channels.count >= 2 ? [channels[0], channels[1]] : [channels[0], channels[0]]
            stems.append((0..<2).map { ch in
                var rest = input[ch]
                for stem in stems { for n in rest.indices { rest[n] -= stem[ch][n] } }
                return rest
            })
        }
        return Stems(stems: stems, sampleRate: sampleRate, sources: configuration.outputs)
    }

    public func separate(contentsOf url: URL, progress: ((Double) -> Void)? = nil) async throws -> Stems {
        let (channels, rate) = try VocalIsolator.readAudio(url)
        return try await separate(channels, sampleRate: rate, progress: progress)
    }

    /// Which fades a chunk's window keeps: upstream decides per batch of `batch_size`.
    enum Fade: Hashable { case both, noFadeIn, noFadeOut }

    /// One chunk of `demix`: where it starts in the padded mix, how much of it is audio, its window.
    struct Planned: Equatable { let start: Int; let length: Int; let fade: Fade }

    /// Upstream's chunk walk over a padded mix of `length` samples, with each batch's fade rule.
    static func plan(_ c: Configuration, length: Int) -> [Planned] {
        var plan: [Planned] = [], pending: [(start: Int, length: Int)] = []
        var i = 0
        while i < length {
            pending.append((i, min(c.chunk, length - i)))
            i += c.step
            if pending.count >= c.batchSize || i >= length {
                // First batch: no fade-in if it holds one chunk. Last batch: no fade-out.
                let fade: Fade = i - c.step == 0 ? .noFadeIn : i >= length ? .noFadeOut : .both
                plan += pending.map { Planned(start: $0.start, length: $0.length, fade: fade) }
                pending.removeAll()
            }
        }
        return plan
    }

    /// The chunks a first pass runs when skipping: every `overlap`-th, and the last, so
    /// that together they cover every sample.
    static func coarse(_ plan: [Planned], overlap: Int) -> [Int] {
        var picked = Array(stride(from: 0, to: plan.count, by: overlap))
        if picked.last != plan.count - 1 { picked.append(plan.count - 1) }
        return picked
    }

    /// Upstream's `demix` in generic mode at 44.1 kHz: `[stem][channel][sample]`; with
    /// ``augmenting``, MSST's `apply_tta` over it.
    public func separateAt44k(_ stereo: [[Float]], progress: ((Double) -> Void)? = nil) async throws -> [[[Float]]] {
        guard augmenting else { return try await demix(stereo, progress: progress).stems }
        // apply_tta: the mix, then mix[::-1] (channels swapped) and −mix; each pass a third of the progress.
        func pass(_ k: Double) -> (Double) -> Void { { progress?((k + $0) / 3) } }
        var result: [[[Float]]]
        let ran: [Bool]
        (result, ran) = try await demix(stereo, progress: pass(0))
        // `orig += swapped[::-1]`, `orig -= inverted`, `/= 3`: upstream's float32 steps in its
        // order, each pass folded in as it finishes so only two are ever held.
        let swapped = try await demix([stereo[1], stereo[0]], only: ran, progress: pass(1)).stems
        for s in result.indices { for ch in 0..<2 { add(swapped[s][1 - ch], to: &result[s][ch]) } }
        let inverted = try await demix(stereo.map { $0.map { -$0 } }, only: ran, progress: pass(2)).stems
        for s in result.indices { for ch in 0..<2 { add(inverted[s][ch], to: &result[s][ch], times: -1) } }
        for s in result.indices { for ch in 0..<2 { for n in result[s][ch].indices { result[s][ch][n] /= 3 } } }
        return result
    }

    /// y += sign·x; with sign ±1 that is exactly numpy's `+=` / `-=`.
    private func add(_ x: [Float], to y: inout [Float], times sign: Float = 1) {
        x.withUnsafeBufferPointer { xp in
            y.withUnsafeMutableBufferPointer { yp in for n in yp.indices { yp[n] += sign * xp[n] } }
        }
    }

    /// One `demix` pass: the stems, and which chunks ran (skipping's decision). `only` replays a
    /// decision already made — a pass that runs just those chunks, with no first pass of its own.
    private func demix(_ stereo: [[Float]], only: [Bool]? = nil, progress: ((Double) -> Void)?) async throws -> (stems: [[[Float]]], ran: [Bool]) {
        let c = configuration
        let originalLength = stereo[0].count
        let padded = originalLength > 2 * c.border && c.border > 0
        let mix = padded ? stereo.map { DemucsSTFT.reflectPadded($0, left: c.border, right: c.border) } : stereo
        let length = mix[0].count
        let S = c.sources.count
        let plan = Self.plan(c, length: length)
        var result = [[[Float]]](repeating: [[Float]](repeating: [Float](repeating: 0, count: length), count: 2), count: S)
        var counter = [Float](repeating: 0, count: length)

        func input(_ p: Planned) -> [[Float]] {
            mix.map { ch -> [Float] in
                let slice = Array(ch[p.start..<(p.start + p.length)])
                if p.length == c.chunk { return slice }
                // Longer than half a chunk: reflect-padded on the right; else zeros.
                return p.length > c.chunk / 2 ? DemucsSTFT.reflectPadded(slice, left: 0, right: c.chunk - p.length)
                                              : slice + [Float](repeating: 0, count: c.chunk - p.length)
            }
        }

        // Which chunks run. Their outputs wait here until accumulated, in plan order.
        var outputs: [Int: [[[Float]]]] = [:]
        var runs = only ?? [Bool](repeating: true, count: plan.count)
        precondition(runs.count == plan.count, "a replayed decision is for the same recording")
        var total = plan.count, done = 0
        if only != nil {
            let neverRun = runs.filter { !$0 }.count
            skipped.withLock { $0 += neverRun }
            total = plan.count - neverRun
        } else if let skipping, c.overlap > 1 {
            let first = Self.coarse(plan, overlap: c.overlap)
            for j in first {
                try Task.checkCancellation()
                outputs[j] = try await separateChunk(input(plan[j]))
                done += 1
                progress?(Double(done) / Double(total))
            }
            let active = Self.activeChunks(plan, outputs: outputs, length: length, skipping: skipping)
            for j in plan.indices where !active[j] { runs[j] = false }
            for j in first where !active[j] { outputs[j] = nil }       // ran, but heard nothing: silence
            let neverRun = plan.indices.filter { !active[$0] && outputs[$0] == nil && !first.contains($0) }.count
            skipped.withLock { $0 += neverRun }
            total = plan.count - neverRun
        }

        var next = 0                              // the first chunk not yet accumulated
        func accumulate(through last: Int) {
            while next <= last {
                let p = plan[next]
                let window = windows[p.fade]!
                if runs[next], let stems = outputs.removeValue(forKey: next) {
                    for s in 0..<S {
                        for ch in 0..<2 {
                            stems[s][ch].withUnsafeBufferPointer { sp in
                                result[s][ch].withUnsafeMutableBufferPointer { rp in
                                    for n in 0..<p.length { rp[p.start + n] += sp[n] * window[n] }
                                }
                            }
                        }
                    }
                }
                // A skipped chunk is a chunk of silence: its window still counts.
                for n in 0..<p.length { counter[p.start + n] += window[n] }
                next += 1
            }
        }

        for j in plan.indices where runs[j] && outputs[j] == nil {
            try Task.checkCancellation()
            outputs[j] = try await separateChunk(input(plan[j]))
            done += 1
            progress?(Double(done) / Double(total))
            accumulate(through: j)
        }
        accumulate(through: plan.count - 1)

        for s in 0..<S {
            for ch in 0..<2 {
                for n in 0..<length {
                    let v = result[s][ch][n] / counter[n]
                    result[s][ch][n] = v.isNaN ? 0 : v          // upstream's nan_to_num
                }
            }
        }
        if padded {
            return (result.map { $0.map { Array($0[c.border..<(c.border + originalLength)]) } }, runs)
        }
        return (result, runs)
    }

    /// From the first pass's outputs: which chunks lie within the margin of a block where
    /// some stem is above the threshold. A first-pass chunk with none is dropped too.
    static func activeChunks(_ plan: [Planned], outputs: [Int: [[[Float]]]], length: Int, skipping: Skipping) -> [Bool] {
        let block = 4_410                          // 0.1 s
        let blocks = (length + block - 1) / block
        var loud = [Bool](repeating: false, count: blocks)
        let floor = pow(10, skipping.threshold / 20)
        for (j, stems) in outputs {
            let p = plan[j]
            var b = p.start / block
            while b * block < p.start + p.length {
                let lo = max(b * block, p.start) - p.start, hi = min((b + 1) * block, p.start + p.length) - p.start
                for stem in stems where !loud[b] {
                    var sum = 0.0
                    for ch in 0..<2 { for n in lo..<hi { let v = Double(stem[ch][n]); sum += v * v } }
                    if (sum / Double(2 * (hi - lo))).squareRoot() > floor { loud[b] = true }
                }
                b += 1
            }
        }
        let reach = Int((skipping.margin * Self.sampleRate).rounded())
        // Prefix counts of loud blocks: a chunk is active if its span ± margin holds one.
        var prefix = [Int](repeating: 0, count: blocks + 1)
        for b in 0..<blocks { prefix[b + 1] = prefix[b] + (loud[b] ? 1 : 0) }
        return plan.map { p in
            let first = max(0, p.start - reach) / block, last = min(blocks - 1, (p.start + p.length - 1 + reach) / block)
            return prefix[last + 1] - prefix[first] > 0
        }
    }

    // MARK: - One chunk

    /// The model on exactly one chunk: `[stem][channel][sample]`, verified by a second run when ``verifying``.
    public func separateChunk(_ mix: [[Float]]) async throws -> [[[Float]]] {
        let L = configuration.chunk
        precondition(mix.count == 2 && mix[0].count == L && mix[1].count == L)
        let (spec, frames) = stft.spectrogram(mix)
        var mask = try await network(spec, frames: frames)
        if verifying {
            var runs = [mask]
            var agreed = false
            for attempt in 1..<DemucsSeparator.verificationAttempts {
                let next = try await network(spec, frames: frames)
                if let match = runs.first(where: { $0 == next }) {
                    if attempt > 1 { recomputed.withLock { $0 += 1 } }
                    mask = match; agreed = true; break
                }
                runs.append(next)
            }
            if !agreed {
                let spread = runs.dropFirst().map { String(format: "%.0f dB", DemucsSeparator.psnr(runs[0], $0)) }.joined(separator: ", ")
                throw VocalIsolationError.modelUnavailable("\(DemucsSeparator.verificationAttempts) runs of one chunk never agreed (against the first: \(spread)); the GPU is not computing reliably — is another GPU job running?")
            }
        }
        let width = RoFormerSTFT.width
        return (0..<sources.count).map { s in
            stft.inverse(spectrogram: spec, mask: Array(mask[(s * frames * width)..<((s + 1) * frames * width)]), frames: frames, length: L)
        }
    }

    /// The mask the network returns for a spectrogram: `[stem][frames][width]` flat.
    private func network(_ spec: [Float], frames: Int) async throws -> [Float] {
        var mask = NDArray(shape: [1, sources.count, frames, RoFormerSTFT.width], scalarType: .float32)
        var views = InferenceFunction.MutableViews()
        views.insert(mask.mutableRawView(), for: "mask")
        do {
            _ = try await function.run(inputs: ["x": DemucsSeparator.array(spec, shape: [1, frames, RoFormerSTFT.width])],
                                       states: InferenceFunction.MutableViews(), outputViews: consume views)
        } catch {
            throw VocalIsolationError.modelUnavailable("inference failed: \(error)")
        }
        return DemucsSeparator.floats(mask)
    }

    /// `_getWindowingArray(chunk, fade)`: linspace fade-in and fade-out, ones between.
    static func fadeWindow(chunk: Int, fade: Int) -> [Float] {
        var w = [Float](repeating: 1, count: chunk)
        for n in 0..<fade {
            let ramp = Float(n) / Float(fade - 1)
            w[n] = ramp
            w[chunk - fade + n] = 1 - ramp
        }
        return w
    }
}
