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
//  too (Gabox's FV4 vocal model, likewise local only): its asset takes the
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
/// (SW, with guitar and piano); or vocals and instrumental with Mel-Band
/// RoFormer FV4 — see ``Configuration``.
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

    public let configuration: Configuration
    public var sources: [String] { configuration.sources }
    public let url: URL
    public let verifying: Bool
    /// How many chunks verification caught and recomputed, for reporting.
    public var recomputedChunks: Int { recomputed.withLock { $0 } }
    private let recomputed = OSAllocatedUnfairLock(initialState: 0)
    private let function: InferenceFunction
    private let stft: RoFormerSTFT
    private let baseWindow: [Float]

    public init(contentsOf url: URL, configuration: Configuration = .fourStem, verifying: Bool = true) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else { throw VocalIsolationError.modelNotFound(url.path) }
        guard let stft = RoFormerSTFT(hop: configuration.hop) else { throw VocalIsolationError.dspSetupFailed }
        self.url = url
        self.configuration = configuration
        self.baseWindow = Self.fadeWindow(chunk: configuration.chunk, fade: configuration.fade)
        self.stft = stft
        self.verifying = verifying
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

    /// Upstream's `demix` in generic mode at 44.1 kHz: `[stem][channel][sample]`.
    public func separateAt44k(_ stereo: [[Float]], progress: ((Double) -> Void)? = nil) async throws -> [[[Float]]] {
        let c = configuration
        let originalLength = stereo[0].count
        let padded = originalLength > 2 * c.border && c.border > 0
        let mix = padded ? stereo.map { DemucsSTFT.reflectPadded($0, left: c.border, right: c.border) } : stereo
        let length = mix[0].count
        let S = c.sources.count
        var result = [[[Float]]](repeating: [[Float]](repeating: [Float](repeating: 0, count: length), count: 2), count: S)
        var counter = [Float](repeating: 0, count: length)
        let base = baseWindow
        var batch: [(start: Int, length: Int, input: [[Float]])] = []
        var i = 0
        let total = (length + c.step - 1) / c.step
        var done = 0
        while i < length {
            let chunkLength = min(c.chunk, length - i)
            let part = mix.map { ch -> [Float] in
                let slice = Array(ch[i..<(i + chunkLength)])
                if chunkLength == c.chunk { return slice }
                // Longer than half a chunk: reflect-padded on the right; else zeros.
                return chunkLength > c.chunk / 2 ? DemucsSTFT.reflectPadded(slice, left: 0, right: c.chunk - chunkLength)
                                                : slice + [Float](repeating: 0, count: c.chunk - chunkLength)
            }
            batch.append((i, chunkLength, part))
            i += c.step
            if batch.count >= c.batchSize || i >= length {
                var window = base
                if i - c.step == 0 { for n in 0..<c.fade { window[n] = 1 } }               // first chunk: no fade-in
                else if i >= length { for n in (c.chunk - c.fade)..<c.chunk { window[n] = 1 } }   // last batch: no fade-out
                for item in batch {
                    try Task.checkCancellation()
                    let stems = try await separateChunk(item.input)
                    for s in 0..<S {
                        for ch in 0..<2 {
                            for n in 0..<item.length { result[s][ch][item.start + n] += stems[s][ch][n] * window[n] }
                        }
                    }
                    for n in 0..<item.length { counter[item.start + n] += window[n] }
                    done += 1
                    progress?(Double(done) / Double(total))
                }
                batch.removeAll()
            }
        }
        for s in 0..<S {
            for ch in 0..<2 {
                for n in 0..<length {
                    let v = result[s][ch][n] / counter[n]
                    result[s][ch][n] = v.isNaN ? 0 : v          // upstream's nan_to_num
                }
            }
        }
        if padded {
            return result.map { $0.map { Array($0[c.border..<(c.border + originalLength)]) } }
        }
        return result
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
