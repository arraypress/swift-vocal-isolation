# CLAUDE.md — swift-vocal-isolation

Separators. `MDXSeparator`: MDX23C vocal/instrumental on Core AI, float16,
exported from UVR's InstVoc_HQ checkpoint by `Tools/export_mdx.py` (added
2026-10-10). `VocalIsolator`: the same network as the old 8-bit Core ML
package (sync). `DemucsSeparator`: HTDemucs four stems via Core AI (added
2026-09-24). Module `VocalIsolation`; the CLI is
`../swift-stems-cli` (binary `stems`). What a re-derivation would get wrong:

## Build & test
```bash
swift build && swift test                          # STFT pairs and small fixtures, no model
STEMS_DEMUCS_REFS=<refs dir> swift test --filter DemucsTests   # + one segment, every chunk, whole clips vs upstream
```
Model-backed Demucs tests need the asset installed at
`~/Library/Application Support/stems/stems-htdemucs-float32.aimodel` and a
references folder from `uv run Tools/export_demucs.py demo=clip.wav …`.
The package floor is macOS 27 (Core AI); MDX via Core ML still works there.

## MDX on Core AI (measured 2026-10-10)
- **Separate type, not an async overload.** With `separate` both sync and
  async on `VocalIsolator`, Swift picked the SYNC one under `await` and the
  Core ML path threw. `MDXSeparator` shares `ChunkPlan`/`chunkSpectrogram`.
- **Provenance**: the old `mdx_net.mlpackage` was never documented; it is
  InstVoc_HQ at 8 bits (35.3 dB to the float32 network). Export float16 with
  `--precision float16` — DON'T run torch half on the CPU (a 30-min hang).
- float16 asset: 62.6 dB/chunk to torch, 46.9 dB end-to-end to the Python
  reference, 0.27 s/chunk; 8 repeats bit-identical (no Demucs-style faults).

## Demucs traps (all measured)
- **Core AI has no STFT and no `aten.var`.** The export takes the network
  between `_magnitude` and `_mask` at the fixed training segment (7.8 s =
  343,980 samples, 336 frames) and passes the four per-segment statistics
  (mag mean/std, mix mean/std, unbiased) as an input. STFT/iSTFT are
  `DemucsSTFT`: `_spec` reflect-pads 3·hop/2 left and to a hop multiple
  right, drops Nyquist, trims two frames each end; `_ispec` reverses it with
  zero Nyquist and two zero frames each side; `normalized=True` is ×1/√N
  forward and ×√N inverse. 154 dB vs torch.
- **Chunking is `apply_model` exactly**: stride 257,985 (75%), triangular
  weight `arange(1..L/2) ++ arange(L−L/2..1)` / max, and the LAST chunk is
  CENTRED-padded by `TensorChunk.padded` (real audio from BEFORE the offset
  fills the front, zeros only past the ends) then `center_trim`med — verified
  empirically with a forward hook, not from reading the code, because the
  `segment`/`valid_length` branch in `apply_model` is easy to misread.
- **Shifts are off.** Upstream's default `shifts=1` adds a random time shift;
  parity is impossible with it on. `Separator(shifts=0)` for references.
- **The reassembly invariant does not hold for Demucs**: stems sum to the mix
  the model *heard*, not the input, so do not port the MDX complement test.
- **The GPU is intermittently wrong, ~2% of segments.** Measured with
  `faultRate` (STEMS_DEMUCS_PASSES=6): 7 of 378 segment runs came back at
  77–105 dB against upstream where a correct one is 136–147 dB; which chunk
  varies run to run, the same chunk alone is fine ×4, and neither a pause
  before reading the output nor owning the output buffers (`outputViews`)
  changed the rate. Core AI's CPU path segfaults on this graph. A correct
  run IS bit-for-bit repeatable, so `DemucsSeparator(verifying: true)` (the
  default) runs each segment twice and arbitrates a mismatch with a third
  run — `recomputedSegments` counts them. Model time is only 0.7 s of the
  2.3 s per segment (STFT 0.25 s, iSTFT 4 × 0.34 s before caching the
  envelope), so verification costs ~30%.
- **Two Core AI jobs on the GPU at once break verification.** With the
  RoFormer parity test running in another process, both Demucs engines on a
  3-minute track threw "three runs disagreed" — under contention runs stop
  agreeing at all. Verification now tries up to 5 runs and reports the
  pairwise PSNR spread in the error (float noise ≥120 dB = not repeatable
  under load; 60–110 dB = the wrong-segment fault). Do not run two
  separations concurrently; queue them.
- **`htdemucs_ft`**: a `BagOfModels` with ONE-HOT weights — stem k comes from
  model k, so the asset has `model0…model3` entry points and the separator
  runs all four per segment (verification per model run). Same STFT and
  chunking. 2.9× realtime verified on the release CLI.
- **BS-RoFormer** (`RoFormerSeparator`, `RoFormerSTFT`): n_fft 2048, hop 441,
  NOT normalised, Nyquist kept, DC zeroed after the mask (`zero_dc`); the
  model input is 'b t (f s c)' — bin-major, then channel, then re/im —
  and the mask comes back in the same layout. `demix` generic mode:
  chunk 485,100, `num_overlap` 2 (step 242,550), fade chunk/10, border =
  chunk − step reflect-padded when length > 2·border, chunks shorter than
  half a chunk are zero-padded (else reflect), the fade rule is decided PER
  BATCH of `batch_size` 2 (first batch keeps fade-in only if it holds one
  chunk; the last batch drops the fade-out), `result/counter` with NaN → 0.
  Config values are read from the YAML, not the model defaults (defaults say
  hop 512, overlap 4). Core AI converted the transformer as is (RoPE, SDPA,
  RMSNorm via F.normalize, GLU) — no re-authoring; 96–110 dB per chunk is
  what eight layers of fp32 attention on the GPU give.
- **BS-RoFormer SW (six stems)** is `RoFormerSeparator.Configuration.sixStem`:
  the same code at chunk 588,800, hop **512** (the YAML's `audio.hop_length:
  441` is dead — the model reads `model.stft_hop_length`), overlap 2, batch
  size **1** (so every middle chunk keeps both fades). Stem order bass, drums,
  other, vocals, guitar, piano. LICENCE UNKNOWN: never upload the asset or
  anything derived from it; `Tools/export_roformer_sw.py` rebuilds it from the
  sha256-pinned mirror. Parity tests read `STEMS_ROFORMER_SW_REFS` (written by
  `Tools/reference_roformer.py`) and `STEMS_ROFORMER_SW_TRACK`.
- **Mel-Band RoFormer FV4** (Gabox's vocal model) is
  `RoFormerSeparator.Configuration.melVocalsFV4`, added 2026-12-08 (1.5.0): the same
  Swift code, because the asset keeps BS-RoFormer's outside — x
  'b t (f s c)' in, mask 'b n t (f s c)' out. Inside, `export_roformer.py
  --model-type mel_band_roformer` index_selects `freq_indices` before the band
  split and averages overlapping band masks after. Core AI REFUSES
  `index_add`/`scatter_add` (index_put accumulate), so the average is k
  index_selects over a zero-padded mask, in upstream's ascending order — still
  bit-equal to `model(chunk)`. Mel has no `final_norm`. Config is
  `voc_gabox.yaml` (no FV4 YAML exists; python-audio-separator maps FV4 to the
  identical file): chunk 352,800, hop 441, batch 1, **num_overlap 1 in the
  YAML but 8 here** — 1 means step = chunk and the fade window's zero end
  points give 0/0 → 0 samples at each boundary; 8 is what UVR/audio-separator
  users run ("overlap" there is num_overlap). `Configuration.overlapping(_:)`
  changes it. One stem (`target_instrument: Vocals`): `residual:
  "instrumental"` makes `separate` append input − vocals at the input rate.
  LICENCE NONE: never upload the asset; `Tools/export_melroformer_fv4.py`
  rebuilds it (sha256-pinned revision) and deletes the 913 MB ckpt after.
  Parity (20 s clip, overlap 8): chunks 124–143 dB, clip 142 dB PSNR / 122 dB
  SDR. Refs: `reference_roformer.py --model-type mel_band_roformer
  --num-overlap 8`, env `STEMS_MEL_ROFORMER_FV4_REFS`.
- **De-reverb (1.8.0, 2026-12-09).** Two models, both local only. (1) `DeReverb` (2026-07,
  Core ML, 50 % Hann overlap-add, not MSST's demix) — its weights were never written down; found
  2026-12-09: aufr33 & jarredou's MDX23C De-Reverb (`dereverb_mdx23c_sdr_6.9096` =
  `MDX23C-De-Reverb-aufr33-jarredou.ckpt`, same sha256 eae2471b…), config
  `config_dereverb_mdx23c.yaml` (instruments `dry`, `No dry`; InstVoc's audio settings). The old
  `Tests/…/dereverb_net.mlpackage` is 60.4 dB SNR from a fresh export of that checkpoint (42 dB
  each from torch fp32 — float16). NO LICENCE, original release gone; fetched from
  python-audio-separator's `model-configs` release (its MIT is its code's). `Tools/export_mdx23c_dereverb.py`
  converts with coremltools 9.0 (needs numpy<2.4: 2.5 raises "only 0-dimensional arrays" in
  `_cast`). (2) `Configuration.melDereverbEcho`: Sucial's fused checkpoint
  (`dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt`, the card's recommendation) with
  `config_dereverb_echo_mbr_v2.yaml` — dim 256, depth 8, 60 bands, 113.9 M params, n_fft 2048,
  hop 441, chunk 352,800, num_overlap 4, one stem `dry`; residual named `reverb` (the YAML's
  `other`). CC BY-NC-SA 4.0: NEVER upload the asset (derivatives share the licence).
  `Tools/export_melroformer_dereverb_echo.py` (pinned revision 9c83bf27, sha256) → 456 MB asset,
  mask 127.5 dB vs torch. Refs: `reference_roformer.py --model-type mel_band_roformer
  --num-overlap 4 [--tta]`, env `STEMS_MEL_ROFORMER_DEREVERB_ECHO_REFS`.
  Parity (verified, 15-s and 20-s clips of the Vulnerable FV4 vocal): chunks 121–147 dB, clips
  111.5 / 115.3 dB SDR, TTA 113.4 / 116.5 dB. `DeReverbTests` on the new package: 74.4 dB.
- **anvuew's BS-RoFormer De-Reverb (1.9.0, 2026-12-09)** is `Configuration.bsDereverbAnvuew`:
  `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` ("DeReverb stereo", MVSEP de-reverb #1) with
  its `config.yaml` — plain BS-RoFormer, dim 256, depth 12, 51 M params, chunk 448,000, model
  hop 512 (frames 876), num_overlap 2, batch **2**, one stem `noreverb` (here `dry`), residual
  `reverb`. GPL-3.0 (all of anvuew's de-reverb repos are): never upload the asset.
  `Tools/export_bsroformer_dereverb_anvuew.py` (revision bd5c6b55, sha256) → 205 MB asset, mask
  112.1 dB vs torch. Refs: `reference_roformer.py --num-overlap` unset (the YAML's 2) `[--tta]`,
  env `STEMS_BS_ROFORMER_DEREVERB_ANVUEW_REFS`. Parity (15-s and 20-s Vulnerable FV4 vocal
  clips): chunks 118–158 dB, clips 103.4 / 122.8 dB SDR, TTA 104.7 / 126.2 dB.
  `reference_roformer.py` named chunks `i·batch + j`, so a short last batch overwrote a file
  (5 chunks → 4 files at batch 2); now a running count.
- **RoFormer speed (measured 2026-12-08, 1.6.0).** *48 kHz is not slower*: resampling an 8-minute
  track is 0.3 s per pass, the model runs at 44.1 kHz so the chunk count per second is the same,
  and the CPU side of an SW chunk is ~0.1 s (STFT 8 ms, six iSTFTs 45 ms) — the rest is GPU. A
  30-s Home clip at 48 and at 44.1 kHz ran 4.5 s/chunk each, back to back. What varies is the
  GPU itself, 2–3× with the laptop's state: the same SW clip took 32 s and, minutes later, 84 s
  (`thermalState` fair); FV4's 20-s clip 58–159 s unverified; four MUSDB tracks in a row went
  32 → 46 → 110 → 70 s per audio-minute. Home (48 kHz, 8:16) verified: 889 s, 77 chunks at
  9.2–15.9 s (median 11.4) — exactly the slow state's 11.4–12.7 s/chunk that the 30-s clip AT
  44.1 kHz showed the same evening; 7.8 GB peak, 65 s user + 87 s sys CPU. Compare
  timings only back to back, alternating, and never with another GPU job running.
- **Batching chunks per GPU run: rejected.** A flexible batch axis (`torch.export` Dim) converts
  but the MPS lowering fails at run time (`'mps.strided_slice' … ?x8x801x1 vs ?x8x801x0`). Fixed
  batch 2 (FV4): 131–139 dB to batch 1 and within run-to-run noise on time (73–79 s vs 81 s).
  Fixed batch 4: slower (104 s) and WRONG — 9–16 dB SDR to batch 1, though Core AI's Python
  check on the same asset said 110 dB: the time-transformer attention at batch 4 is
  4·60 × 801² × 8 heads × 4 B ≈ 4.9 GB, past 4 GiB. SW's is ~2.6 GB for ONE chunk, so it cannot
  batch at all. One chunk at a time is already GPU-bound.
- **FV4 float16: rejected as the default.** `export_roformer.py --precision float16` (MDX's
  `Half` wrapper; 457 MB) is 1.4–1.7× faster, mask 41 dB SNR to torch, and end to end against
  float32: vocals 63.2 / 51.7 / 58.1 dB SDR, instrumental 62.6 / 135.4 / 65.4 (Angels, Get Off,
  Home clips) — under the 60 dB bar twice. The option stays for `--weights` use.
- **Skipping (`RoFormerSeparator.Skipping`, 1.6.0; the CLI's FV4 default).** First every
  `overlap`-th chunk and the last (they tile the recording), then only chunks whose span ±
  `margin` (2 s) holds a 0.1-s block where the first pass's stem is above `threshold`
  (−60 dBFS); the rest are chunks of silence (window still counted). Every chunk covering a loud
  block, or anything within the margin of one, runs — so the voiced regions are the full run
  BIT FOR BIT (accumulation stays in plan order; first-pass outputs wait in a dictionary). Clips:
  Angels 20 s skipped 0, identical; Angels' ending 1 of 44 skipped, voiced inf dB, the rest
  −136 dBFS error; Get Off 30 s (no voice) 29 of 44 skipped, 25 s vs ~95 s, error −97 dBFS. The
  no-skip path is bit-identical to 1.5.0 (SW clip, `cmp`). Whole songs, unverified: Get Off
  (rebuilt as the sum of its SW stems — the original download is gone) 892 → 82 s, 343 of 393
  never run, vocal error −101 dBFS; Angels 422 → 386 s, 19 of 250, 172 voiced s identical.
- **TTA (`augmenting:`, 1.7.0) is MSST's `apply_tta`, read from the source** (`utils/model_utils.py`,
  called by `inference.py --use_tta` after `bigshifts_wrapper`): `[mix[::-1], -mix]` on a
  (channels, time) array — so `[::-1]` swaps CHANNELS, not time — then `orig += out[::-1]`,
  `orig -= out`, `/= 3`, all float32; `--extract_instrumental` runs after it (mix − averaged
  vocal). Swift folds each pass in as it finishes, same ops in the same order. Gate: decided once
  on the plain pass; the augmented passes replay its `runs` (`demix(only:)`), no first pass of
  their own, so `skippedChunks` counts never-run chunks over all three passes. Refs:
  `reference_roformer.py --tta` writes `stems_tta.f32`; test `augmentedClipsMatchUpstream`.
  Parity (2026-12-09, verified): FV4 overlap 8, 15-s clips 127.6 / 100.6 dB SDR; SW 20-s clips
  72–130 dB per stem. TTA vs plain: 37–38 dB SDR (FV4 vocal), 27–42 dB (SW loud stems), equal
  in Swift and upstream. Time 3.0×.
- **Time with a monotonic clock.** On 2026-12-09 the wall clock jumped ~15 minutes forward
  mid-run several times: one 5-s SW chunk measured 903 s by `Date()` while the test runner's
  own clock said 39 s for seven chunks, and the CLI's `took` (also `Date()`) read 960 s for an
  11-s run. Before believing a slow timing, re-time it with `time.monotonic()` around the CLI.
- **RoFormerTests is `.serialized`**: run in parallel, three tests each loaded
  a 0.9 GB asset onto the GPU at once and the process died with signal 11.
- Test fixtures under `Fixtures/Demucs/` are reached with
  `Bundle.module.url(..., subdirectory: "Demucs")` — the `.copy` keeps the
  folder name, not the `Fixtures/` prefix.
