# VocalIsolation

On-device **vocal / instrumental separation** for Swift — split a song into a
clean vocal stem and its instrumental, entirely on-device (no cloud, no upload).
MDX-Net runs in Core AI (`MDXSeparator`) or Core ML (`VocalIsolator`); the
STFT/ISTFT and chunked overlap-add run on Accelerate/vDSP.

```swift
import VocalIsolation

let separator = try await MDXSeparator(contentsOf: assetURL)   // stems-mdx23c-instvoc-float16.aimodel
let stems = try await separator.separate(contentsOf: songURL)
try VocalIsolator.writeWAV(stems.vocal,        sampleRate: stems.sampleRate, to: vocalURL)
try VocalIsolator.writeWAV(stems.instrumental, sampleRate: stems.sampleRate, to: instURL)
```

## Two things it's for

- **Lyric captions** — feed `stems.vocal` to a speech recognizer (e.g. Whisper).
  On a dense mix the raw track gives a recognizer garbage; the isolated vocal
  gives real lyrics.
- **Acapella / producer tool** — keep the stems. `vocal` is the lead/backing
  vocal; `instrumental` is the residual (`mix − vocal`), so `vocal +
  instrumental == mix`.

## How it works

`VocalIsolator` operates on 44.1 kHz stereo (mono is duplicated; other rates are
resampled in and back). It processes the song in ~5.9 s chunks with 50 % overlap
and a Hann crossfade:

```
audio → STFT (vDSP, n_fft 8192) → MDX-Net (Core ML) → ISTFT (vDSP) → overlap-add
```

The STFT/ISTFT reproduce the model's PyTorch transform bit-for-bit (verified
against golden fixtures), and the full pipeline matches the reference within
noise. Roughly **5× faster than real time** on Apple Silicon (a 3–4 min song in
under a minute).

## The model

UVR's **MDX23C-8KFFT-InstVoc_HQ** (MDX23C, MIT — credit
[UVR](https://github.com/anjok07/ultimatevocalremovergui)), 112 M parameters, 44.1 kHz,
two stems (vocal, instrumental). It is **not bundled**; it comes in two forms:

| | `MDXSeparator` — Core AI, float16 | `VocalIsolator` — Core ML, 8-bit |
|---|---|---|
| file | `stems-mdx23c-instvoc-float16.aimodel`, 214 MB | `mdx_net.mlpackage`, 107 MB |
| one chunk vs torch float32 | 62.6 dB | 35.3 dB |
| vocal vs the Python reference (test) | 46.9 dB | > 30 dB |
| a 30 s mix | 3.0 s | 6.9 s |
| vocal / instrumental SDR, 3 mixes with a known vocal | same to 0.01 dB | baseline |

All measured on this machine (macOS 27, Apple silicon). The Core AI asset is made from the
original checkpoint by `Tools/export_mdx.py` (`--precision float16`); the run proves the
exported network equals upstream's `model(chunk)` exactly, and that the old package is this
network at 8 bits (35 dB to it — a different network would be near 0). Repeated Core AI runs
are bit-for-bit identical.

**Quality note:** MDX-Net is strong on pop / hip-hop / EDM / most vocal-forward
music. Very dense rock/metal (walls of distorted guitar overlapping the vocal
band) is its ceiling — for a no-compromise result there, a Mel-Band Roformer is
higher quality, at a much larger model and a harder Core ML conversion.

## Four stems: Hybrid Transformer Demucs

`DemucsSeparator` runs Meta's HTDemucs (`htdemucs`, MIT, 42M parameters) on Core AI and returns
drums, bass, other and vocals. The MDX model above stays the better vocal/instrumental split;
Demucs is for the stems it cannot give — a bass or drum stem for transcription, for instance.

```swift
let separator = try await DemucsSeparator(contentsOf: assetURL)      // stems-htdemucs-float32.aimodel
let stems = try await separator.separate(channels, sampleRate: 44_100)
stems["bass"]   // [[Float]] (L, R), in DemucsSeparator.sources order under stems.stems
```

**How it is applied is upstream's, line for line.** Core AI has no STFT and no variance op, so
the asset holds the network between the complex spectrogram and the mask at the model's
7.8-second training segment, and Swift does the rest exactly as `demucs.api.Separator` and
`apply_model` do: the global normalisation by the mono mix, chunks at a 75% stride, the
triangular overlap-add weights, the centred padding of the last chunk and its centre trim, and
the per-segment statistics the model computes on its input. Random shifts (`shifts=1` upstream)
are off: they make upstream itself non-deterministic, and parity needs a fixed answer.

Held to upstream's Python (`Tools/export_demucs.py` writes the references, `DemucsTests` reads
them from `STEMS_DEMUCS_REFS`):

| stage | result |
|---|---|
| the network from spectrogram to mask | asserted equal to `model(mix)` before export |
| STFT and inverse STFT | 154 dB PSNR against torch |
| one training segment through Core AI (GPU) | 136–147 dB against upstream's output |
| every one of 63 chunks of a 6-minute mix | worst stem 110 dB |
| whole clips end to end, 10 s and 6 min | 127–148 dB on every stem |

So the stems are upstream's to the float noise floor. The asset is published at
[huggingface.co/arraypress/stems-demucs](https://huggingface.co/arraypress/stems-demucs) (168 MB);
`uv run Tools/export_demucs.py --install` rebuilds it from the upstream checkpoint.

**The fine-tuned bag, `htdemucs_ft`.** Four models, one fine-tuned per stem, about one dB better
on MUSDB and four times the compute. The same code path: `stems-htdemucs_ft-float32.aimodel`
(673 MB, same repo) carries four entry points and `DemucsSeparator` takes stem k from model k, as
upstream's one-hot bag weights do. Each of the four is asserted equal to upstream before export;
segments 140–147 dB, whole clips 135–147 dB on every stem. The 6-minute mix takes 127 s verified
(2.9× realtime) against 73 s for `htdemucs`.

## Four stems, best quality: BS-RoFormer

`RoFormerSeparator` runs BS-RoFormer (Lu, Wang, Kong, Hung — ByteDance, ICASSP 2024; lucidrains'
implementation, MIT) with the four-stem weights ZFTurbo trained and released under MIT: MUSDB18
test average **9.65 dB** SDR (drums 11.6, vocals 11.1, bass 8.5, other 7.4), against about 9.0 for
`htdemucs_ft` and 8.0 for `htdemucs`. 132M parameters. In the CLI: `--engine roformer`.

The band-split transformer lives in `stems-bs_roformer-float32.aimodel` (528 MB) at the model's
485,100-sample chunk; the STFT (n_fft 2048, hop 441, periodic Hann, unnormalised, laid out per
frame as bin, channel, real/imaginary), the complex mask, the DC zeroing, the inverse and
upstream's `demix` — 50% step, reflect border, linear fades dropped on the first and last batch,
sum over count — run in Swift. The batches are replayed as upstream forms them, because the fade
rule is per batch.

| stage | result |
|---|---|
| the network from spectrogram to mask | asserted equal to `model(chunk)` before export |
| spectrogram layout, masked inverse | 155 dB, 151 dB against torch |
| each of 72 chunks through Core AI (GPU), 10 s and 6 min | 74–110 dB against upstream |
| whole clips end to end, 10 s and 6 min | 97–114 dB on every stem |

Lower than the convolutional models' 140 dB because eight layers of fp32 attention accumulate
GPU-versus-CPU rounding — a relative error of 1e-4 on the worst chunk, 1e-5 typical, far below
anything audible, and repeatable run to run. The same run-twice verification applies. Asset at
[huggingface.co/arraypress/stems-roformer](https://huggingface.co/arraypress/stems-roformer);
`Tools/export_roformer.py` rebuilds it from ZFTurbo's config and checkpoint.

## Six stems, local only: BS-RoFormer SW

`RoFormerSeparator(contentsOf:configuration: .sixStem)` runs the BS-RoFormer SW checkpoint
(`BS-Rofo-SW-Fixed`, 175M parameters, depth 12): bass, drums, other, vocals, **guitar, piano**.
MVSEP Multisong SDR bass 14.6, drums 14.1, other 8.7, vocals 11.3. **Its licence is unknown, so the
asset is never published** — `uv run Tools/export_roformer_sw.py --install` fetches the checkpoint
from the FractalSurfer mirror pinned by sha256, exports it with `export_roformer.py` and installs
`stems-bs_roformer_sw-float32.aimodel` (700 MB) for this user. Same Swift path as the four-stem
model at its own YAML values: chunk 588,800, hop 512, step 50%, batches of one.

Measured 2026-12-08 on four MUSDB18-HQ test tracks (whole-track SDR, SW's other = other + guitar +
piano): mean 11.19 dB against 10.09 for the four-stem BS-RoFormer, 8.73 `htdemucs_ft` and 8.57
`htdemucs`, ahead on every stem of every track. Parity: the converted graph 114–134 dB per layer
and 127.5 dB at the mask against torch; through Swift on the GPU, chunks 126–153 dB and whole
clips 96–125 dB SDR on every stem against upstream's `demix`.

## Vocals, local only: Mel-Band RoFormer FV4

`RoFormerSeparator(contentsOf:configuration: .melVocalsFV4)` runs Gabox's Mel-Band RoFormer vocal
model FV4 (`voc_fv4.ckpt` from [GaboxR67/MelBandRoformers](https://huggingface.co/GaboxR67/MelBandRoformers)
with its `voc_gabox.yaml`; 228M parameters, dim 384, depth 6, 60 mel bands) — community listening
rates it the fullest vocal, keeping the air other models cut. It predicts the vocal; the
separation adds `instrumental` = mix − vocal at the input's own rate (MSST's
`--extract_instrumental`), so `stems.sources` is `["vocals", "instrumental"]` and the two sum
back to the input. **No licence is declared, so the asset is never published** —
`uv run Tools/export_melroformer_fv4.py --install` fetches the checkpoint pinned by sha256 into
`~/.cache/stems-fv4`, exports it, installs `stems-mel_roformer_fv4-float32.aimodel` (914 MB) for
this user and deletes the checkpoint. Personal use only.

Mel-Band RoFormer differs from BS-RoFormer inside the graph only: the asset takes the same
'b t (f s c)' spectrogram and returns the mask in the same layout, gathering the mel bands'
overlapping bins before the band split and averaging the overlapping band masks back onto the
bins after (as gathers — Core AI has no accumulating scatter). Chunk 352,800, hop 441, batches of
one. **Overlap**: the YAML's `num_overlap: 1` is no overlap — upstream's fade window then zeroes
the samples at every chunk boundary — and FV4's users run it at 8–16 (UVR's "overlap" is this
`num_overlap`), so the default is **8**; `.melVocalsFV4.overlapping(16)` (or `(2)`, faster) changes
it. The cost is linear: at 8 every second of audio is in eight chunks.

Parity on a 20-second clip against MSST's `demix` at `num_overlap` 8 (CPU, float32): the converted
graph is bit-equal to `model(chunk)` and the asset's mask 110 dB against torch; through Swift on
the GPU, each of 34 chunks 124–143 dB and the whole clip 142 dB PSNR / 122 dB SDR.

**Skipping what has no voice** (1.6.0): `RoFormerSeparator(contentsOf:configuration:verifying:skipping: .standard)`
runs every eighth chunk first — at overlap 8 they tile the song — and then only the chunks within
two seconds of a tenth-of-a-second block where that first pass's vocal is above −60 dBFS. The
others count as chunks of silence, so where nothing is sung the vocal is exactly zero and the
instrumental exactly the mix. Every chunk that touches a voiced block runs, so the voiced regions
come out bit for bit as the full run makes them. Off by default (nil is upstream's `demix`); the
`stems` CLI turns it on for FV4. Measured on whole songs (unverified, so each chunk ran once): a trance track with no sung
vocal (6:19, 393 chunks) went from 892 s to **82 s** — 343 chunks never ran, and the vocal
differs from the full run's by −101 dBFS at most (instrumental 85 dB SDR); a vocal-heavy song
(Angels, 3:56, 250 chunks) from 422 s to 386 s, 19 chunks skipped, its 172 voiced seconds
identical and the rest within −105 dBFS.

**Test-time augmentation** (1.7.0): `RoFormerSeparator(contentsOf:configuration:…, augmenting: true)`
is MSST's `--use_tta` (`apply_tta` in `utils/model_utils.py`) for every RoFormer configuration:
`demix` runs on the mix, on the mix with its channels swapped and on the mix with its polarity
inverted; the second result is swapped back, the third subtracted, and the sum divided by three
(upstream's float32 steps in its order). Three times the model time. Under `skipping`, the gate
is decided once, on the plain mix's first pass, and the two augmented passes run exactly the
chunks it kept — so the voiced regions are the ungated average bit for bit and the rest is
silence, as without TTA. A `residual` (FV4's instrumental) is the input minus the averaged stems,
which is what MSST's `--extract_instrumental` writes after TTA: the outputs still sum to the
input. Off by default, and off is 1.6.0 bit for bit.
Parity against MSST's `apply_tta` (CPU, float32), through Swift on the GPU, verified: FV4 at
overlap 8 on two 15-second clips 127.6 and 100.6 dB SDR; SW on two 20-second clips 72–130 dB on
every stem. TTA moves FV4's vocal 37–38 dB SDR from the plain pass (the same in Swift and
upstream), SW's loud stems 27–42 dB. Time is 3.0× (unverified, alternating runs: SW 20 s
11.5 → 34.9 s, FV4 15 s 26.1 → 79.4 s).

**Speed** (measured 2026-12-08): the model, one chunk at a time on the GPU, is all of the time;
a 48 kHz input costs 0.3 s of resampling per eight minutes and the same chunks per second as
44.1 kHz. GPU time per chunk varies 2–3× with the laptop's thermal state, which is what made long
48 kHz tracks look slower. Batching chunks per GPU run was measured and rejected (no faster at
batch 2, wrong at batch 4: the attention outgrows 4 GiB), and FV4 in float16
(`--precision float16` in the exporters) is 1.4–1.7× faster but only 52–63 dB SDR from float32,
so float32 stays the default.

## De-reverb, local only: MDX23C De-Reverb, anvuew's BS-RoFormer De-Reverb, Mel-Band RoFormer De-Reverb/De-Echo

Three models take the room off an **isolated vocal**, each returning its dry part and what was taken
away; the two sum back to the input.

- **`DeReverb(modelURL:)`** runs aufr33 & jarredou's MDX23C De-Reverb (`dereverb_mdx23c_sdr_6.9096`,
  distributed by UVR and python-audio-separator as `MDX23C-De-Reverb-aufr33-jarredou.ckpt`; 112M
  parameters) through the same STFT, Core ML wrapper and 50 % Hann overlap-add as `VocalIsolator`
  — its audio settings are the InstVoc model's. `process(_:sampleRate:)` returns `dry` and
  `reverb` (= input − dry). Reverb only; delays mostly stay. **No licence is declared** and the
  original release is gone, so the package is never published: `uv run Tools/export_mdx23c_dereverb.py
  --install` fetches the checkpoint from python-audio-separator's mirror, pinned by the sha256 that
  project records, converts it with coremltools in float16 (224 MB,
  `stems-mdx23c-dereverb-float16.mlpackage`), installs it for this user and deletes the
  checkpoint. The 2026-07 `dereverb_net.mlpackage` this type was written against is the same
  network: on one input it is 42.1 dB SNR from torch float32 and 60.4 dB from the new export
  (the export itself 41.8 dB — float16).
- **`RoFormerSeparator(contentsOf:configuration: .melDereverbEcho)`** runs Sucial's Mel-Band
  RoFormer De-Reverb/De-Echo ([Sucial/Dereverb-Echo_Mel_Band_Roformer](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer)),
  the checkpoint its card recommends: `dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super`, a
  weight average of v2 (dry SDR 13.48) and the two big-reverb fine-tunes, so it removes small
  rooms, very large halls **and delays** in one pass (and most backing harmonies). Config
  `config_dereverb_echo_mbr_v2.yaml`: dim 256, depth 8, 60 mel bands, 113.9M parameters, chunk
  352,800, hop 441, num_overlap **4** (the YAML's), batch 1, one stem (`target_instrument: dry`);
  the separation adds `reverb` = input − dry (the YAML's `other`), so `stems.sources` is
  `["dry", "reverb"]`. `.overlapping(n)`, `verifying:` and `augmenting:` (TTA) apply as for every
  RoFormer. **The weights are CC BY-NC-SA 4.0** — non-commercial, credit Sucial, derivatives under
  the same licence — so the asset is never published: `uv run Tools/export_melroformer_dereverb_echo.py
  --install` fetches it pinned by revision and sha256 into `~/.cache/stems-dereverb-echo`,
  exports `stems-mel_roformer_dereverb_echo-float32.aimodel` (456 MB), installs it and deletes the
  checkpoint. Personal, non-commercial use only. Listened to on a produced trance vocal it is
  **aggressive**: it cuts harmonies and can damage an already-processed vocal — best for a dry
  recording with obvious echo.
- **`RoFormerSeparator(contentsOf:configuration: .bsDereverbAnvuew)`** runs anvuew's BS-RoFormer
  De-Reverb, the stereo one ([anvuew/dereverb_bs_roformer](https://huggingface.co/anvuew/dereverb_bs_roformer),
  `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`, 2026-02), first on
  [MVSEP's de-reverb leaderboard](https://mvsep.com/algorithms/46) as "DeReverb stereo" (SDR 22.50
  on its author's set; 8.80 on MVSEP's 27-track vocal-reverb set, behind only MVSEP's own model).
  Its `config.yaml`: plain BS-RoFormer, dim 256, depth 12, 62 bands, 51.0M parameters, chunk
  448,000, model hop **512**, num_overlap 2, batch **2**, one stem (`target_instrument:
  noreverb`, here `dry`); the separation adds `reverb` = input − dry. Its author notes it also
  takes out harmonies and effects off the centre. **The weights are GPL-3.0** (every anvuew
  de-reverb repo is: `dereverb_bs_roformer`, `dereverb_mel_band_roformer`, `dereverb_room`), so
  the asset is treated like the others and never published: `uv run
  Tools/export_bsroformer_dereverb_anvuew.py --install` fetches it pinned by revision (bd5c6b55)
  and sha256 into `~/.cache/stems-anvuew-dereverb`, exports
  `stems-bs_roformer_dereverb_anvuew-float32.aimodel` (205 MB), installs it and deletes the
  checkpoint.

Parity (2026-12-09), against MSST's `demix` at num_overlap 4 (CPU, float32), through Swift on
the GPU, on two clips of a real isolated vocal (15 s and 20 s): the asset's mask 127.5 dB against
torch; each of 30 chunks 121–147 dB PSNR; the clips 111.5 and 115.3 dB SDR. With TTA against
`apply_tta`: 113.4 and 116.5 dB (TTA itself moves the dry vocal 24 dB SDR from the plain pass,
the same in Swift and upstream). `DeReverb` with the new package reproduces the July Python
reference dry stem at 74.4 dB SNR, and dry + reverb is the input to float rounding.

anvuew's, the same way at num_overlap 2 (2026-12-09; 15-s and 20-s clips of the same vocal): the
asset's mask 112.1 dB against torch; chunks 118–158 dB PSNR; the clips 103.4 and 122.8 dB SDR;
TTA 104.7 and 126.2 dB (TTA moves the dry vocal 27–32 dB from the plain pass, the same in both).

## Lossy-rip restoration (Apollo) — checked 2026-12-09, not adopted

The question was whether restoring a 128–160 kbps rip (YouTube Opus/AAC) before separating it gives
better stems. The candidate was Apollo (Li & Luo, ICASSP 2025): a band-split GAN trained on music
through MP3 at 24–128 kbps, the only open restorer of codec damage across the whole band. Its
official weights (JusperLee/Apollo, CC BY-SA 4.0, 16.6 M params) and the community "Apollo universal"
checkpoint (feature_dim 384, 36.7 M params, no licence stated) were measured; the community vocal
checkpoint scored 7.9 dB SI-SDR on a full mix and was dropped. Not run: AudioSR (Apache-2.0 weights,
but a 6.2 GB 50-step diffusion model trained only on low-passed audio, which fills the missing band
and nothing else), A2SB (NVIDIA non-commercial), FlashSR (reportedly CC BY-NC).

`Tools/export_apollo.py` converts either checkpoint to one Core AI graph, audio [2, 441000] →
restored [2, 441000] at 44.1 kHz: the STFT (n_fft 882, which vDSP's FFT can't take) is a strided
convolution and the inverse a transposed one, with upstream's band split, six BSNet blocks and band
outputs verbatim in between. The conv STFT matches `model(chunk)` at 91.1 dB SNR (official; 71.0 dB
universal — float32 rounding, both on the GPU), the asset matches the torch core at 126.0 dB (both),
and whole 30-s clips of the official model through MSST-style chunking (10 s, overlap 2) match the
torch outputs at 60.9–119.3 dB. Official 75 MB float32, 2.9–4.1 s per 10-s chunk warm in Core AI's
Python runtime — about 1.1× realtime end to end with the overlap, on a busy M3 Max; universal
155 MB, 5.0 s per chunk.

Eight MUSDB18-HQ test excerpts (30 s from the middle of each), encoded at 128 kbps and decoded back,
scored against the lossless original. SI-SDR is higher-better; LSD (n_fft 2048, log10 power) lower:

| Input (mean of 8) | SI-SDR dB | LSD < 16 kHz | LSD 16–20 kHz | LSD > 20 kHz |
|---|---|---|---|---|
| Opus 128k (libopus; keeps up to 20.1 kHz) | **19.78** | **0.441** | **0.768** | 4.058 |
| + Apollo official | 17.31 | 0.747 | 1.032 | 1.284 |
| + Apollo universal | 18.44 | 0.593 | 0.989 | 1.348 |
| AAC 128k (Apple; cut at 17.8 kHz) | **20.91** | 0.585 | 4.105 | 4.576 |
| + Apollo official | 17.64 | **0.527** | **0.871** | 0.996 |
| + Apollo universal | 18.85 | 0.587 | 1.143 | 1.532 |
| + Apollo official above the cutoff only | 20.72 | 0.585 | 1.085 | 0.996 |
| MP3 128k (LAME; cut at 16.6 kHz) | **20.80** | 0.650 | 5.000 | 4.669 |
| + Apollo official | 17.57 | **0.566** | **0.857** | 0.952 |
| + Apollo official above the cutoff only | 20.43 | 0.639 | 0.877 | 0.952 |

Then what it was for: four stems (bs-roformer, `stems --stems 4`) from four of the excerpts, SDR
against MUSDB's own stems (the mean over vocals, drums, bass and other; vocals over the three
excerpts that have any):

| Separated from | Mean SDR dB |
|---|---|
| lossless | 12.57 |
| AAC 128k | 11.98 |
| AAC 128k + Apollo official | 11.15 |
| AAC 128k + Apollo above the cutoff only | 11.96 |
| Opus 128k | 11.96 |
| Opus 128k + Apollo official | 10.43 |

Apollo regenerates the whole spectrum, so it fills a cut band convincingly (LSD 16–20 kHz 4.1–5.0 →
0.86–0.87) but costs 2.5–3.3 dB SI-SDR in the band it should leave alone, and on Opus — which keeps
everything up to 20 kHz at these rates (a YouTube rip checked was Opus at 140 kbps, full band to
20 kHz) — it makes every audible measure worse. Splicing its output in above the measured cutoff
keeps the SI-SDR (−0.2 dB) and the band gain, but moves the stems by 0.02 dB: the 0.6 dB that
128 kbps costs separation is in-band codec damage, which Apollo does not undo. Nothing ships; the
script is kept. (The official weights' CC BY-SA would have allowed publishing the asset; the
universal checkpoint, with no licence, would have stayed local.)

## Requirements

macOS 27 (Core AI for Demucs; the MDX path alone needed only 26), Swift 6.2. Core ML, Core AI and Accelerate (system frameworks); no
external Swift dependencies. On-device — nothing leaves the device.

## Tests

```
swift test
```

The STFT/ISTFT tests run anywhere (bundled golden fixtures). The end-to-end
pipeline test is skipped unless a local model is present.

## License

MIT — see [LICENSE](LICENSE).

Bundled or downloaded models keep their own licences; see the notes above where a model is named,
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
