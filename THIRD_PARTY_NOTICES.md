# Third-party notices

VocalIsolation's code is MIT (see [LICENSE](LICENSE)). It ports, or its `Tools/` export, work by
others; their terms are below. No model weights are bundled with this package.

## Architectures and reference code

- **BS-RoFormer and Mel-Band RoFormer** — implementation by Phil Wang (lucidrains),
  [github.com/lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer), MIT,
  Copyright (c) 2023 Phil Wang. Papers: Lu, Wang, Kong, Hung, *Music Source Separation with
  Band-Split RoPE Transformer* (ICASSP 2024); Wang, Lu, Won, *Mel-Band RoFormer for Music Source
  Separation* (arXiv 2310.01809, 2023), both ByteDance.
- **Music-Source-Separation-Training** — Roman Solovyev (ZFTurbo),
  [github.com/ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training),
  MIT, Copyright (c) 2024 Roman Solovyev (ZFTurbo). The model code the exporters load, and the
  `demix` chunking `RoFormerSeparator` reproduces.
- **Hybrid Transformer Demucs** — Meta, [github.com/facebookresearch/demucs](https://github.com/facebookresearch/demucs), MIT.
- **MDX23C / TFC-TDF-UNet v3** — Kim & Lee; UVR (Ultimate Vocal Remover), MIT.

## Weights

| asset | weights | licence | how it reaches a Mac |
|---|---|---|---|
| `stems-bs_roformer-float32.aimodel` | ZFTurbo's MUSDB18 BS-RoFormer | MIT | published (arraypress/stems-roformer) |
| `stems-htdemucs*-float32.aimodel` | Meta's htdemucs / htdemucs_ft | MIT | published (arraypress/stems-demucs) |
| `stems-mdx23c-instvoc-float16.aimodel` | UVR's MDX23C-8KFFT-InstVoc_HQ | MIT | published (arraypress/stems-mdx) |
| `stems-bs_roformer_sw-float32.aimodel` | `BS-Rofo-SW-Fixed` by jarredou (FractalSurfer mirror) | **none declared** | built locally only: `Tools/export_roformer_sw.py` |
| `stems-mel_roformer_fv4-float32.aimodel` | `voc_fv4` by Gabox ([GaboxR67/MelBandRoformers](https://huggingface.co/GaboxR67/MelBandRoformers)) | **none declared** | built locally only: `Tools/export_melroformer_fv4.py` |

The two community checkpoints carry no licence, so their assets are for **personal use only**:
they are never uploaded, never published in a release and never downloaded by the `stems` CLI.
Each user rebuilds them from the original checkpoint, pinned by sha256, on their own Mac.
