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
| `stems-mdx23c-dereverb-float16.mlpackage` | MDX23C De-Reverb (`dereverb_mdx23c_sdr_6.9096`, a.k.a. `MDX23C-De-Reverb-aufr33-jarredou.ckpt`) by aufr33 & jarredou, fetched from [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)'s mirror | **none declared** | built locally only: `Tools/export_mdx23c_dereverb.py` |
| `stems-mel_roformer_dereverb_echo-float32.aimodel` | `dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super` by Sucial / SUC-DriverOld ([Sucial/Dereverb-Echo_Mel_Band_Roformer](https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer)) | **CC BY-NC-SA 4.0** | built locally only: `Tools/export_melroformer_dereverb_echo.py` |
| `stems-bs_roformer_dereverb_anvuew-float32.aimodel` | `dereverb_bs_roformer_anvuew_sdr_22.5050` ("DeReverb stereo") by anvuew ([anvuew/dereverb_bs_roformer](https://huggingface.co/anvuew/dereverb_bs_roformer)) | **GPL-3.0** | built locally only: `Tools/export_bsroformer_dereverb_anvuew.py` |

The three community checkpoints that carry no licence (SW, FV4, MDX23C De-Reverb) are for
**personal use only**. Sucial's de-reverb/de-echo weights are **CC BY-NC-SA 4.0**
(<https://creativecommons.org/licenses/by-nc-sa/4.0/>): non-commercial use only, with credit to
Sucial, and anything made from them — the converted asset included — under the same licence. anvuew's de-reverb weights are
**GPL-3.0** (<https://www.gnu.org/licenses/gpl-3.0.html>): copyleft — whatever is distributed
from them carries the GPL. So none of these five assets is ever uploaded, published in a release or downloaded by the `stems`
CLI: each user rebuilds them from the original checkpoint, pinned by sha256, on their own Mac.
The MDX23C De-Reverb's original GitHub release is gone; python-audio-separator's MIT licence
covers its code, not the weights it mirrors.
