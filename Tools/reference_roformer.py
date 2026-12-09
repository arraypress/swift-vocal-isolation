# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy", "einops", "rotary-embedding-torch", "beartype", "ml_collections", "omegaconf", "pyyaml", "soundfile", "librosa", "tqdm", "loralib"]
# ///
"""Upstream references for the RoFormer parity tests (`RoFormerTests`), any checkpoint.

    uv run Tools/reference_roformer.py --config <yaml> --checkpoint <ckpt> --refs <dir> name=clip.wav[@start+seconds] …
        [--model-type bs_roformer|mel_band_roformer] [--num-overlap N] [--tta]

For each clip, upstream's `demix` (MSST `utils/model_utils.py`, generic mode, float32 on the CPU)
runs on the clip and writes `<refs>/<name>/`:
  audio_44k.wav       the clip as the model heard it (float32, stereo, 44.1 kHz)
  stems.f32           demix's output, [stems][2][samples]
  chunks/NN_in.f32    every chunk the model was called on, [2][chunk] — captured by a forward hook,
  chunks/NN_out.f32   and what the model returned for it, [stems][2][chunk]
  stems_tta.f32       with --tta: MSST's `apply_tta` over demix's output (`inference.py --use_tta`:
                      + the channel-swapped mix's stems swapped back, − the inverted mix's, ÷ 3)
Point `STEMS_ROFORMER_REFS` (four stems) or `STEMS_ROFORMER_SW_REFS` (six) or `STEMS_MEL_ROFORMER_FV4_REFS` (Mel-Band FV4, written with
`--model-type mel_band_roformer --num-overlap 8`, the Swift default) at `<refs>` and run
`swift test --filter RoFormerTests`. `--num-overlap` overrides the YAML's `inference.num_overlap`.
A target-instrument model (FV4) writes only its target: stems.f32 is [1][2][samples].
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--checkpoint", required=True); ap.add_argument("--refs", required=True)
ap.add_argument("--msst", default=os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss"))
ap.add_argument("--model-type", default="bs_roformer", choices=["bs_roformer", "mel_band_roformer"])
ap.add_argument("--num-overlap", type=int, default=None)
ap.add_argument("--tta", action="store_true", help="also write stems_tta.f32 (MSST --use_tta)")
ap.add_argument("clips", nargs="+")
args = ap.parse_args()
sys.path.insert(0, args.msst)
from utils.settings import get_model_from_config
from utils.model_utils import demix, prefer_target_instrument, apply_tta

model, config = get_model_from_config(args.model_type, args.config)
if args.num_overlap: config.inference.num_overlap = args.num_overlap
sd = torch.load(args.checkpoint, map_location="cpu")
for key in ("state", "state_dict"):
    if key in sd: sd = sd[key]
print("load:", model.load_state_dict(sd, strict=True), flush=True)
model.eval()
calls = []
model.register_forward_hook(lambda m, inp, out: calls.append((inp[0].detach().clone(), out.detach().clone())))

for spec in args.clips:
    name, _, source = spec.partition("=")
    path, _, window = source.partition("@")
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 44100, f"{path}: {sr} Hz; resample to 44.1 kHz first"
    if window:
        start, _, seconds = window.partition("+")
        y = y[int(float(start) * sr):int((float(start) + float(seconds)) * sr)]
    y = np.ascontiguousarray(y[:, :2].T)
    out = Path(args.refs) / name; (out / "chunks").mkdir(parents=True, exist_ok=True)
    sf.write(out / "audio_44k.wav", y.T, sr, subtype="FLOAT")
    y = sf.read(out / "audio_44k.wav", dtype="float32", always_2d=True)[0].T   # exactly what Swift will read
    calls.clear()
    res = demix(config, model, y, torch.device("cpu"), args.model_type)
    stems = np.stack([res[k] for k in prefer_target_instrument(config)]).astype(np.float32)
    stems.tofile(out / "stems.f32")
    k = 0                                                         # running: the last batch may be short
    for x, o in calls:
        for j in range(x.shape[0]):                               # a batch holds batch_size chunks
            n = f"{k:02d}"; k += 1
            x[j].numpy().astype(np.float32).tofile(out / "chunks" / f"{n}_in.f32")
            o[j].numpy().astype(np.float32).tofile(out / "chunks" / f"{n}_out.f32")
    print(f"{name}: {y.shape[1]} samples, {sum(x.shape[0] for x, _ in calls)} chunks, stems {list(prefer_target_instrument(config))}, num_overlap {config.inference.num_overlap} → {out}", flush=True)
    if args.tta:   # inference.py: apply_tta(config, model, mix, waveforms_orig, device, model_type, bigshifts)
        tta = apply_tta(config, model, y, {k: v.copy() for k, v in res.items()}, torch.device("cpu"), args.model_type, bigshifts=1)
        np.stack([tta[k] for k in prefer_target_instrument(config)]).astype(np.float32).tofile(out / "stems_tta.f32")
