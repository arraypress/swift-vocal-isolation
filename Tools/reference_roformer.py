# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy", "einops", "rotary-embedding-torch", "beartype", "ml_collections", "omegaconf", "pyyaml", "soundfile", "librosa", "tqdm", "loralib"]
# ///
"""Upstream references for the BS-RoFormer parity tests (`RoFormerTests`), any checkpoint.

    uv run Tools/reference_roformer.py --config <yaml> --checkpoint <ckpt> --refs <dir> name=clip.wav[@start+seconds] …

For each clip, upstream's `demix` (MSST `utils/model_utils.py`, generic mode, float32 on the CPU)
runs on the clip and writes `<refs>/<name>/`:
  audio_44k.wav       the clip as the model heard it (float32, stereo, 44.1 kHz)
  stems.f32           demix's output, [stems][2][samples]
  chunks/NN_in.f32    every chunk the model was called on, [2][chunk] — captured by a forward hook,
  chunks/NN_out.f32   and what the model returned for it, [stems][2][chunk]
Point `STEMS_ROFORMER_REFS` (four stems) or `STEMS_ROFORMER_SW_REFS` (six) at `<refs>` and run
`swift test --filter RoFormerTests`.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--checkpoint", required=True); ap.add_argument("--refs", required=True)
ap.add_argument("--msst", default=os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss"))
ap.add_argument("clips", nargs="+")
args = ap.parse_args()
sys.path.insert(0, args.msst)
from utils.settings import get_model_from_config
from utils.model_utils import demix

model, config = get_model_from_config("bs_roformer", args.config)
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
    res = demix(config, model, y, torch.device("cpu"), "bs_roformer")
    stems = np.stack([res[k] for k in config.training.instruments]).astype(np.float32)
    stems.tofile(out / "stems.f32")
    for i, (x, o) in enumerate(calls):
        for j in range(x.shape[0]):                               # a batch holds batch_size chunks
            n = f"{i * x.shape[0] + j:02d}"
            x[j].numpy().astype(np.float32).tofile(out / "chunks" / f"{n}_in.f32")
            o[j].numpy().astype(np.float32).tofile(out / "chunks" / f"{n}_out.f32")
    print(f"{name}: {y.shape[1]} samples, {sum(x.shape[0] for x, _ in calls)} chunks, stems {list(config.training.instruments)} → {out}", flush=True)
