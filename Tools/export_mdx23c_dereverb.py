# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy<2.4", "coremltools==9.0", "ml_collections", "pyyaml"]
# ///
"""MDX23C De-Reverb by aufr33 & jarredou (a vocal's dry part and its reverb) →
stems-mdx23c-dereverb-float16.mlpackage, the Core ML package `DeReverb` runs, built locally from
the sha256-pinned checkpoint and installed for this user only.

    uv run Tools/export_mdx23c_dereverb.py [--install] [--compare old.mlpackage] [--keep]
        [--cache ~/.cache/stems-dereverb-mdx23c] [--msst <checkout>]

LICENCE UNKNOWN. aufr33 and jarredou released `dereverb_mdx23c_sdr_6.9096.ckpt` (UVR and
python-audio-separator call it `MDX23C-De-Reverb-aufr33-jarredou.ckpt`; the two are the same
bytes) with no licence, and the original release is gone: the copy fetched here is the one
python-audio-separator mirrors in its `model-configs` release, pinned by the sha256 that project
itself records. python-audio-separator's MIT covers its code, not these weights. So the package is
NEVER published — not to arraypress on Hugging Face, not in a release — and `stems` never
downloads it: each machine that wants it rebuilds it here, for personal use.

The network is MDX23C (TFC-TDF-UNet v3) with the same audio settings as UVR's InstVoc model, so
`DeReverb` shares `VocalIsolator`'s STFT and Core ML wrapper: input `spec` [1, 4, 4096, 256]
(L re, L im, R re, R im; n_fft 8192, hop 1024, 261,120 samples) → [1, 8, 4096, 256], stem 0
`dry` then stem 1 `No dry` (the reverb), 4 channels each. The core is `export_mdx.py`'s cut,
asserted equal to upstream's `model(chunk)` before conversion, then converted with coremltools in
float16 (the 2026-07 package this replaces was the same: TorchScript, float16, 224 MB). Given
`--compare`, an older Core ML package is run on the same input to show it is this network.

The checkpoint is deleted from the cache after a successful export unless `--keep`.
"""
import argparse, hashlib, os, shutil, sys, time, urllib.request
from pathlib import Path

URL = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
CHECKPOINT = "MDX23C-De-Reverb-aufr33-jarredou.ckpt"
CONFIG = "config_dereverb_mdx23c.yaml"
FILES = {   # python-audio-separator's audio_separator/model-checksums.json records the same sums
    CHECKPOINT: "eae2471b707758d74db38ac1b1d5800e12f57c4e9d1ebbb2faf004b8e086e914",
    CONFIG: "a0cf11216913ab8941afb96fa7ab333390d1740b4a74a5d2f4b81ca8a218c756",
}
NAME = "stems-mdx23c-dereverb-float16.mlpackage"
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "stems-dereverb-mdx23c"))
ap.add_argument("--msst", default=os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss"))
ap.add_argument("--compare", help="an older Core ML package, run on the same input")
ap.add_argument("--install", action="store_true")
ap.add_argument("--keep", action="store_true", help="keep the 448 MB checkpoint in the cache afterwards")
ap.add_argument("--out", default=str(HERE / "exports"))
args = ap.parse_args()

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

cache = Path(args.cache).expanduser(); cache.mkdir(parents=True, exist_ok=True)
for name, want in FILES.items():
    path = cache / name
    if not path.exists() or sha256(path) != want:
        print(f"fetching {URL}{name}", flush=True)
        req = urllib.request.Request(URL + name, headers={"User-Agent": "fleet-check/1.0"})
        with urllib.request.urlopen(req) as r, open(str(path) + ".part", "wb") as f:
            while block := r.read(1 << 20): f.write(block)
        os.replace(str(path) + ".part", path)
    got = sha256(path)
    if got != want: sys.exit(f"{name}: sha256 {got}, expected {want} — refusing to export")
    print(f"{name}: sha256 ok", flush=True)

import numpy as np, torch, yaml
from ml_collections import ConfigDict
sys.path.insert(0, args.msst)
from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net

config = ConfigDict(yaml.load(open(cache / CONFIG), Loader=yaml.FullLoader))   # the YAML has a !!python/tuple
assert list(config.training.instruments) == ["dry", "No dry"] and config.training.target_instrument is None
assert (config.audio.n_fft, config.audio.hop_length, config.audio.chunk_size, config.audio.dim_f) == (8192, 1024, 261_120, 4096), "DeReverb's fixed STFT"
model = TFC_TDF_net(config)
# weights_only: a checkpoint is a pickle, and this one came from the internet.
sd = torch.load(cache / CHECKPOINT, map_location="cpu", weights_only=True)
for key in ("state", "state_dict"):
    if isinstance(sd, dict) and key in sd: sd = sd[key]
print("load:", model.load_state_dict(sd), flush=True)
model.eval()
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)


class Core(torch.nn.Module):
    """Upstream's forward from after the STFT to before the inverse STFT (export_mdx.py's cut)."""
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, spec):
        n = self.net
        mix = x = n.cac2cws(spec)
        first = x = n.first_conv(x)
        x = x.transpose(-1, -2)
        skips = []
        for block in n.encoder_blocks:
            x = block.tfc_tdf(x); skips.append(x); x = block.downscale(x)
        x = n.bottleneck_block(x)
        for block in n.decoder_blocks:
            x = block.upscale(x); x = torch.cat([x, skips.pop()], 1); x = block.tfc_tdf(x)
        x = x.transpose(-1, -2) * first
        x = n.final_conv(torch.cat([mix, x], 1))
        return n.cws2cac(x)


core = Core(model).eval()
L = int(config.audio.chunk_size)
torch.manual_seed(0)
chunk = torch.randn(1, 2, L) * 0.1
with torch.no_grad():
    spec = model.stft(chunk)
    stems = core(spec)
    b, c, f, t = stems.shape
    ours = model.stft.inverse(stems.reshape(b, model.num_target_instruments, -1, f, t))
    theirs = model(chunk)
print(f"spec {tuple(spec.shape)} → stems {tuple(stems.shape)}", flush=True)
print(f"core + iSTFT vs model(chunk): max |diff| {(ours - theirs).abs().max():.2e}", flush=True)
assert tuple(spec.shape) == (1, 4, 4096, 256) and tuple(stems.shape) == (1, 8, 4096, 256)
assert torch.equal(ours, theirs)

import coremltools as ct

def snr(ref, got):
    ref = ref.astype(np.float64); d = ref - got.astype(np.float64)
    return 10 * np.log10((ref ** 2).sum() / max((d ** 2).sum(), 1e-300))

def predict(package):
    out = package.predict({"spec": spec.numpy()})
    return np.asarray(next(iter(out.values())), dtype=np.float32)

t0 = time.time()
with torch.no_grad():
    traced = torch.jit.trace(core, spec, check_trace=False)
mlmodel = ct.convert(
    traced,
    inputs=[ct.TensorType(name="spec", shape=tuple(spec.shape), dtype=np.float32)],
    outputs=[ct.TensorType(name="stems", dtype=np.float32)],
    convert_to="mlprogram",
    compute_precision=ct.precision.FLOAT16,
    minimum_deployment_target=ct.target.macOS15,
)
mlmodel.author = ("Kim & Lee — TFC-TDF-UNet v3 (MDX23C); implementation ZFTurbo (MIT); weights MDX23C De-Reverb "
                  "(dereverb_mdx23c_sdr_6.9096) by aufr33 & jarredou, no licence declared; Core ML export by VocalIsolation")
mlmodel.license = "unknown (personal use only; do not redistribute)"
mlmodel.short_description = ("MDX23C de-reverb: spec [1,4,4096,256] (L re, L im, R re, R im; n_fft 8192, hop 1024, "
                             "261,120 samples) → stems [1,8,4096,256] (dry ×4, reverb ×4). STFT, chunking and iSTFT in the host.")
dest = Path(args.out) / NAME; dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists(): shutil.rmtree(dest)
mlmodel.save(str(dest))
print(f"saved {dest} ({sum(p.stat().st_size for p in dest.rglob('*')) / 1e6:.0f} MB) in {time.time() - t0:.0f} s", flush=True)

ref = stems.numpy()
mine = predict(ct.models.MLModel(str(dest)))
print(f"check: package vs torch float32: SNR {snr(ref, mine):.1f} dB, max |diff| {np.abs(mine - ref).max():.3e}", flush=True)
if args.compare:
    old = predict(ct.models.MLModel(args.compare))
    print(f"compare: {Path(args.compare).name} vs torch {snr(ref, old):.1f} dB, vs this package {snr(mine, old):.1f} dB", flush=True)

if args.install:
    target = Path.home() / "Library/Application Support/stems" / NAME
    if target.exists(): shutil.rmtree(target)
    shutil.copytree(dest, target); print(f"installed {target}", flush=True)
if not args.keep:
    (cache / CHECKPOINT).unlink(missing_ok=True)
    print(f"removed the checkpoint from {cache} (--keep keeps it)", flush=True)
