# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Gabox's Mel-Band RoFormer vocal model FV4 (vocals; the instrumental is mix − vocals) →
stems-mel_roformer_fv4-float32.aimodel, built locally from the pinned Hugging Face revision and
installed for this user only.

    uv run Tools/export_melroformer_fv4.py [--msst <checkout>] [--install] [--check] [--taps] [--precision float32|float16] [--keep]
        [--cache ~/.cache/stems-fv4]

LICENCE UNKNOWN. GaboxR67/MelBandRoformers carries no licence and no model card, so the asset is
NEVER published: not to arraypress on Hugging Face, not in a release. It is rebuilt from the
checkpoint on each machine that wants it, pinned by the sha256 sums below, for personal use.

FV4 runs with `voc_gabox.yaml` (the repo has no FV4-specific YAML; python-audio-separator's
models.json maps `mel_band_roformer_vocals_fv4_gabox.ckpt` to `config_mel_band_roformer_vocals_gabox.yaml`,
byte-identical to it): dim 384, depth 6, 60 mel bands, one stem (target Vocals), chunk 352,800,
hop 441. The YAML's `inference.num_overlap: 1` is no overlap at all — and with MSST's fade
window it zeroes one sample at every chunk boundary (0/0 → nan → 0) — so the Swift side defaults to
8, the overlap the community runs FV4 at (UVR's and audio-separator's MDX-C/RoFormer "overlap" is
this same `num_overlap`: step = chunk / overlap). See `RoFormerSeparator.Configuration.melVocalsFV4`.

The checkpoint is deleted from the cache after a successful export unless `--keep`; the built
asset stays in Tools/exports (and Application Support with `--install`).
"""
import argparse, hashlib, os, subprocess, sys, urllib.request
from pathlib import Path

REPO = "GaboxR67/MelBandRoformers"
REVISION = "7860d31d8cc1c73b46c1cbdc2b497210c97478ae"   # the repo's commit, 2026-06-03
FILES = {
    "melbandroformers/vocals/voc_fv4.ckpt": "1a9657de5fd3ed87ad4fd1a9d2069743ecb33424836973ad0f3288e2a64e90bc",
    "melbandroformers/vocals/voc_gabox.yaml": "32419582fa8c313199ab49be8f5cb2b5e3860769ca045b4788a960d72140cd39",
}
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "stems-fv4"))
ap.add_argument("--msst", default=None, help="ZFTurbo/Music-Source-Separation-Training checkout (else $MSST_DIR or Tools/_ref/mss)")
ap.add_argument("--install", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--taps", action="store_true")
ap.add_argument("--keep", action="store_true", help="keep the 913 MB checkpoint in the cache afterwards")
ap.add_argument("--out", default=str(HERE / "exports"))
ap.add_argument("--precision", choices=["float32", "float16"], default="float32")
args = ap.parse_args()

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

cache = Path(args.cache).expanduser(); cache.mkdir(parents=True, exist_ok=True)
for remote, want in FILES.items():
    path = cache / Path(remote).name
    if not path.exists() or sha256(path) != want:
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}"
        print(f"fetching {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "fleet-check/1.0"})
        with urllib.request.urlopen(req) as r, open(str(path) + ".part", "wb") as f:
            while block := r.read(1 << 20): f.write(block)
        os.replace(str(path) + ".part", path)
    got = sha256(path)
    if got != want: sys.exit(f"{path.name}: sha256 {got}, expected {want} — refusing to export")
    print(f"{path.name}: sha256 ok", flush=True)

msst = args.msst or os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss")
cmd = ["uv", "run", str(HERE / "export_roformer.py"), "--model-type", "mel_band_roformer",
       "--config", str(cache / "voc_gabox.yaml"), "--checkpoint", str(cache / "voc_fv4.ckpt"),
       "--msst", msst, "--out", args.out, "--name", "mel_roformer_fv4",
       "--license", "unknown (personal use only; do not redistribute)",
       "--author", "weights voc_fv4 by Gabox (GaboxR67/MelBandRoformers; no licence declared)"]
cmd += ["--precision", args.precision]
cmd += [f for f, on in (("--install", args.install), ("--check", args.check), ("--taps", args.taps)) if on]
status = subprocess.call(cmd)
if status == 0 and not args.keep:
    (cache / "voc_fv4.ckpt").unlink(missing_ok=True)
    print(f"removed the checkpoint from {cache} (--keep keeps it)", flush=True)
sys.exit(status)
