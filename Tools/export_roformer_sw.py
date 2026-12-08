# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""BS-RoFormer SW (six stems: bass, drums, other, vocals, guitar, piano) → stems-bs_roformer_sw-float32.aimodel,
built locally from the pinned Hugging Face mirror and installed for this user only.

    uv run Tools/export_roformer_sw.py [--msst <checkout>] [--install] [--check] [--taps] [--precision float32|float16] [--cache ~/.cache/stems-sw]

LICENCE UNKNOWN. The checkpoint (jarredou's `BS-Rofo-SW-Fixed`, mirrored byte for byte at
FractalSurfer/BS-RoFormer-SW-6stem after the original account was deleted) declares no licence,
so the asset is NEVER published: not to arraypress on Hugging Face, not in a release. It is
rebuilt from the mirror on each machine that wants it, pinned by the sha256 sums below.

The network is plain BS-RoFormer (dim 256, depth 12, 62 bands, mask MLP ×4), so the export is
`export_roformer.py`'s, unchanged; the YAML's values the Swift side must mirror are in
`RoFormerSeparator.Configuration.sixStem` — chunk 588,800, model hop 512 (the YAML's
`audio.hop_length: 441` is unused, as its own comment says), num_overlap 2, batch_size 1.
"""
import argparse, hashlib, os, subprocess, sys, urllib.request
from pathlib import Path

REPO = "FractalSurfer/BS-RoFormer-SW-6stem"
REVISION = "2b98254b19bdab07ce225d884ec4aa9dd8aafce1"   # the mirror's commit, 2026-10-05
FILES = {
    "BS-Rofo-SW-Fixed.ckpt": "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
    "BS-Rofo-SW-Fixed.yaml": "f9fada9f94e5ba2d2e4600196299459294bc5f532b314c209cc156ac63e4329b",
}
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "stems-sw"))
ap.add_argument("--msst", default=None, help="ZFTurbo/Music-Source-Separation-Training checkout (else $MSST_DIR or Tools/_ref/mss)")
ap.add_argument("--install", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--taps", action="store_true")
ap.add_argument("--out", default=str(HERE / "exports"))
ap.add_argument("--precision", choices=["float32", "float16"], default="float32")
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
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        print(f"fetching {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "fleet-check/1.0"})
        with urllib.request.urlopen(req) as r, open(str(path) + ".part", "wb") as f:
            while block := r.read(1 << 20): f.write(block)
        os.replace(str(path) + ".part", path)
    got = sha256(path)
    if got != want: sys.exit(f"{name}: sha256 {got}, expected {want} — refusing to export")
    print(f"{name}: sha256 ok", flush=True)

msst = args.msst or os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss")
cmd = ["uv", "run", str(HERE / "export_roformer.py"), "--config", str(cache / "BS-Rofo-SW-Fixed.yaml"),
       "--checkpoint", str(cache / "BS-Rofo-SW-Fixed.ckpt"), "--msst", msst, "--out", args.out, "--name", "bs_roformer_sw",
       "--license", "unknown (local use only; do not redistribute)",
       "--author", "weights BS-Rofo-SW-Fixed (jarredou; licence unknown), via the FractalSurfer mirror"]
cmd += ["--precision", args.precision]
cmd += [f for f, on in (("--install", args.install), ("--check", args.check), ("--taps", args.taps)) if on]
sys.exit(subprocess.call(cmd))
