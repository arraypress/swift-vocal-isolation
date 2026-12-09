# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Sucial's Mel-Band RoFormer De-Reverb/De-Echo, the fused checkpoint (a vocal's dry part; the
reverb and echo are input − dry) → stems-mel_roformer_dereverb_echo-float32.aimodel, built locally
from the pinned Hugging Face revision and installed for this user only.

    uv run Tools/export_melroformer_dereverb_echo.py [--msst <checkout>] [--install] [--check] [--taps] [--keep]
        [--cache ~/.cache/stems-dereverb-echo]

LICENCE CC BY-NC-SA 4.0 (Sucial/Dereverb-Echo_Mel_Band_Roformer's model card): non-commercial, and
anything derived from the weights must carry the same licence and credit. So the asset is NEVER
published — not to arraypress on Hugging Face, not in a release — and the `stems` CLI never
downloads it: each machine that wants it rebuilds it from the checkpoint, pinned by the sha256
sums below, for personal, non-commercial use.

The checkpoint is the one the card recommends: `dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super`,
0.5 × v2 (dry SDR 13.48) + 0.25 × de_big_reverb + 0.25 × de_super_big_reverb, so it takes out
small rooms and very large reverbs, and delays (echo), in one pass. It shares
`config_dereverb_echo_mbr_v2.yaml` with those three: dim 256, depth 8, 60 mel bands, n_fft 2048,
hop 441, chunk 352,800, one stem (`target_instrument: dry`; the YAML's other instrument is
`other`), num_overlap 4, batch 1 — see `RoFormerSeparator.Configuration.melDereverbEcho`. Only
for vocals (the card says so): an isolated vocal in, its dry part out.

The checkpoint is deleted from the cache after a successful export unless `--keep`; the built
asset stays in Tools/exports (and Application Support with `--install`).
"""
import argparse, hashlib, os, subprocess, sys, urllib.request
from pathlib import Path

REPO = "Sucial/Dereverb-Echo_Mel_Band_Roformer"
REVISION = "9c83bf27196213e6107cf0de5ff2d06d56a46876"   # the repo's commit, 2024-12-28
CHECKPOINT = "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt"
CONFIG = "config_dereverb_echo_mbr_v2.yaml"
FILES = {
    CHECKPOINT: "1596b1063238f487d54a0510a8c92cb28c000c803a271dd618ac49efc99ef3f7",
    CONFIG: "fb26df515b5acc81aa0a281920decd849588d8d09171e9c20fb8cbd5d2efc120",
}
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "stems-dereverb-echo"))
ap.add_argument("--msst", default=None, help="ZFTurbo/Music-Source-Separation-Training checkout (else $MSST_DIR or Tools/_ref/mss)")
ap.add_argument("--install", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--taps", action="store_true")
ap.add_argument("--keep", action="store_true", help="keep the 456 MB checkpoint in the cache afterwards")
ap.add_argument("--out", default=str(HERE / "exports"))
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
       "--config", str(cache / CONFIG), "--checkpoint", str(cache / CHECKPOINT),
       "--msst", msst, "--out", args.out, "--name", "mel_roformer_dereverb_echo",
       "--license", "CC BY-NC-SA 4.0 (non-commercial; derivatives share alike; do not redistribute)",
       "--author", "weights dereverb_echo_mbr_fused (v2 + big + super big reverb) by Sucial (SUC-DriverOld), huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer, CC BY-NC-SA 4.0"]
cmd += [f for f, on in (("--install", args.install), ("--check", args.check), ("--taps", args.taps)) if on]
status = subprocess.call(cmd)
if status == 0 and not args.keep:
    (cache / CHECKPOINT).unlink(missing_ok=True)
    print(f"removed the checkpoint from {cache} (--keep keeps it)", flush=True)
sys.exit(status)
