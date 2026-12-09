# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""anvuew's BS-RoFormer De-Reverb, the stereo one (a vocal's dry part; the reverb is input − dry)
→ stems-bs_roformer_dereverb_anvuew-float32.aimodel, built locally from the pinned Hugging Face
revision and installed for this user only.

    uv run Tools/export_bsroformer_dereverb_anvuew.py [--msst <checkout>] [--install] [--check] [--taps] [--keep]
        [--cache ~/.cache/stems-anvuew-dereverb]

LICENCE GPL-3.0 (anvuew/dereverb_bs_roformer's model card). Copyleft: anything distributed that
is derived from the weights must carry the GPL with its source. So, as with the other
de-reverb models, the asset is NEVER published — not to arraypress on Hugging Face, not in a
release — and the `stems` CLI never downloads it: each machine that wants it rebuilds it from the
checkpoint, pinned by the sha256 sums below.

The checkpoint is `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` (2026-02-13), "DeReverb stereo",
first on MVSEP's de-reverb leaderboard (mvsep.com/algorithms/46, SDR 22.50 on its author's set).
Its `config.yaml`: plain BS-RoFormer, dim 256, depth 12, 62 bands, mask MLP ×4, n_fft 2048,
model hop 512 (the YAML's `audio.hop_length: 441` is unused), chunk 448,000, one stem
(`target_instrument: noreverb`; the YAML's other instrument is `reverb`), num_overlap 2,
batch_size 2 — see `RoFormerSeparator.Configuration.bsDereverbAnvuew`. For isolated vocals; its
author notes it also takes out harmonies and vocal effects that are not in the centre.

The checkpoint is deleted from the cache after a successful export unless `--keep`; the built
asset stays in Tools/exports (and Application Support with `--install`).
"""
import argparse, hashlib, os, subprocess, sys, urllib.request
from pathlib import Path

REPO = "anvuew/dereverb_bs_roformer"
REVISION = "bd5c6b55a429b4b74ce85fe5dcb690cfe36d91ec"   # the repo's commit, 2026-02-13
CHECKPOINT = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
CONFIG = "config.yaml"
FILES = {
    CHECKPOINT: "b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42",
    CONFIG: "5022524393c946974ec160df81b82299cd0055fb1f1b51058cb251098d9a01b7",
}
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "stems-anvuew-dereverb"))
ap.add_argument("--msst", default=None, help="ZFTurbo/Music-Source-Separation-Training checkout (else $MSST_DIR or Tools/_ref/mss)")
ap.add_argument("--install", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--taps", action="store_true")
ap.add_argument("--keep", action="store_true", help="keep the 204 MB checkpoint in the cache afterwards")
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
cmd = ["uv", "run", str(HERE / "export_roformer.py"), "--model-type", "bs_roformer",
       "--config", str(cache / CONFIG), "--checkpoint", str(cache / CHECKPOINT),
       "--msst", msst, "--out", args.out, "--name", "bs_roformer_dereverb_anvuew",
       "--license", "GPL-3.0 (copyleft; built locally, do not redistribute)",
       "--author", "weights dereverb_bs_roformer_anvuew_sdr_22.5050 (DeReverb stereo) by anvuew, huggingface.co/anvuew/dereverb_bs_roformer, GPL-3.0"]
cmd += [f for f, on in (("--install", args.install), ("--check", args.check), ("--taps", args.taps)) if on]
status = subprocess.call(cmd)
if status == 0 and not args.keep:
    (cache / CHECKPOINT).unlink(missing_ok=True)
    print(f"removed the checkpoint from {cache} (--keep keeps it)", flush=True)
sys.exit(status)
