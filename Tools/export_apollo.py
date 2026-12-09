# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "numpy", "coreai-torch==0.4.2", "coreai-core==1.0.0b2", "soundfile"]
# ///
"""Apollo (Kai Li, Yi Luo — "Apollo: Band-sequence Modeling for High-Quality Audio Restoration",
ICASSP 2025) → restore-apollo_<model>-float32.aimodel: lossy music in, restored music out.

    uv run Tools/export_apollo.py [--model official|uni] [--msst <checkout>] [--chunk 441000]
        [--clip <44.1 kHz stereo wav>] [--keep] [--cache ~/.cache/restore-apollo]

CHECKED 2026-12-09, NOT ADOPTED — see the README ("Lossy-rip restoration"). The script stays so the
measurement can be repeated against a later checkpoint.

The whole graph is audio [2, L] → restored [2, L] at 44.1 kHz, so the host only chunks and
cross-fades: the STFT (n_fft 882 = 20 ms, hop 441, periodic Hann, centred with reflect padding)
is a strided conv1d with the windowed DFT as its kernel (882 is not a length vDSP's FFT takes), and
the inverse STFT is a transposed conv divided by the overlap-added squared window, exactly
torch.istft's normalisation. Between them, upstream's band split (80 bands: 79 × 5 bins + 47),
6 × BSNet (a RoPE transformer across the bands of each frame + three depthwise-conv blocks along
time — no attention over time, so a chunk's interior is independent of its length) and the band
outputs run verbatim from ZFTurbo's Music-Source-Separation-Training copy of look2hear's Apollo.
Each channel is a batch row. Before export the conv-STFT core is checked against `model(chunk)`;
after, the saved asset against torch, through Core AI's Python runtime, with its warm speed.

Checkpoints, pinned by sha256:
  official  JusperLee/Apollo pytorch_model.bin (feature_dim 256, 16.6 M params): trained on
            MUSDB18-HQ + MoisesDB through MP3 at 24–128 kbps. CC BY-SA 4.0 (model card).
  uni       "Apollo universal" (apollo_model_uni.ckpt, feature_dim 384, 36.7 M params), a
            community checkpoint (attributed to Lew in community lists; not verified), trained on
            MP3 at random bitrate / VBR / complexity per the config uploaded beside it; taken from
            the patriotyk/Apollo Space at a pinned revision. NO LICENCE STATED: local measurement
            only, never redistributed.
Both are loaded with torch's weights-only unpickler; the official file also pickles its training
config as omegaconf objects, which are mapped to inert stubs so nothing in the file executes.
The checkpoint is deleted from the cache afterwards unless --keep; the asset stays in Tools/exports.
"""
import argparse, asyncio, collections, hashlib, math, os, shutil, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCES = {
    "official": dict(url="https://huggingface.co/JusperLee/Apollo/resolve/c68bd80fdd9c0d93d2f4a833cb154624f660a561/pytorch_model.bin",
                     sha256="99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76", feature_dim=256,
                     license="CC BY-SA 4.0", author="weights JusperLee/Apollo (CC BY-SA 4.0)"),
    "uni": dict(url="https://huggingface.co/spaces/patriotyk/Apollo/resolve/471b5beba2685c2bafbf2f6b4de80a0db166d687/weights/apollo_model_uni.ckpt",
                sha256="11433256eca90143d32f1108d156ac756fd0201fbc69e5f736def4062fb52186", feature_dim=384,
                license="none stated (local measurement only, do not redistribute)",
                author="weights 'Apollo universal' (community, via huggingface.co/spaces/patriotyk/Apollo), no licence stated"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=sorted(SOURCES), default="official")
ap.add_argument("--msst", default=os.environ.get("MSST_DIR") or str(HERE / "_ref" / "mss"),
                help="ZFTurbo/Music-Source-Separation-Training checkout (else $MSST_DIR or Tools/_ref/mss)")
ap.add_argument("--chunk", type=int, default=441_000, help="samples per call (default 10 s)")
ap.add_argument("--clip", help="a 44.1 kHz stereo wav whose first chunk the checks run on (else noise)")
ap.add_argument("--cache", default=str(Path.home() / ".cache" / "restore-apollo"))
ap.add_argument("--out", default=str(HERE / "exports"))
ap.add_argument("--keep", action="store_true", help="keep the checkpoint in the cache afterwards")
args = ap.parse_args()
src = SOURCES[args.model]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

cache = Path(args.cache).expanduser(); cache.mkdir(parents=True, exist_ok=True)
ckpt = cache / f"apollo_{args.model}{Path(src['url']).suffix}"
if not ckpt.exists() or sha256(ckpt) != src["sha256"]:
    print(f"fetching {src['url']}", flush=True)
    req = urllib.request.Request(src["url"], headers={"User-Agent": "fleet-check/1.0"})
    with urllib.request.urlopen(req) as r, open(str(ckpt) + ".part", "wb") as f:
        while block := r.read(1 << 20): f.write(block)
    os.replace(str(ckpt) + ".part", ckpt)
if (got := sha256(ckpt)) != src["sha256"]: sys.exit(f"{ckpt.name}: sha256 {got}, expected {src['sha256']} — refusing")
print(f"{ckpt.name}: sha256 ok", flush=True)

def _stub(module, name):
    class Stub:
        def __init__(self, *a, **k): pass
        def __setstate__(self, state): self.state = state
    Stub.__module__, Stub.__qualname__, Stub.__name__ = module, name, name
    return Stub
STUBS = [_stub(m, n) for m, n in [("omegaconf.dictconfig", "DictConfig"), ("omegaconf.listconfig", "ListConfig"),
         ("omegaconf.base", "ContainerMetadata"), ("omegaconf.base", "Metadata"), ("omegaconf.nodes", "AnyNode"), ("typing", "Any")]]
with torch.serialization.safe_globals(STUBS + [collections.defaultdict, dict, list, int, torch.torch_version.TorchVersion]):
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
state = {k: v for k, v in state.get("state_dict", state).items() if isinstance(v, torch.Tensor)}

sys.path.insert(0, args.msst)
from models.look2hear.models.apollo import Apollo
import coreai_torch
from coreai.runtime import AIModel, AIModelAssetMetadata, NDArray

model = Apollo(sr=44100, win=20, feature_dim=src["feature_dim"], layer=6)
print("load:", model.load_state_dict(state), flush=True)
model.eval()
N, H, K = model.win, model.stride, model.enc_dim            # 882, 441, 442
L = args.chunk
widths = [int(w) for w in model.band_width]
print(f"apollo {args.model}: {sum(p.numel() for p in model.parameters())/1e6:.1f} M params, chunk {L} ({1 + L // H} frames)", flush=True)

class Core(nn.Module):
    """Upstream's forward with the STFT pair as convolutions."""
    def __init__(self, m):
        super().__init__(); self.m = m
        n = torch.arange(N, dtype=torch.float64); k = torch.arange(K, dtype=torch.float64)
        w = torch.hann_window(N, dtype=torch.float64)                     # periodic, as upstream's
        ang = 2 * math.pi * k[:, None] * n[None] / N                      # [K, N]
        analysis = torch.cat([w * torch.cos(ang), -w * torch.sin(ang)])    # X[k] = Σ x[n] w[n] e^{-iωn}
        self.register_buffer("analysis", analysis.float()[:, None], persistent=False)   # [2K, 1, N]
        c = torch.full((K,), 2.0, dtype=torch.float64); c[0] = c[-1] = 1  # irfft: DC and Nyquist once
        synthesis = torch.cat([c[:, None] * torch.cos(ang), -c[:, None] * torch.sin(ang)]) / N * w
        synthesis[K] = 0; synthesis[2 * K - 1] = 0                        # their imaginary parts are ignored
        self.register_buffer("synthesis", synthesis.float()[:, None], persistent=False)
        frames = 1 + L // H
        env = F.conv_transpose1d(torch.ones(1, 1, frames, dtype=torch.float64), (w ** 2)[None, None], stride=H)[0, 0]
        self.register_buffer("inv_env", (1 / env[N // 2: N // 2 + L]).float(), persistent=False)
    def forward(self, audio):                                             # [C, L]
        m = self.m; C = audio.shape[0]; x = audio[:, None]
        x = torch.cat([x[..., 1:N // 2 + 1].flip(-1), x, x[..., -N // 2 - 1:-1].flip(-1)], -1)   # centre, reflect
        spec = F.conv1d(x, self.analysis, stride=H)                       # [C, 2K, T]
        re, im = spec[:, :K], spec[:, K:]
        feats, start = [], 0
        for i, bw in enumerate(widths):                                   # spec_band_split + feature_extractor
            r, j = re[:, start:start + bw], im[:, start:start + bw]; start += bw
            power = ((r * r + j * j).sum(1, keepdim=True) + m.eps).sqrt()
            feats.append(m.BN[i](torch.cat([r / power, j / power, torch.log(power)], 1)))
        feature = m.net(torch.stack(feats, 1))                            # [C, nband, D, T]
        out_re, out_im = [], []
        for i, bw in enumerate(widths):
            ri = m.output[i](feature[:, i]).view(C, 2, bw, -1)
            out_re.append(ri[:, 0]); out_im.append(ri[:, 1])
        est = torch.cat(out_re + out_im, 1)                               # [C, 2K, T]
        y = F.conv_transpose1d(est, self.synthesis, stride=H)[:, 0]
        return y[:, N // 2: N // 2 + L] * self.inv_env

def snr(ref, got):
    ref = np.asarray(ref, np.float64); d = ref - np.asarray(got, np.float64)
    return 10 * math.log10((ref ** 2).sum() / max((d ** 2).sum(), 1e-300))

core = Core(model).eval()
if args.clip:
    import soundfile as sf
    y, sr = sf.read(args.clip, dtype="float32", always_2d=True); assert sr == 44100 and y.shape[1] == 2
    chunk = torch.from_numpy(np.ascontiguousarray(y[:L].T))
    if chunk.shape[1] < L: chunk = F.pad(chunk, (0, L - chunk.shape[1]))
else:
    chunk = torch.randn(2, L) * 0.1
# The two reference passes run on the GPU when torch has one: about 5 TFLOP each for 10 s of
# stereo, which took torch's CPU backend over a quarter of an hour.
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
with torch.no_grad():
    core.to(dev); model.to(dev)
    ours = core(chunk.to(dev)).cpu(); theirs = model(chunk[None].to(dev))[0].cpu()
    core.to("cpu"); model.to("cpu")
print(f"conv-STFT core vs model(chunk): {snr(theirs, ours):.1f} dB SNR, max |diff| {(ours - theirs).abs().max():.2e}", flush=True)
assert snr(theirs, ours) > 60, "the conv STFT should match torch.stft to float32 rounding (on MPS: official 91.1 dB, uni 71.0 dB)"

t0 = time.time()
with torch.no_grad():
    ex = torch.export.export(core, (chunk,)).run_decompositions(coreai_torch.get_decomp_table())
print(f"exported in {time.time()-t0:.0f} s: {sum(1 for n in ex.graph.nodes if n.op == 'call_function')} ops", flush=True)
converter = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
converter.add_exported_program(ex, input_names=["audio"], output_names=["restored"], entrypoint_name="main")
program = converter.to_coreai(); program.optimize()
meta = AIModelAssetMetadata()
meta.author = f"Kai Li, Yi Luo — Apollo (ICASSP 2025); implementation look2hear via ZFTurbo's Music-Source-Separation-Training (MIT); {src['author']}; Core AI export by VocalIsolation"
meta.license = src["license"]
meta.model_description = (f"Apollo {args.model} (feature_dim {src['feature_dim']}): audio [2,{L}] at 44.1 kHz → restored [2,{L}]; "
                          f"STFT n_fft {N} hop {H} and its inverse inside the graph; chunking and cross-fades in the host.")
meta.creation_date = int(time.time())
out = Path(args.out) / f"restore-apollo_{args.model}-float32.aimodel"; out.parent.mkdir(parents=True, exist_ok=True)
if out.exists(): shutil.rmtree(out)
program.save_asset(out, meta)
print(f"saved {out} ({sum(f.stat().st_size for f in out.rglob('*'))/1e6:.0f} MB) in {time.time()-t0:.0f} s", flush=True)

async def run():
    fn = (await AIModel.load(out)).load_function("main")
    feed = {"audio": NDArray(np.ascontiguousarray(chunk.numpy()))}
    t = time.time(); await fn(feed); first = time.time() - t
    times = []
    for _ in range(3):
        t = time.time(); o = await fn(feed); times.append(time.time() - t)
    return o["restored"].numpy(), first, min(times)
got, first, warm = asyncio.run(run())
print(f"parity: asset vs torch model(chunk) {snr(theirs.numpy(), got):.1f} dB SNR, max |diff| {np.abs(theirs.numpy() - got).max():.2e}; "
      f"vs the conv-STFT core {snr(ours.numpy(), got):.1f} dB", flush=True)
print(f"speed: {L/44100:.1f} s chunk, first call {first:.2f} s, warm {warm:.3f} s ({L/44100/warm:.0f}x realtime)", flush=True)
if not args.keep:
    ckpt.unlink(missing_ok=True); print(f"removed {ckpt} (--keep keeps it)", flush=True)
