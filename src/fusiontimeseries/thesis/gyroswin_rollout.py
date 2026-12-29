"""Roll out a released GyroSwin checkpoint from local 5D snapshots (runs on the JKU student server).

    python gyroswin_rollout.py <small|medium|large> <gpu> <out.csv> run[:run...] [max_steps]

Same loop as neugk/gyroswin/eval/inference_from_hf.py (start at frame 80, t = 97.2, 183 steps + 1), but the start
state is read from the simulation folders, so it works for runs that are not in the released test files.
Set GYROSWIN_REPO and UKAEA_SHARE to the code checkout and the data share. The prediction is the mean of the last 80 values of the flux head. Nothing but that number and the trace is written.
"""

import os
import pickle
import sys
import time

REPO = os.environ["GYROSWIN_REPO"]  # checkout of ml-jku/neural-gyrokinetics
SHARE = os.environ["UKAEA_SHARE"]
D = f"{SHARE}/gyrokinetics/preprocessed_v2"
size, gpu, out, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(":")
n_max = int(sys.argv[5]) if len(sys.argv) > 5 else None
os.environ["CUDA_VISIBLE_DEVICES"] = gpu
sys.dont_write_bytecode = True
sys.path.insert(0, REPO)

import importlib.abc  # noqa: E402
import importlib.machinery  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

STUBS = {"cupy", "conflictfree", "diffusers", "neuralop", "peft", "pywt", "zfpy", "zipnn", "wandb"}


class Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Training-only packages of the repository that inference does not use."""

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] in STUBS else None

    def create_module(self, spec):
        m = MagicMock(name=spec.name)
        m.__path__, m.__spec__ = [], spec
        m.ndarray = type("ndarray", (), {})  # einops checks isinstance(x, cupy.ndarray)
        return m

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, Stub())
import glob  # noqa: E402
import json  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from neugk.gyroswin.models import get_model  # noqa: E402
from neugk.utils import expand_as, separate_zf  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

FRAME = 80
REF = f"{SHARE}/repro/gyroswin/data/preprocessed/iteration_8.h5"
with h5py.File(REF) as h:
    RES = h["metadata/resolution"][:]
    SHAPE, DTYPE = h["data/timestep_00000"].shape, h["data/timestep_00000"].dtype


def load(name):
    """Start state (as in the released h5 files) and the four parameters."""
    if name.startswith("h5_"):
        with h5py.File(REF.replace("iteration_8", name[3:])) as h:
            m = h["metadata"]
            return h["data/timestep_00000"][:], {"itg": m["ion_temp_grad"][:], "dg": m["density_grad"][:], "s_hat": m["s_hat"][:], "q": m["q"][:]}
    if name.startswith("av0"):
        c = json.load(open(f"{D}/adiabatic/runs/{name}/conditions.json"))
        p, g, path = c["physics"], c["geometry"], f"{D}/adiabatic/runs/{name}/fields/f/{FRAME:06d}.f32.bin"
    else:
        c = yaml.safe_load(open(f"{D}/legacy/adiabatic/ood/{name}_ifft_realpotens/config.yaml"))
        g, path = c["geometry"], f"{D}/legacy/adiabatic/ood/{name}_ifft_realpotens/data/timestep_{FRAME:05d}.bin"
        p = {"rlt_i": c["physics"]["rlt"], "rln": c["physics"]["rln"]}
    x = np.fromfile(path, np.float32).reshape(SHAPE)
    return x, {"itg": np.array([p["rlt_i"]]), "dg": np.array([p["rln"]]), "s_hat": np.array([g["shat"]]), "q": np.array([g["q"]])}


if size == "check":  # the raw folders must give the same start state as the released file
    for h5, raw in (("h5_iteration_8", "av0_00008"), ("h5_ood_iteration_1", "ood_iteration_1"), ("h5_ood_iteration_0", "ood_iteration_0")):
        (a, pa), (b, pb) = load(h5), load(raw)
        print(h5, a.shape, a.dtype, "max abs diff", float(np.abs(a - b).max()), "scale", float(np.abs(a).max()), {k: (float(pa[k][0]), float(pb[k][0])) for k in pa})
    sys.exit()

cfg = OmegaConf.create(yaml.safe_load(open(f"{REPO}/configs/checkpoints/gyroswin_{size}/config.yaml")))
cfg.dataset.resolution = tuple(int(i) for i in RES)
cfg.dataset.phi_resolution = (int(RES[3]), int(RES[2]), int(RES[4]))
norm = pickle.load(open(f"{SHARE}/repro/gyroswin/data/normalization_stats.pkl", "rb"))
if "flux" not in norm:
    norm["flux"] = norm.pop("fluxavg", None)
model = get_model(cfg, dataset=cfg.dataset)
sd = torch.load(glob.glob(f"{SHARE}/repro/gyroswin/hfcache/models--ml-jku--gyroswin_{size}/snapshots/*/pytorch_model.bin")[0], map_location="cpu")
for k in [k for k in sd if k.startswith(("df_unet.cond_embed.", "phi_unet.cond_embed."))]:
    for alias in ("enc_cond_embed", "dec_cond_embed"):
        sd.setdefault(k.replace(".cond_embed.", f".{alias}."), sd[k])
model.load_state_dict(sd, strict=True)
del sd
model = model.eval().cuda()
st = {k: [torch.tensor(norm[k]["full"][s]).cuda().unsqueeze(0) for s in ("mean", "std")] for k in ("df", "flux", "fluxavg") if k in norm}
steps = 263 - cfg.dataset.offset + 1
for name in runs:
    x, p = load(name)
    x = separate_zf(x, dim=0) if cfg.dataset.separate_zf else x
    df = (torch.tensor(x).unsqueeze(0).cuda() - st["df"][0]) / st["df"][1]
    cond = {k: torch.tensor(v).float().cuda() for k, v in p.items()}
    flux, t0 = [], time.time()
    with torch.no_grad():
        for i in range(steps if n_max is None else n_max):
            o = model(df=df, **cond, timestep=torch.tensor([1.2 * (FRAME + 1 + i)]).cuda())
            df = o["df"].clone()
            key = "flux" if "flux" in o else "fluxavg"  # the large model names its flux head "fluxavg"
            s = st[key if key in st else "flux"]
            flux.append(float((o[key].squeeze() * s[1].squeeze() + s[0].squeeze()).mean()))
    with open(out, "a") as fh:
        fh.write(f"{size},{name},{np.mean(flux[-80:]):.4f},{' '.join(f'{v:.3f}' for v in flux)}\n")
    print(f"{size} {name} pred {np.mean(flux[-80:]):.2f} | {len(flux)} steps, {(time.time() - t0) / len(flux):.2f} s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
