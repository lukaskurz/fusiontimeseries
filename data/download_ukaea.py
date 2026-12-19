"""Download the UKAEA gyrokinetics data the thesis needs from the JKU student server.

Uses the system ``ssh``/``scp`` with a host alias from ``~/.ssh/config`` (key login),
so no password is ever read or stored. Set ``UKAEA_SSH_HOST`` to override the alias.

What it fetches (all into ``data/ukaea/``, which must stay out of git: restricted data):

* ``summary/``: the per-run summary tables (inputs, Q-bar, linear spectra, QL weights).
* ``splits/``: the dataset's own train / test_id / test_ood split files.
* ``adiabatic_extra/``: diagnostics.npz of the 25 extra test_id runs (``av0x_*``),
  which hold the flux trace (``trace.t``, ``trace.flux``).
* ``adiabatic_ood/``: metadata_light.pkl of the 28 test_ood runs (flux trace inside).
* ``adiabatic_runs/``: the 300 GKW runs (``av0_*``): frame fluxes (dt 1.2) and, where kept,
  the extended trace to t ~1000, plus the old folder name (iteration_N).
* ``kinetic/``: per kinetic run, only the ``trace.*`` / ``frames.flux`` arrays (flux and per-ky
  growth over time) and ``conditions.json``. They are cut out on the server first, so the
  2.4 GB of full diagnostics are not copied.

Existing local files are skipped. Run from the repo root:

    uv run --no-sync python data/download_ukaea.py [--only summary,splits,...]
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

HOST = os.environ.get("UKAEA_SSH_HOST", "student0.jku")
ROOT = "/restricteddata/ukaea/gyrokinetics"
LOCAL = Path(__file__).parent.resolve() / "ukaea"
REMOTE_TMP = "ukaea_extract"  # in the remote home directory

EXTRACT = r"""
import json, os, numpy as np
src = "{root}/preprocessed_v2/{kind}/runs"
dst = os.path.expanduser("~/{tmp}/{kind}")
os.makedirs(dst, exist_ok=True)
keep = ("trace.", "frames.t", "frames.flux", "params.")
n = 0
for r in sorted(os.listdir(src)):
    if not r.startswith("{prefix}"):
        continue
    out = os.path.join(dst, r + ".npz")
    p = os.path.join(src, r)
    if os.path.exists(out) or not os.path.exists(p + "/diagnostics.npz"):
        continue
    d = np.load(p + "/diagnostics.npz")
    arrs = {{k: d[k] for k in d.files if k.startswith(keep) and not k.startswith("frames.fluxspec")}}
    meta = {{}}
    for f in ("conditions.json", "manifest.json"):
        if os.path.exists(p + "/" + f):
            meta[f] = json.load(open(p + "/" + f))
    old = meta.get("manifest.json", {{}}).get("provenance", {{}}).get("old_folder_name", "")
    np.savez_compressed(out, conditions_json=np.array(json.dumps(meta.get("conditions.json", {{}}))),
                        old_folder_name=np.array(old), **arrs)
    n += 1
print("extracted", n)
"""


def pull_extracted(kind: str, prefix: str, local_dir: str) -> None:
    """Cut the small arrays out of each run's diagnostics on the server, then tar them over."""
    script = EXTRACT.format(root=ROOT, tmp=REMOTE_TMP, kind=kind, prefix=prefix)
    print(ssh("python3 - <<'EOF'\n" + script + "\nEOF").strip())
    (LOCAL / local_dir).mkdir(parents=True, exist_ok=True)
    tar = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", HOST, f"tar -C {REMOTE_TMP}/{kind} -cf - ."], stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-C", str(LOCAL / local_dir), "-xf", "-"], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        raise RuntimeError("remote tar failed")


def run(cmd: list[str]) -> str:
    """Run a command, fail loudly, return stdout."""
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def ssh(script: str) -> str:
    """Run a shell command on the remote host."""
    return run(["ssh", "-o", "BatchMode=yes", HOST, script])


def fetch(remote: str, local: Path) -> None:
    """Copy one remote file unless it already exists locally."""
    if local.exists():
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    run(["scp", "-q", f"{HOST}:{remote}", str(local)])


def remote_ls(path: str, pattern: str = "*") -> list[str]:
    """List remote names matching a glob inside a directory."""
    out = ssh(f"cd {path} && ls -d {pattern} 2>/dev/null || true")
    return [line for line in out.splitlines() if line]


def get_summary() -> None:
    for f in ["README.md", "adiabatic.parquet", "kinetic.parquet"]:
        fetch(f"{ROOT}/preprocessed/summary/{f}", LOCAL / "summary" / f)


def get_splits() -> None:
    for kind in ["adiabatic", "kinetic"]:
        fetch(f"{ROOT}/preprocessed_v2/{kind}/splits/default.json", LOCAL / "splits" / f"{kind}.json")


def get_adiabatic_extra() -> None:
    base = f"{ROOT}/preprocessed_v2/adiabatic/runs"
    for r in remote_ls(base, "av0x_*"):
        fetch(f"{base}/{r}/diagnostics.npz", LOCAL / "adiabatic_extra" / f"{r}.npz")
        fetch(f"{base}/{r}/manifest.json", LOCAL / "adiabatic_extra" / f"{r}.manifest.json")


def get_adiabatic_ood() -> None:
    base = f"{ROOT}/preprocessed_v2/legacy/adiabatic/ood"
    for r in remote_ls(base, "*_ifft_realpotens"):
        fetch(f"{base}/{r}/metadata_light.pkl", LOCAL / "adiabatic_ood" / f"{r}.pkl")


def get_kinetic() -> None:
    pull_extracted("kinetic", "", "kinetic")


def get_adiabatic_runs() -> None:
    """The 300 GKW train/ID runs (av0_*): frame fluxes (dt 1.2) and, where kept, the full trace to t ~1000."""
    pull_extracted("adiabatic", "av0_", "adiabatic_runs")


STEPS = {
    "summary": get_summary,
    "splits": get_splits,
    "adiabatic_extra": get_adiabatic_extra,
    "adiabatic_ood": get_adiabatic_ood,
    "kinetic": get_kinetic,
    "adiabatic_runs": get_adiabatic_runs,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=",".join(STEPS), help="comma-separated steps")
    args = ap.parse_args()
    for name in args.only.split(","):
        print(f"[{name}]")
        STEPS[name]()
    print("done:", LOCAL)


if __name__ == "__main__":
    main()
