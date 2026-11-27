"""App version, GitHub update check and engine migration check.

Pure logic (no Qt): main_window runs it in a background thread at startup, and
runner.start_training calls `redux_upgrade_reasons` before a traiNNer-redux run.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request

APP_VERSION = "2.6.1"
GITHUB_REPO = "Crysisjim/Universal-SR-Studio"
RELEASES_URL = f"https://github.com/{GITHUB_REPO}/releases"
_API_LATEST = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

# Runtime the current engine pin needs (see engine_patches / engine_installer).
MIN_TORCH = (2, 14)
TRITON_DIST = "triton-windows"


def _ver_tuple(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", (v or "").split("+")[0])
    return tuple(int(n) for n in nums[:4])


def latest_release(timeout: float = 6.0) -> dict | None:
    """{'version', 'url', 'name'} of the latest GitHub release, None on any failure
    (offline, rate limit…). Plain GET, no user data sent."""
    try:
        req = urllib.request.Request(_API_LATEST, headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "Universal-SR-Studio-update-check",
        })
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        tag = str(data.get("tag_name") or "")
        if not tag:
            return None
        return {"version": tag.lstrip("vV"), "url": data.get("html_url") or RELEASES_URL,
                "name": data.get("name") or tag}
    except Exception:
        return None


def newer_release(timeout: float = 6.0) -> dict | None:
    """The latest release if it is newer than APP_VERSION, else None."""
    rel = latest_release(timeout)
    if rel and _ver_tuple(rel["version"]) > _ver_tuple(APP_VERSION):
        return rel
    return None


def _dist_version(python_exe: str, dist: str) -> str:
    """Installed version of a distribution in another interpreter, read from its
    metadata (no import of torch: fast)."""
    try:
        r = subprocess.run(
            [python_exe, "-c",
             "import importlib.metadata as m, sys\n"
             "try: print(m.version(sys.argv[1]))\n"
             "except m.PackageNotFoundError: print('')", dist],
            capture_output=True, text=True, timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def redux_upgrade_reasons(engine_root: str | None = None, python_exe: str | None = None,
                          lang_tr=None) -> list[str]:
    """Why an existing traiNNer-redux install (engine + shared venv) predates this app
    version. [] = up to date, or nothing installed yet (the normal installer handles
    that case). Typical case: a v2.6.0 install (engine 3db1bf5b, torch 2.7.0, no triton)."""
    from src.core import engine_paths as ep
    from src.core.translations import script_tr
    t = lang_tr or script_tr
    root = engine_root or ep.redux_path()
    if not (root and os.path.isfile(os.path.join(root, "train.py"))):
        return []
    reasons = []
    if not os.path.isfile(os.path.join(root, "traiNNer", "training.py")):
        reasons.append(t("moteur traiNNer-redux trop ancien (version de la v2.6.0)",
                         "traiNNer-redux engine too old (v2.6.0 version)"))
    py = python_exe or ep.shared_venv_python()
    if py and os.path.exists(py):
        tv = _dist_version(py, "torch")
        if tv and _ver_tuple(tv)[:2] < MIN_TORCH:
            reasons.append(t(f"PyTorch {tv} (2.14 requis)", f"PyTorch {tv} (2.14 required)"))
        if tv and not _dist_version(py, TRITON_DIST):
            reasons.append(t("Triton absent", "Triton missing"))
    return reasons
