"""Installeur de moteur UI-agnostique (port du flux CTk vers un module partagé).

But : un nouveau user (EXE portable) doit pouvoir, depuis le GUI, installer
d'un coup python portable + venv partagé + dépendances + PyTorch CUDA assorti
au GPU + le moteur choisi — exactement comme le faisait la version CustomTkinter.

Ce module NE LANCE RIEN lui-même : chaque fonction écrit le script d'install
piloté (.py) et renvoie la commande `(programme, [args], cwd)` à exécuter dans
le runner console de l'UI (CTk `launch_console`, QT `_ConsoleDialog`). Ainsi CTk
et QT partagent la MÊME logique d'install.

Logique identique au CTk historique (src/ui/tabs/tab_settings.py) :
  - venv UNIQUE partagé `runtimes/.venv` (les deux moteurs s'y installent).
  - 1er moteur installé → tout (deps + torch CUDA + clone). 2e moteur → si le
    venv a déjà le bon torch CUDA, on skip le re-download (juste clone + deps).
  - torch CUDA installé avant les deps, puis rétabli si elles l'ont remplacé.
  - PyTorch 2.14.1 (cu130 Blackwell / cu126 Maxwell→Hopper), suivi de Triton 3.8.
"""
from __future__ import annotations

import os
import shutil

from src.core import engine_paths as ep
from src.core.translations import script_tr as tr
from src.core.engine_constraints import CONSTRAINTS as _CONSTRAINTS

# onnxruntime-gpu >= 1.27 is built for CUDA 13 (PyPI default since 1.27): it neither
# matches PyTorch's CUDA 12 runtime nor supports Pascal GPUs, so ONNX inference silently
# fell back to the CPU. 1.26.x is the last CUDA-12 build.
ORT_GPU_SPEC = "onnxruntime-gpu<1.27"

# Direct dependencies shared by the app and its engines. Keep the validated
# torch/torchvision/triton trio separate from Redux's upstream pyproject.toml.
_APP_DEPS = (
    "tensorboard>=2.21", "rich", "spandrel", "spandrel-extra-arches", "safetensors",
    "Pillow>=13", "pyvips>=3.2", "pyvips-binary>=8.18.7", "requests", "timm",
    "antialiased_cnns", "pytorch-optimizer>=4.1", "msgspec>=0.22",
    ORT_GPU_SPEC, "onnx", "imageio-ffmpeg",
)
_REQS = "\n".join((
    "numpy>=2", "opencv-python", "scipy", "pyyaml", "toml", "tqdm",
    "PyWavelets", "einops", "lmdb", "ema-pytorch", "albumentations", *_APP_DEPS,
)) + "\n"

# Fallback si get_pytorch_recommendation échoue.
_TORCH_FALLBACK = {
    "install_pkgs": ["torch==2.14.1", "torchvision==0.29.1"],
    "whl_url": "https://download.pytorch.org/whl/cu126",
    "torch_version": "2.14.1", "cuda_tag": "cu126",
}
_TRITON_SPEC = "triton-windows>=3.8,<3.9"


def _torch_reco() -> dict:
    try:
        from src.core.compute_estimator import get_pytorch_recommendation
        rec = get_pytorch_recommendation()
        # garde-fous : il faut au moins install_pkgs[0,1] + whl_url
        if rec and rec.get("install_pkgs") and rec.get("whl_url") and len(rec["install_pkgs"]) >= 2:
            return rec
    except Exception:
        pass
    return dict(_TORCH_FALLBACK)


def normalize_engine(engine_name: str) -> str:
    """→ 'TraiNNer-Redux' ou 'NeoSR'."""
    return "TraiNNer-Redux" if "redux" in (engine_name or "").lower() else "NeoSR"


def engine_repo(engine_name: str) -> tuple[str, str]:
    """(git_url, branch) pour le moteur."""
    if normalize_engine(engine_name) == "TraiNNer-Redux":
        return ep.REDUX_GIT_URL, ep.REDUX_GIT_BRANCH
    return ep.NEOSR_GIT_URL, ep.NEOSR_GIT_BRANCH


def engine_target(engine_name: str) -> str:
    return ep.redux_path() if normalize_engine(engine_name) == "TraiNNer-Redux" else ep.neosr_path()


# ── États (pour piloter l'UI) ────────────────────────────────────────────────

def is_portable_python_installed() -> bool:
    pp = ep.portable_python()
    return bool(pp and os.path.exists(pp))


def is_venv_ready() -> bool:
    return os.path.exists(ep.shared_venv_python())


def is_engine_installed(engine_name: str) -> bool:
    return os.path.exists(os.path.join(engine_target(engine_name), ".git"))


def ensure_workspace_folders() -> None:
    """Crée l'arborescence de travail sous base_engine_path (comme le CTk) :
    datasets, Option Custom, experiments, models, weights, datsheet, Final model.
    Idempotent. Appelé au démarrage + après une install moteur."""
    base = ep.base_engine_path()
    folders = [
        os.path.join(base, "datasets", "train", "HR"),
        os.path.join(base, "datasets", "train", "LQ"),
        os.path.join(base, "datasets", "val", "GT"),
        os.path.join(base, "datasets", "val", "LQ"),
        os.path.join(base, "experiments"),
        os.path.join(base, "Option Custom"),
        os.path.join(base, "Final model"),
        os.path.join(base, "models"),
        os.path.join(base, "weights"),
    ]
    for f in folders:
        try:
            os.makedirs(f, exist_ok=True)
        except Exception:
            pass


def bundled_python_dir() -> str | None:
    """Si l'app gelée embarque un python portable (bundle A), renvoie son dossier.
    PyInstaller onedir : les datas sont dans sys._MEIPASS (sous _internal/)."""
    import sys
    bases = []
    mp = getattr(sys, "_MEIPASS", None)
    if mp:
        bases.append(mp)
    bases.append(os.path.dirname(os.path.abspath(sys.executable)))
    for b in bases:
        cand = os.path.join(b, "runtimes", ep.PORTABLE_PY_DIRNAME)
        if os.path.exists(os.path.join(cand, "python.exe")):
            return cand
    return None


_NUGET_PYTHON_URL = f"https://www.nuget.org/api/v2/package/python/{ep.PYTHON_PATCH}"

# The generated scripts run outside the app, including from a frozen build.
_TRITON_HELPERS = f"_PYTHON_DEV_URL = {_NUGET_PYTHON_URL!r}\n_TRITON_SPEC = {_TRITON_SPEC!r}\n" + r'''
sys.stdout.reconfigure(encoding="utf-8")

def _ensure_python_dev_files(portable_py, venv_dir, bundled_dir):
    if sys.platform != "win32":
        return

    try:
        from io import BytesIO
        from pathlib import Path, PurePosixPath
        from ssl import create_default_context
        from urllib.request import urlopen
        from zipfile import ZipFile

        if sys.version_info[:2] != (3, 12):
            raise RuntimeError("les fichiers de développement fournis requièrent Python 3.12")

        venv_dir = Path(venv_dir)
        portable_dir = Path(portable_py).parent if portable_py else None
        include_dirs = [venv_dir / "Include", venv_dir / "Scripts" / "Include"]
        lib_dirs = [venv_dir / "libs", venv_dir / "Scripts" / "libs"]
        if portable_dir is not None:
            include_dirs.insert(0, portable_dir / "include")
            lib_dirs.insert(0, portable_dir / "libs")

        lib_names = ("python3.lib", "python312.lib")
        lib_paths = {("libs", name) for name in lib_names}
        required = (Path("include", "Python.h"), *(Path(*parts) for parts in lib_paths))
        missing_includes = [dest for dest in include_dirs if not (dest / "Python.h").is_file()]
        missing_libs = [dest for dest in lib_dirs if not all((dest / name).is_file() for name in lib_names)]
        if not missing_includes and not missing_libs:
            return

        for source in (Path(bundled_dir) if bundled_dir else None, portable_dir):
            if source is not None and all((source / name).is_file() for name in required):
                print(tr(">> Fichiers de développement CPython depuis", ">> CPython development files from"), source, flush=True)
                files = {path.relative_to(source): path.read_bytes()
                         for path in (source / "include").rglob("*") if path.is_file()}
                files.update({name: (source / name).read_bytes() for name in required[1:]})
                break
        else:
            for attempt in range(1, 4):
                try:
                    print(tr(f">> Fichiers de développement CPython (NuGet {attempt}/3)...", f">> CPython development files (NuGet {attempt}/3)..."), flush=True)
                    with urlopen(_PYTHON_DEV_URL, timeout=30, context=create_default_context()) as response:
                        archive = BytesIO(response.read())
                    with ZipFile(archive) as package:
                        files = {}
                        for member in package.infolist():
                            parts = PurePosixPath(member.filename).parts
                            if (member.is_dir() or len(parts) < 3 or parts[0] != "tools"
                                    or ".." in parts or "\\" in member.filename):
                                continue
                            if parts[1] == "include" or parts[1:] in lib_paths:
                                files[Path(*parts[1:])] = package.read(member)
                    if not all(files.get(name) for name in required):
                        raise ValueError("archive NuGet incomplète")
                    break
                except Exception as error:
                    print(f">> [WARN] NuGet {attempt}/3 : {error}", flush=True)
                    if attempt == 3:
                        raise

        # Write the presence markers after the other files so a retry can finish a partial copy.
        for relative in sorted(files, key=lambda path: path.name in ("Python.h", "python312.lib")):
            destinations = missing_includes if relative.parts[0] == "include" else missing_libs
            for dest in destinations:
                target = dest.joinpath(*relative.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(files[relative])
    except Exception as error:
        print(tr(f">> [WARN] Fichiers de développement CPython indisponibles : {error}. "
                 "La compilation des kernels Triton peut échouer.",
                 f">> [WARN] CPython development files unavailable: {error}. "
                 "Triton kernels may fail to compile."), flush=True)


def _install_triton(python_exe, portable_py, venv_dir, bundled_dir):
    print(tr(">> Installation de Triton 3.8...", ">> Installing Triton 3.8..."), flush=True)
    if subprocess.call([python_exe, "-m", "pip", "install", _TRITON_SPEC]) != 0:
        return False
    _ensure_python_dev_files(portable_py, venv_dir, bundled_dir)
    return True
'''


def _triton_install_call(vpy_var: str, portable_py: str | None, venv_dir: str) -> str:
    return f"_install_triton({vpy_var}, {portable_py!r}, {venv_dir!r}, {bundled_python_dir()!r})"


def bundled_mamba_wheel() -> str | None:
    """mamba_ssm wheel built for Windows by tools/mamba_build (selective-scan CUDA kernel
    used by MambaIR / MambaIRv2; without it they fall back to a ~100x slower pure-PyTorch
    scan). Shipped in vendor_wheels/ (exe: _internal/vendor_wheels, dev: repo root)."""
    import sys
    bases = [getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(sys.executable)),
             os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
    for b in bases:
        d = os.path.join(b, "vendor_wheels") if b else ""
        if d and os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.startswith("mamba_ssm-") and f.endswith(".whl"):
                    return os.path.join(d, f)
    return None


def _mamba_install_code(vpy_var: str, indent: str = "") -> str:
    """Script fragment: install the bundled mamba_ssm wheel into the venv. Built against
    torch 2.14.1+cu126 / CPython 3.12 — skipped (with a log line) for any other torch.
    Never fatal: MambaIR still runs on its pure-PyTorch scan without it."""
    import textwrap
    whl = bundled_mamba_wheel() or ""
    return textwrap.indent(f"""
_MAMBA_WHL = r'{whl}'
if _MAMBA_WHL and os.path.exists(_MAMBA_WHL):
    try:
        _tv = subprocess.run([{vpy_var}, "-c", "import torch, sys; print(torch.__version__, sys.version_info[:2] == (3, 12))"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        _tv = ""
    if _tv.startswith("2.14.1+cu126") and _tv.endswith("True"):
        print(tr(">> Installation de mamba_ssm (noyau CUDA MambaIR, build Windows embarqué)...", ">> Installing mamba_ssm (MambaIR CUDA kernel, bundled Windows build)..."), flush=True)
        if subprocess.call([{vpy_var}, "-m", "pip", "install", "--no-deps", _MAMBA_WHL]) != 0:
            print(tr(">> [WARN] mamba_ssm non installé : MambaIR utilisera le scan PyTorch (lent).", ">> [WARN] mamba_ssm was not installed: MambaIR will use the PyTorch scan (slow)."), flush=True)
    else:
        print(tr(">> mamba_ssm embarqué ignoré : il requiert torch 2.14.1+cu126. MambaIR utilisera le scan PyTorch.", ">> Skipping bundled mamba_ssm: it requires torch 2.14.1+cu126. MambaIR will use the PyTorch scan."), "(", _tv or "?", ")", flush=True)
""", indent)


def ensure_portable_python_bundled(log=lambda s: None) -> bool:
    """Bundle A : copie le python portable embarqué → base_engine_path/runtimes
    s'il n'est pas déjà installé. Renvoie True si un python portable est dispo
    après coup (déjà installé OU copié). False si rien à copier (mode dev → download)."""
    if is_portable_python_installed():
        return True
    src = bundled_python_dir()
    if not src:
        return False
    dst = os.path.join(ep.runtimes_path(), ep.PORTABLE_PY_DIRNAME)
    try:
        os.makedirs(ep.runtimes_path(), exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        log(f">> Python portable embarqué copié -> {dst}\n")
    except Exception as e:
        log(f">> Copie du python embarqué échouée : {e}\n")
    return is_portable_python_installed()


def system_python() -> str | None:
    """Un python système pour amorcer l'install du python portable (le 1er pas).
    Cherche `py` puis `python` dans le PATH. None si rien (→ message UI)."""
    for cand in ("py", "python", "python3"):
        p = shutil.which(cand)
        if p:
            return p
    return None


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ── 1) Python portable ───────────────────────────────────────────────────────

def _installer_i18n_code() -> str:
    is_en = os.environ.get("USRS_UI_LANG") == "en"
    return f"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def tr(fr, en):
    return en if {is_en!r} else fr
"""


def build_portable_python_script() -> tuple[list[str], str] | None:
    """Écrit install_runtime.py (télécharge python embeddable + pip + virtualenv).
    Renvoie (cmd, cwd) ou None si aucun python système pour amorcer."""
    sys_py = system_python()
    if not sys_py:
        return None
    base = ep.base_engine_path()
    runtimes = ep.runtimes_path()
    target_dir = os.path.join(runtimes, ep.PORTABLE_PY_DIRNAME)
    script_path = os.path.join(base, "install_runtime.py")
    content = f"""{_installer_i18n_code()}
import urllib.request, zipfile, os, sys, ssl
try: ssl._create_default_https_context = ssl._create_unverified_context
except Exception: pass
def log(msg): print(f'>> {{msg}}', flush=True)
target_dir = r'{target_dir}'
runtimes_path = r'{runtimes}'
zip_path = os.path.join(runtimes_path, "python312.zip")
if os.path.exists(target_dir):
    import shutil
    try: shutil.rmtree(target_dir, ignore_errors=True)
    except Exception: pass
os.makedirs(runtimes_path, exist_ok=True)
os.makedirs(target_dir, exist_ok=True)
url = 'https://www.python.org/ftp/python/{ep.PYTHON_PATCH}/python-{ep.PYTHON_PATCH}-embed-amd64.zip'
log(tr('Téléchargement de Python {ep.PYTHON_PATCH}...', 'Downloading Python {ep.PYTHON_PATCH}...'))
try: urllib.request.urlretrieve(url, zip_path)
except Exception: sys.exit(1)
log(tr('Extraction...', 'Extracting...'))
with zipfile.ZipFile(zip_path, 'r') as z: z.extractall(target_dir)
os.remove(zip_path)
pth = os.path.join(target_dir, "python312._pth")
if os.path.exists(pth):
    with open(pth, 'r') as f: c = f.read()
    c = c.replace('#import site', 'import site')
    with open(pth, 'w') as f: f.write(c)
gp = os.path.join(target_dir, "get-pip.py")
try: urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', gp)
except Exception: pass
py = os.path.join(target_dir, "python.exe")
log(tr('Installation de pip et virtualenv...', 'Installing pip and virtualenv...'))
# list form (not os.system): user folders with spaces (e.g. "Jean Dupont") must work
import subprocess as _sp
_rc1 = _sp.call([py, gp])
_rc2 = _sp.call([py, "-m", "pip", "install", "virtualenv", "--no-warn-script-location"])
if _rc1 != 0 or _rc2 != 0:
    log(tr('[ERREUR] pip / virtualenv non installé (codes ', '[ERROR] pip / virtualenv was not installed (exit codes ') + str(_rc1) + ', ' + str(_rc2) + ')')
    import sys as _sys; _sys.exit(1)
log(tr('[OK] TERMINÉ !', '[OK] DONE!'))
try: import os as _os; _os.remove(__file__)
except Exception: pass
"""
    _write(script_path, content)
    return [sys_py, script_path], base


# ── 2) Install moteur complet (venv + deps + torch CUDA + clone) ─────────────

def build_engine_install_script(engine_name: str) -> tuple[list[str], str] | None:
    """Écrit install_<engine>.py (clone + venv partagé + deps + torch CUDA,
    skip torch si déjà bon). Renvoie (cmd, cwd) ou None si python portable absent."""
    portable_py = ep.portable_python()
    if not (portable_py and os.path.exists(portable_py)):
        return None
    eng = normalize_engine(engine_name)
    git_url, git_branch = engine_repo(eng)
    git_pin = ep.REDUX_GIT_PIN if eng == "TraiNNer-Redux" else ep.NEOSR_GIT_PIN
    target_path = engine_target(eng)
    base = ep.base_engine_path()
    shared_venv = ep.shared_venv_dir()
    rec = _torch_reco()
    torch_pkg = rec["install_pkgs"][0]
    tv_pkg = rec["install_pkgs"][1]
    whl_url = rec["whl_url"]
    cuda_tag = rec.get("cuda_tag", "cu126")
    want_ver = torch_pkg.split("==")[1] if "==" in torch_pkg else ""
    cuda_label = f"{rec.get('torch_version', '?')} CUDA {cuda_tag}"
    script_path = os.path.join(base, f"install_{eng}.py")
    content = f"""{_installer_i18n_code()}
import os, sys, subprocess
{_TRITON_HELPERS}
def log(msg): print(f'>> {{msg}}', flush=True)
TARGET = r'{target_path}'
GIT_URL = '{git_url}'
GIT_BRANCH = '{git_branch}'
GIT_PIN = '{git_pin}'
PORTABLE_PY = r'{portable_py}'
REQ_FILE = os.path.join(TARGET, "requirements.txt")
# Exact versions of the tested release (engine_constraints.py): "-c" on every deps install.
CONSTRAINTS_FILE = os.path.join(TARGET, "usrs_constraints.txt")
VENV_DIR = r'{shared_venv}'
os.makedirs(os.path.dirname(VENV_DIR), exist_ok=True)
os.makedirs(TARGET, exist_ok=True)
def _force_rmtree(path):
    # Plain shutil.rmtree(ignore_errors=True) silently leaves files behind on
    # Windows when git has marked its .git/objects/** read-only — the directory
    # LOOKS gone (no exception raised) but isn't, so the clone below still hits
    # "destination path '.' already exists and is not an empty directory."
    # Clearing the read-only bit before each removal actually deletes it.
    import shutil, stat
    def _onerror(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass
    shutil.rmtree(path, onerror=_onerror)

import shutil as _sh
_git_head = os.path.join(TARGET, ".git", "HEAD")
_has_git = _sh.which("git") is not None
# User data the engine folder may hold (trained models, datasets…): never wiped.
_PROTECTED = ("datasets", "experiments", "datsheet", "models", "weights", "tb_logger", "results")
_has_user_data = any(e.lower() in _PROTECTED for e in os.listdir(TARGET))

def _download_source():
    # No git (most Windows users) or a folder that must not be emptied: fetch the
    # source archive of the exact commit (or branch head) and extract it over TARGET.
    # Files are overwritten, nothing else is deleted.
    import urllib.request, zipfile, tempfile, ssl
    try: ssl._create_default_https_context = ssl._create_unverified_context
    except Exception: pass
    _repo = GIT_URL.rstrip("/").removesuffix(".git").split("github.com/")[1]
    _ref = GIT_PIN or ("refs/heads/" + GIT_BRANCH)
    _url = "https://codeload.github.com/" + _repo + "/zip/" + _ref
    log(tr("Téléchargement du code source (", "Downloading source code (") + (GIT_PIN[:8] if GIT_PIN else GIT_BRANCH) + tr(") sans Git...", ") without Git..."))
    _zp = os.path.join(tempfile.gettempdir(), "usrs_engine_src.zip")
    for _att in range(1, 4):
        try:
            urllib.request.urlretrieve(_url, _zp)
            break
        except Exception as _e:
            log(tr("  tentative ", "  attempt ") + str(_att) + tr("/3 échouée : ", "/3 failed: ") + str(_e))
    else:
        return False
    with zipfile.ZipFile(_zp) as _z:
        _top = _z.namelist()[0].split("/")[0] + "/"
        for _m in _z.infolist():
            _rel = _m.filename[len(_top):]
            if not _rel:
                continue
            _dst = os.path.join(TARGET, *_rel.split("/"))
            if _m.is_dir():
                os.makedirs(_dst, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(_dst), exist_ok=True)
                with _z.open(_m) as _src, open(_dst, "wb") as _out:
                    _out.write(_src.read())
    os.remove(_zp)
    return os.path.exists(os.path.join(TARGET, "train.py"))

_clone_ok = True
_used_git = False
if os.path.exists(_git_head) and not _has_git:
    log(tr("Dépôt Git présent mais Git introuvable : mise à jour par téléchargement.", "Git repository found but Git is unavailable: downloading the update."))
    _clone_ok = _download_source()
elif not os.path.exists(_git_head) and (not _has_git or _has_user_data):
    if _has_user_data:
        log(tr("Données utilisateur détectées dans le dossier moteur : rien n’est supprimé.", "User data found in the engine folder: no files removed."))
    _clone_ok = _download_source()
elif not os.path.exists(_git_head):
    _used_git = True
    # A ".git" folder existing isn't proof of a working clone — a previous
    # interrupted/failed clone can leave an empty or half-written ".git" with
    # no HEAD, which used to pass this check, fall into "git pull", and fail
    # with "fatal: not a git repository" forever (silently, deps still
    # installed into the shared venv, so the engine LOOKED set up while its
    # source was never actually fetched) (2026-09-17 fix). "git clone url ."
    # also refuses outright into a non-empty directory (even with no .git at
    # all), and TARGET always has at least the requirements.txt this same
    # script writes below on a first partial run — so the directory must be
    # emptied, not just its .git, before retrying the clone.
    log(tr(f"Clonage Git (branche {{GIT_BRANCH}})...", f"Git clone (branch {{GIT_BRANCH}})..."))
    for _entry in os.listdir(TARGET):
        _p = os.path.join(TARGET, _entry)
        try:
            _force_rmtree(_p) if os.path.isdir(_p) else os.remove(_p)
        except Exception as _e:
            log(tr(f"[WARN] Nettoyage {{_entry}} : {{_e}}", f"[WARN] Cleanup {{_entry}}: {{_e}}"))
    _rc = subprocess.call(['git', 'clone', '-b', GIT_BRANCH, GIT_URL, '.'], cwd=TARGET, shell=True)
    _clone_ok = (_rc == 0) and os.path.exists(_git_head)
else:
    _used_git = True
    log(tr(f"Mise à jour Git (branche {{GIT_BRANCH}})...", f"Git pull (branch {{GIT_BRANCH}})..."))
    # The app patches tracked engine files at every launch (engine_patches, runner
    # _patch_*): git then refuses checkout / pull ("local changes would be
    # overwritten") and an update from v2.6.0 failed. Set them aside (recoverable
    # with "git stash list"); they are re-applied at the next launch. Untracked
    # files (datasets, experiments, injected archs) are not touched.
    _dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                            cwd=TARGET, capture_output=True, text=True).stdout.strip()
    if _dirty:
        log(tr("Modifications locales du moteur (patchs de l'app) mises de côté : git stash...",
               "Local engine changes (app patches) set aside: git stash..."))
        subprocess.call(['git', 'stash', 'push', '-m', 'usrs-before-update'], cwd=TARGET, shell=True)
    subprocess.call(['git', 'checkout', GIT_BRANCH], cwd=TARGET, shell=True)
    _rc = subprocess.call(['git', 'pull', 'origin', GIT_BRANCH], cwd=TARGET, shell=True)
    _clone_ok = (_rc == 0)
if _clone_ok and GIT_PIN and _used_git:
    # Tested commit of the branch (see engine_paths.REDUX_GIT_PIN).
    log(tr(f"Git checkout {{GIT_PIN[:8]}} (version testée)...", f"Git checkout {{GIT_PIN[:8]}} (tested version)..."))
    _clone_ok = subprocess.call(['git', 'checkout', GIT_PIN], cwd=TARGET, shell=True) == 0
if not _clone_ok:
    # Never seen before this fix: a failed clone/pull used to fall straight
    # through into pip installs and still print "[OK] TERMINE !" at the end,
    # because only torch's presence was checked, never the engine source
    # itself — so the UI showed a fully green install after a run that fetched
    # no source at all (2026-09-17 fix, found from a real failed NeoSR install
    # log: "fatal: not a git repository", exit code 0, "[OK] TERMINE !").
    log(tr("[ERREUR] Le clone/pull Git a échoué — le code source du moteur n’a pas été récupéré.", "[ERROR] Git clone/pull failed — the engine source could not be retrieved."))
    log(tr("         Vérifie ta connexion (ou proxy/antivirus), puis relance l’installation.", "         Check your network, proxy, or antivirus settings, then retry the installation."))
    sys.exit(1)
if not os.path.exists(REQ_FILE):
    with open(REQ_FILE, "w", encoding="utf-8") as f: f.write('''{_REQS}''')
with open(CONSTRAINTS_FILE, "w", encoding="utf-8") as f: f.write({_CONSTRAINTS!r})
VPY = os.path.join(VENV_DIR, "Scripts", "python.exe") if sys.platform == "win32" else os.path.join(VENV_DIR, "bin", "python")
if not os.path.exists(VENV_DIR):
    log(tr("Création du venv partagé (runtimes/.venv)...", "Creating shared venv (runtimes/.venv)..."))
    # --app-data : dossier de cache dédié dans runtimes/ → évite l'avertissement
    # "could not migrate app data ... virtualenv" (migration du cache global).
    APPDATA = os.path.join(os.path.dirname(VENV_DIR), "_virtualenv_appdata")
    os.makedirs(APPDATA, exist_ok=True)
    # VIRTUALENV_OVERRIDE_APP_DATA : empeche virtualenv de tenter la migration du
    # cache GLOBAL (~/AppData/Local/pypa/virtualenv) -> supprime l'avertissement
    # "could not migrate app data ...". --app-data en plus pour etre sur.
    _venv_env = dict(os.environ); _venv_env["VIRTUALENV_OVERRIDE_APP_DATA"] = APPDATA
    subprocess.call([PORTABLE_PY, "-m", "virtualenv", "--app-data", APPDATA, VENV_DIR], cwd=TARGET, env=_venv_env)
log(tr("Mise à jour de pip...", "Updating pip..."))
# python -m pip (pas pip.exe : Windows refuse que pip se mette a jour lui-meme).
subprocess.call([VPY, "-m", "pip", "install", "--upgrade", "pip", "wheel"], cwd=TARGET)

def _torch_ver():
    try:
        _r = subprocess.run([VPY, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=20)
        return _r.stdout.strip() if _r.returncode == 0 else ""
    except Exception:
        return ""

_want_ver = "{want_ver}"
_cuda_tag = "{cuda_tag}"

def _torch_is_ok():
    return _torch_ver() == _want_ver + "+" + _cuda_tag

def _install_torch_cuda(reason=""):
    # Telechargement ~2.8 GB : sujet aux coupures reseau (SSL bad record mac sur
    # gros fichiers, souvent AV/proxy). On RETENTE plusieurs fois. On ne desinstalle
    # PAS avant (pip remplace) -> en cas d'echec, l'ancien torch reste en place.
    if reason: log(reason)
    _driver_warning = {rec.get("driver_warning", "")!r}
    if _driver_warning:
        log("[WARN] " + _driver_warning)
    for _att in range(1, 6):
        log(tr("Installation de PyTorch {cuda_label} (~2,8 Go) — tentative ", "Installing PyTorch {cuda_label} (~2.8 GB) — attempt ") + str(_att) + "/5...")
        _rc = subprocess.call([VPY, "-m", "pip", "install", "{torch_pkg}", "{tv_pkg}",
                               "--index-url", "{whl_url}", "--no-cache-dir",
                               "--retries", "5", "--timeout", "60"], cwd=TARGET)
        if _rc == 0 and _torch_is_ok():
            log("PyTorch " + _torch_ver() + tr(" installé.", " installed."))
            return True
        log(tr("Coupure réseau pendant le téléchargement de PyTorch — nouvelle tentative...", "Network error while downloading PyTorch — retrying..."))
    log(tr("[ERREUR] PyTorch CUDA n’a pas pu être installé après 5 tentatives (réseau).", "[ERROR] PyTorch CUDA installation failed after 5 attempts (network error)."))
    log(tr("         Vérifie ta connexion, ton antivirus ou ton proxy, puis réessaie avec", "         Check your network, antivirus, or proxy settings, then retry using"))
    log(tr("         « Installer / MAJ PyTorch (GPU) ». L’entraînement requiert PyTorch.", "         “Install / Update PyTorch (GPU)”. Training requires PyTorch."))
    return False

# Torch CUDA EN PREMIER : evite que les deps tirent un torch recent (~123 MB) jete ensuite.
if _torch_is_ok():
    log("PyTorch " + _torch_ver() + tr(" CUDA déjà installé — téléchargement ignoré.", " CUDA already installed — skipping download."))
else:
    _install_torch_cuda(tr("Installation de PyTorch en premier (évite un double téléchargement)...", "Installing PyTorch first (avoids a double download)..."))

log(tr("Installation des dépendances (PyTorch CUDA déjà présent)...", "Installing dependencies (PyTorch CUDA already installed)..."))
# F25: every step's return code counts; a partial install no longer exits 0
_fails = []
if subprocess.call([VPY, "-m", "pip", "install", "-r", "requirements.txt", "-c", CONSTRAINTS_FILE], cwd=TARGET) != 0:
    _fails.append("requirements.txt")
if subprocess.call([VPY, "-m", "pip", "install", *{_APP_DEPS!r}, "-c", CONSTRAINTS_FILE], cwd=TARGET) != 0:
    _fails.append("deps app")

# Securite : si une dep a remplace le build CUDA, on le reinstalle.
if not _torch_is_ok():
    _install_torch_cuda("Une dep a modifie torch -> reassertion CUDA...")

log(tr("Migration pynvml → nvidia-ml-py (supprime le FutureWarning de PyTorch)...", "Migrating pynvml → nvidia-ml-py (removes the PyTorch FutureWarning)..."))
subprocess.call([VPY, "-m", "pip", "uninstall", "pynvml", "-y"], cwd=TARGET)
subprocess.call([VPY, "-m", "pip", "install", "nvidia-ml-py", "-c", CONSTRAINTS_FILE], cwd=TARGET)
if not _torch_is_ok():
    _fails.append("torch CUDA")
elif not {_triton_install_call("VPY", portable_py, shared_venv)}:
    _fails.append("Triton 3.8")
{_mamba_install_code("VPY")}
try: import os as _os; _os.remove(__file__)
except Exception: pass
if _fails:
    log(tr("[ERREUR] Installation incomplète : ", "[ERROR] Incomplete installation: ") + ", ".join(_fails) + tr(" — relance l’installation (ou « Installer / MAJ PyTorch (GPU) » pour PyTorch).", " — retry the installation (or use “Install / Update PyTorch (GPU)” for PyTorch)."))
    sys.exit(1)
log(tr("[OK] TERMINÉ !", "[OK] DONE!"))
"""
    _write(script_path, content)
    # The console runs the script with the engine folder as working directory: on a
    # fresh install it does not exist yet, and the process would not even start
    # (WinError 267 / QProcess "working directory does not exist").
    os.makedirs(target_path, exist_ok=True)
    return [portable_py, script_path], target_path


# ── 3) Réinstaller / compléter les dépendances (venv déjà là) ────────────────

def build_deps_only_script() -> tuple[list[str], str] | None:
    """Écrit update_deps_temp.py (deps manquantes + réassertion torch CUDA).
    Renvoie (cmd, cwd) ou None si venv absent."""
    venv_py = ep.shared_venv_python()
    if not os.path.exists(venv_py):
        return None
    base = ep.base_engine_path()
    rec = _torch_reco()
    torch_pkg, tv_pkg, whl_url = rec["install_pkgs"][0], rec["install_pkgs"][1], rec["whl_url"]
    want_ver = torch_pkg.split("==")[1] if "==" in torch_pkg else ""
    cuda_tag = rec.get("cuda_tag", "cu126")
    pkgs = _REQS.splitlines() + ["torchvision"]
    script_path = os.path.join(base, "update_deps_temp.py")
    content = f"""{_installer_i18n_code()}
import subprocess, sys, os, shutil
{_TRITON_HELPERS}
py_exe = r'{venv_py}'
_want_ver = "{want_ver}"
_cuda_tag = "{cuda_tag}"
def _torch_ok():
    try:
        _r = subprocess.run([py_exe, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=20)
        _it = _r.stdout.strip() if _r.returncode == 0 else ""
        return _it == _want_ver + "+" + _cuda_tag
    except Exception:
        return False
pkgs = {pkgs!r}
print(tr(">> Environnement :", ">> Environment:"), py_exe, flush=True)
_cf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "usrs_constraints.txt")
with open(_cf, "w", encoding="utf-8") as f: f.write({_CONSTRAINTS!r})
cmd = [py_exe, "-m", "pip", "install"] + pkgs + ["--no-warn-script-location", "-c", _cf]
try:
    subprocess.check_call([py_exe, "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call(cmd)
    _has_cuda = False
    _nvsmi = shutil.which("nvidia-smi")
    if not _nvsmi:
        for _cand in (r"C:\\Windows\\System32\\nvidia-smi.exe", r"C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"):
            if os.path.isfile(_cand):
                _nvsmi = _cand; break
    if _nvsmi:
        try:
            _r = subprocess.run([_nvsmi], capture_output=True, timeout=8)
            _has_cuda = _r.returncode == 0
        except Exception:
            pass
    if _has_cuda:
        _driver_warning = {rec.get("driver_warning", "")!r}
        if _driver_warning:
            print(">> [WARN] " + _driver_warning, flush=True)
        print(tr(">> Réinstallation de PyTorch CUDA (remplace la version CPU si présente)...", ">> Reinstalling PyTorch CUDA (replaces any CPU build)..."), flush=True)
        for _att in range(1, 6):
            print(tr(">> PyTorch, tentative ", ">> PyTorch, attempt ") + str(_att) + "/5...", flush=True)
            _rc = subprocess.call([py_exe, "-m", "pip", "install", "{torch_pkg}", "{tv_pkg}",
                                   "--index-url", "{whl_url}", "--no-cache-dir",
                                   "--retries", "5", "--timeout", "60"])
            if _rc == 0 and _torch_ok():
                break
            print(tr(">> Coupure réseau — nouvelle tentative...", ">> Network error — retrying..."), flush=True)
        else:
            raise RuntimeError(tr("PyTorch CUDA : échec après 5 tentatives.", "PyTorch CUDA: failed after 5 attempts."))
        if not {_triton_install_call("py_exe", ep.portable_python(), ep.shared_venv_dir())}:
            raise RuntimeError(tr("Triton 3.8 : échec de l’installation.", "Triton 3.8: installation failed."))
{_mamba_install_code("py_exe", "    ")}
    print(tr(">> [SUCCÈS] Toutes les dépendances sont installées.", ">> [SUCCESS] All dependencies are installed."), flush=True)
except Exception as e:
    print(tr(">> [ERREUR]", ">> [ERROR]"), e, flush=True); sys.exit(1)
try: import os as _os; _os.remove(__file__)
except Exception: pass
"""
    _write(script_path, content)
    return [venv_py, script_path], base


# ── 4) (Ré)installer PyTorch CUDA et Triton ──────────────────────────────────

def build_torch_install_script() -> tuple[list[str], str] | None:
    """Écrit install_torch_temp.py (build CUDA GPU-matched + Triton).
    Pour le bouton « Installer / MAJ PyTorch (GPU) ». None si venv absent."""
    venv_py = ep.shared_venv_python()
    if not os.path.exists(venv_py):
        return None
    base = ep.base_engine_path()
    rec = _torch_reco()
    torch_pkg, tv_pkg, whl_url = rec["install_pkgs"][0], rec["install_pkgs"][1], rec["whl_url"]
    label = f"{rec.get('torch_version', '?')} {rec.get('cuda_tag', '?')}"
    script_path = os.path.join(base, "install_torch_temp.py")
    want_ver = torch_pkg.split("==")[1] if "==" in torch_pkg else ""
    cuda_tag = rec.get("cuda_tag", "cu126")
    content = f"""{_installer_i18n_code()}
import subprocess, sys
{_TRITON_HELPERS}
py_exe = r'{venv_py}'
_want_ver = "{want_ver}"
_cuda_tag = "{cuda_tag}"
def _torch_ok():
    try:
        _r = subprocess.run([py_exe, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=20)
        _it = _r.stdout.strip() if _r.returncode == 0 else ""
        return _it == _want_ver + "+" + _cuda_tag
    except Exception:
        return False
print(tr(">> (Ré)installation de PyTorch {label} pour ce GPU...", ">> (Re)installing PyTorch {label} for this GPU..."), flush=True)
_driver_warning = {rec.get("driver_warning", "")!r}
if _driver_warning:
    print(">> [WARN] " + _driver_warning, flush=True)
# Pas de uninstall prealable (pip remplace) + RETRY reseau (download ~2.8 GB,
# sujet aux coupures SSL sur gros fichiers via AV/proxy).
_ok = False
for _att in range(1, 6):
    print(tr(">> Tentative ", ">> Attempt ") + str(_att) + "/5...", flush=True)
    _rc = subprocess.call([py_exe, "-m", "pip", "install", "{torch_pkg}", "{tv_pkg}",
                           "--index-url", "{whl_url}", "--no-cache-dir",
                           "--retries", "5", "--timeout", "60"])
    if _rc == 0 and _torch_ok():
        _ok = True; break
    print(tr(">> Coupure réseau pendant le téléchargement — nouvelle tentative...", ">> Network error during download — retrying..."), flush=True)
if _ok:
    if not {_triton_install_call("py_exe", ep.portable_python(), ep.shared_venv_dir())}:
        print(tr(">> [ERREUR] Triton 3.8 : échec de l’installation.", ">> [ERROR] Triton 3.8: installation failed."), flush=True)
        sys.exit(1)
    print(tr(">> [SUCCÈS] PyTorch CUDA et Triton installés.", ">> [SUCCESS] PyTorch CUDA and Triton installed."), flush=True)
else:
    print(tr(">> [ERREUR] Échec après 5 tentatives (réseau/antivirus/proxy). Réessaie plus tard.", ">> [ERROR] Failed after 5 attempts (network/antivirus/proxy). Try again later."), flush=True)
    sys.exit(1)
try: import os as _os; _os.remove(__file__)
except Exception: pass
"""
    _write(script_path, content)
    return [venv_py, script_path], base
