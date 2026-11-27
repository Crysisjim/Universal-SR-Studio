"""Resolve file dialog locations and persist one last directory per kind.

Kinds: options (configs), model (weights to load), model_out (model exports),
dataset (including LMDB), dataset_log (rejection manifests), experiments
(checkpoints and resume states), images, video, media (mixed picker), output
(processed media), benchmark, runtime, engine and temp.
"""

import os
import sys
import tempfile

from PySide6.QtCore import QStandardPaths

from src.core import engine_paths
from src.core.settings import SettingsManager


def _directory(path, *, allow_new_file=False):
    if not path:
        return ""
    path = os.fspath(path).strip().strip('"')
    if not path:
        return ""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        return path
    if allow_new_file or os.path.isfile(path):
        parent = os.path.dirname(path)
        if os.path.isdir(parent):
            return parent
    return ""


def start_dir(kind, current="", settings=None, *, engine=None, source="") -> str:
    """Prefer the current path's folder, the last folder for kind, then a default.

    Engine defaults to the saved selection. Pass it explicitly for a local
    engine selection. Source supplies a fallback for media outputs and dataset logs.
    """
    if settings is None:
        settings = SettingsManager()
    folder = _directory(current)
    if folder:
        return folder
    last = settings.get(f"last_dir_{kind}", "")
    if last and os.path.isdir(last):
        return os.path.abspath(last)

    base = engine_paths.base_engine_path()
    selected = str(settings.get("engine", "") if engine is None else engine).lower()
    if "redux" in selected:
        options_subdir, engine_root = "trainner_redux", engine_paths.redux_path()
    elif "neosr" in selected:
        options_subdir, engine_root = "neosr", engine_paths.neosr_path()
    else:
        options_subdir, engine_root = "", base

    if kind in ("output", "dataset_log") and (folder := _directory(source)):
        return folder
    if kind in ("images", "video", "media", "output"):
        location = (QStandardPaths.MoviesLocation if kind == "video"
                    else QStandardPaths.PicturesLocation)
        return QStandardPaths.writableLocation(location) or engine_paths.user_home()
    if kind == "temp":
        return tempfile.gettempdir()
    if kind == "runtime":
        return (_directory(engine_paths.shared_venv_python())
                or _directory(engine_paths.runtimes_path())
                or os.path.dirname(sys.executable))

    models = os.path.join(base, "Final model")
    shared_experiments = os.path.join(base, "experiments")
    if kind == "model" and not os.path.isdir(models) and os.path.isdir(shared_experiments):
        return os.path.abspath(shared_experiments)
    workspace = {
        "options": os.path.join(base, "Option Custom", options_subdir),
        "model": models,
        "model_out": models,
        "dataset": os.path.join(base, "datasets"),
        "dataset_log": os.path.join(base, "datasets"),
        "experiments": os.path.join(engine_root, "experiments"),
        "benchmark": os.path.join(base, "benchmark_results"),
        "engine": _directory(engine_root) or base,
    }
    folder = os.path.abspath(workspace[kind])
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError:
        return _directory(base) or engine_paths.user_home()
    return folder


def remember(kind, path, settings=None):
    """Remember the accepted folder, including the parent of a new save file."""
    folder = _directory(path, allow_new_file=True)
    if folder:
        if settings is None:
            settings = SettingsManager()
        settings.set(f"last_dir_{kind}", folder)
