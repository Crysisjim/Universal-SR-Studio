import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from PySide6.QtCore import QStandardPaths

from qt_ui import dialog_paths
from src.core import engine_paths, settings


class DialogPathsFixture:
    def setUp(self):
        # Inherit the worktree ACL. Windows Python 3.13+ gives TemporaryDirectory
        # a private ACL that a restricted process may be unable to access.
        self.root = Path(__file__).resolve().parent / f"dialog_paths_{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.base = self.root / "USRS test"
        self.enterContext(patch.dict(os.environ, USRS_EXPERIMENTAL_ROOT=str(self.base)))
        self.enterContext(patch.object(settings, "SETTINGS_FILE", self.root / "settings.json"))
        self.settings = settings.SettingsManager()


class DialogPathsTest(DialogPathsFixture, unittest.TestCase):
    def test_defaults_for_every_kind_and_missing_current_path(self):
        pictures = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
        videos = QStandardPaths.writableLocation(QStandardPaths.MoviesLocation)
        expected = {
            "options": self.base / "Option Custom",
            "model": self.base / "Final model",
            "model_out": self.base / "Final model",
            "dataset": self.base / "datasets",
            "dataset_log": self.base / "datasets",
            "experiments": self.base / "experiments",
            "images": pictures,
            "video": videos,
            "media": pictures,
            "output": pictures,
            "benchmark": self.base / "benchmark_results",
            "runtime": Path(sys.executable).parent,
            "engine": self.base,
            "temp": tempfile.gettempdir(),
        }
        for kind, folder in expected.items():
            with self.subTest(kind=kind):
                self.assertEqual(Path(dialog_paths.start_dir(kind, self.root / "missing", self.settings)),
                                 Path(folder))
                if isinstance(folder, Path) and folder.is_relative_to(self.base):
                    self.assertTrue(folder.is_dir())

    def test_engine_options_and_experiments(self):
        for engine, options, engine_dir in (
            ("TraiNNer-Redux", "trainner_redux", "traiNNer-redux"),
            ("NeoSR", "neosr", "neosr"),
        ):
            with self.subTest(engine=engine):
                self.settings.set("engine", engine)
                for kind, folder in (
                    ("options", self.base / "Option Custom" / options),
                    ("experiments", self.base / engine_dir / "experiments"),
                    ("engine", self.base / engine_dir),
                ):
                    self.assertEqual(Path(dialog_paths.start_dir(kind, settings=self.settings)), folder)
                    self.assertTrue(folder.is_dir())
        redux = dialog_paths.start_dir("options", settings=self.settings, engine="Redux")
        self.assertEqual(Path(redux), self.base / "Option Custom" / "trainner_redux")

    def test_model_fallback_and_model_export(self):
        experiments = self.base / "experiments"
        experiments.mkdir(parents=True)
        self.assertEqual(Path(dialog_paths.start_dir("model")), experiments)
        final = self.base / "Final model"
        self.assertEqual(Path(dialog_paths.start_dir("model_out")), final)
        self.assertTrue(final.is_dir())
        self.assertEqual(Path(dialog_paths.start_dir("model")), final)

    def test_current_path_then_persisted_folder_for_each_kind(self):
        current = self.root / "current"
        current.mkdir()
        existing_file = current / "item.ext"
        existing_file.touch()
        expected = {}
        for kind in ("options", "model", "model_out", "dataset", "dataset_log", "experiments",
                     "images", "video", "media", "output", "benchmark", "runtime", "engine", "temp"):
            folder = self.root / kind
            folder.mkdir()
            dialog_paths.remember(kind, folder, self.settings)
            expected[kind] = folder

        reloaded = settings.SettingsManager()
        for kind, folder in expected.items():
            with self.subTest(kind=kind):
                self.assertEqual(Path(reloaded.get(f"last_dir_{kind}")), folder)
                self.assertEqual(Path(dialog_paths.start_dir(kind, current, reloaded)), current)
                self.assertEqual(Path(dialog_paths.start_dir(kind, f' "{existing_file}" ', reloaded)), current)
                self.assertEqual(Path(dialog_paths.start_dir(kind, current / "missing", reloaded)), folder)

    def test_new_save_file_and_unavailable_memory(self):
        dialog_paths.remember("options", self.root / "new.yml", self.settings)
        dialog_paths.remember("options", "", self.settings)
        dialog_paths.remember("options", self.root / "missing" / "new.yml", self.settings)
        self.assertEqual(Path(dialog_paths.start_dir("options", settings=self.settings)), self.root)
        self.settings.set("last_dir_options", str(self.root / "missing"))
        self.assertEqual(Path(dialog_paths.start_dir("options", settings=self.settings)),
                         self.base / "Option Custom")

    def test_source_fallback_and_shared_runtime(self):
        source = self.root / "frame.png"
        source.touch()
        for kind in ("output", "dataset_log"):
            with self.subTest(kind=kind):
                self.assertEqual(Path(dialog_paths.start_dir(kind, source=source)), self.root)
                self.assertEqual(Path(dialog_paths.start_dir(kind, source=self.root)), self.root)
                folder = self.root / kind
                folder.mkdir()
                dialog_paths.remember(kind, folder, self.settings)
                self.assertEqual(Path(dialog_paths.start_dir(kind, source=source)), folder)
        python = Path(engine_paths.shared_venv_python())
        python.parent.mkdir(parents=True)
        python.touch()
        self.assertEqual(Path(dialog_paths.start_dir("runtime")), python.parent)
