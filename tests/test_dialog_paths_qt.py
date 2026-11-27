import os
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QFileDialog, QGridLayout, QMessageBox, QPushButton

from qt_ui.i18n import tr
from qt_ui.tabs.config_tab import ConfigTab
from qt_ui.tabs.tools_pages.converter import ConverterPage
from qt_ui.tabs.tools_pages.quick_upscale import QuickUpscalePage
from qt_ui.tabs.tools_pages.tools_extra import HistoryPage, LMDBPage
from src.core import training_history
from test_dialog_paths import DialogPathsFixture


def browse_button(field, offset=1):
    pending = [field.parentWidget().layout()]
    while pending:
        layout = pending.pop()
        index = layout.indexOf(field)
        if index >= 0:
            if isinstance(layout, QGridLayout):
                row, column, _, _ = layout.getItemPosition(index)
                item = layout.itemAtPosition(row, column + offset)
            else:
                item = layout.itemAt(index + offset)
            button = item.widget()
            if isinstance(button, QPushButton):
                return button
            break
        pending.extend(item.layout() for i in range(layout.count())
                       if (item := layout.itemAt(i)).layout() is not None)
    raise AssertionError(f"Browse button not found for {field.toolTip()}")


class DialogPathsQtTest(DialogPathsFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.calls = []
        self.selection = ""
        for method in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
            self.enterContext(patch.object(QFileDialog, method, self.fake_dialog(method)))
        for method in ("information", "critical", "warning", "question"):
            self.enterContext(patch.object(QMessageBox, method, return_value=QMessageBox.Yes))

    def fake_dialog(self, method):
        def pick(parent, title, directory, *args):
            self.calls.append((method, Path(directory)))
            if method == "getExistingDirectory":
                return self.selection
            if method == "getOpenFileNames":
                return ([self.selection] if self.selection else []), ""
            return self.selection, ""
        return pick

    def click(self, button, method, directory, selection=""):
        self.calls.clear()
        self.selection = str(selection)
        button.click()
        self.assertEqual(self.calls, [(method, Path(directory))])

    def test_config_buttons_for_both_engines(self):
        tab = ConfigTab(self.settings)
        load = next(b for b in tab.findChildren(QPushButton)
                    if b.text() == tr("📂 Charger Config", "📂 Load Config"))
        save = next(b for b in tab.findChildren(QPushButton)
                    if b.text() == tr("💾 Sauvegarder", "💾 Save"))
        final = self.base / "Final model"
        models = self.root / "Models elsewhere"
        models.mkdir()
        model = models / "pretrain.pth"
        model.touch()
        for engine, subfolder, ext, engine_dir in (
            ("TraiNNer-Redux", "trainner_redux", ".yml", "traiNNer-redux"),
            ("NeoSR", "neosr", ".toml", "neosr"),
        ):
            with self.subTest(engine=engine):
                self.settings.delete("last_dir_options")
                self.settings.delete("last_dir_model")
                tab.engine_combo.setCurrentText(engine)
                tab.fields["name"].setText("dialog_test")
                tab.fields["pretrain_model"].clear()
                options = self.base / "Option Custom" / subfolder
                self.click(load, "getOpenFileName", options)
                self.click(browse_button(tab.fields["pretrain_model"]), "getOpenFileName", final, model)
                self.click(browse_button(tab.fields["resume_state"]), "getOpenFileName",
                           self.base / engine_dir / "experiments")
                for key in ("dataroot_gt", "dataroot_lq", "val_gt", "val_lq"):
                    self.click(browse_button(tab.fields[key]), "getExistingDirectory", self.base / "datasets")
                destination = self.root / f"saved_{subfolder}"
                destination.mkdir()
                saved = destination / f"saved{ext}"
                self.click(save, "getSaveFileName", options / f"dialog_test{ext}", saved)
                self.assertTrue(saved.is_file())
                self.assertTrue(Path(f"{saved}.uss.json").is_file())
                self.click(load, "getOpenFileName", destination, saved)
                self.assertEqual(tab.fields["name"].text(), "dialog_test")
                self.assertEqual(Path(self.settings.get("last_dir_model")), models)
                self.assertEqual(Path(self.settings.get("last_dir_options")), destination)

    def test_quick_upscale_and_converter_buttons(self):
        quick = QuickUpscalePage(self.settings)
        converter = ConverterPage(self.settings)
        final = self.base / "Final model"
        self.click(browse_button(quick.model), "getOpenFileName", final)
        self.click(browse_button(converter.pth_edit), "getOpenFileName", final)
        model_out = self.root / "Exports"
        model_out.mkdir()
        self.click(browse_button(converter.out_edit), "getExistingDirectory", final, model_out)
        self.click(browse_button(quick.model), "getOpenFileName", final)
        pictures = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
        videos = QStandardPaths.writableLocation(QStandardPaths.MoviesLocation)
        source = self.root / "Source"
        source.mkdir()
        image = source / "image.png"
        image.touch()
        self.click(browse_button(quick.inp), "getOpenFileName", pictures, image)
        self.click(quick.bo, "getExistingDirectory", source)
        quick.inp.clear()
        self.click(browse_button(quick.inp, offset=3), "getOpenFileName", videos)
        self.click(browse_button(quick.inp, offset=2), "getExistingDirectory", source)
        output = self.root / "Output"
        output.mkdir()
        self.click(quick.bo, "getExistingDirectory", pictures, output)
        quick.out.setText(str(self.root / "missing"))
        self.click(quick.bo, "getExistingDirectory", output)
        self.assertEqual(Path(self.settings.get("last_dir_model_out")), model_out)
        self.assertEqual(Path(self.settings.get("last_dir_output")), output)
        self.assertEqual(self.settings.get("last_dir_video"), "")

    def test_lmdb_buttons_and_benchmark_export(self):
        lmdb = LMDBPage(self.settings)
        datasets = self.base / "datasets"
        self.click(browse_button(lmdb.dst), "getExistingDirectory", datasets)
        chosen = self.root / "GT"
        chosen.mkdir()
        self.click(browse_button(lmdb.src), "getExistingDirectory", datasets, chosen)
        self.click(browse_button(lmdb.dst), "getExistingDirectory", chosen)
        self.assertEqual(Path(lmdb.src.text()), chosen)
        exported = self.root / "benchmark.txt"
        self.calls.clear()
        self.selection = str(exported)
        with patch.object(training_history, "DB_PATH", self.root / "history.db"):
            history = HistoryPage(self.settings)
            export = next(b for b in history.findChildren(QPushButton)
                          if b.text() == tr("💾 Exporter Benchmark TXT", "💾 Export Benchmark TXT"))
            export.click()
        [(method, path)] = self.calls[-1:]
        self.assertEqual(method, "getSaveFileName")
        self.assertEqual(path.parent, self.base / "benchmark_results")
        self.assertRegex(path.name, r"^benchmark_\d{8}_\d{6}\.txt$")
        self.assertTrue(exported.is_file())
        self.assertEqual(Path(self.settings.get("last_dir_benchmark")), self.root)
