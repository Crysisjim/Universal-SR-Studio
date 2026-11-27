"""PSNR and SSIM for GT/SR folders or two checkpoints on the same validation set."""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QPlainTextEdit, QFileDialog, QComboBox, QStackedWidget,
)
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QFont

from qt_ui.i18n import get_lang, tr
from src.core import checkpoint_compare, engine_paths
from src.core.image_metrics import load01 as _load01, psnr as _psnr, ssim as _ssim

_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def _match_sr(gt_files, sr_dir):
    """GT name -> SR path: same file name, else same stem with any extension, else the
    single SR file starting with "<stem>_" (Quick Upscale adds a suffix: name_UP.png)."""
    sr = [f for f in os.listdir(sr_dir) if os.path.splitext(f)[1].lower() in _EXT]
    by_stem = {}
    for f in sr:
        by_stem.setdefault(os.path.splitext(f)[0], []).append(f)
    out = {}
    for g in gt_files:
        stem = os.path.splitext(g)[0]
        if g in sr:
            out[g] = g
        elif len(by_stem.get(stem, [])) == 1:
            out[g] = by_stem[stem][0]
        else:
            cand = [f for f in sr if os.path.splitext(f)[0].startswith(stem + "_")]
            if len(cand) == 1:
                out[g] = cand[0]
    return out


class _Worker(QThread):
    line = Signal(str)

    def __init__(self, gt, sr):
        super().__init__(); self.gt, self.sr = gt, sr

    def run(self):
        try:
            self._run()
        except Exception as e:  # always give the button back
            self.line.emit(f"❌ {e}")

    def _run(self):
        import numpy as np
        from PIL import Image
        files = [f for f in sorted(os.listdir(self.gt))
                 if os.path.splitext(f)[1].lower() in _EXT]
        if not files:
            self.line.emit("❌ " + tr("Aucune image dans le dossier GT.", "No image in the GT folder.")); return
        pairs = _match_sr(files, self.sr)
        psnrs, ssims, same = [], [], 0
        for f in files:
            if f not in pairs:
                self.line.emit(tr(f"… {f} : pas d'équivalent SR", f"… {f}: no matching SR")); continue
            sp = os.path.join(self.sr, pairs[f])
            try:
                a = _load01(os.path.join(self.gt, f))
                b = _load01(sp)
                if a.shape != b.shape:
                    self.line.emit(tr(f"   {f} : tailles différentes ({b.shape[1]}x{b.shape[0]} → "
                                      f"{a.shape[1]}x{a.shape[0]}), SR redimensionné",
                                      f"   {f}: sizes differ ({b.shape[1]}x{b.shape[0]} → "
                                      f"{a.shape[1]}x{a.shape[0]}), SR resized"))
                    b = np.asarray(Image.fromarray((np.clip(b, 0, 1) * 255).astype("uint8")).resize(
                        (a.shape[1], a.shape[0]), Image.BICUBIC), np.float32) / 255.0
                p = _psnr(a, b); s = _ssim(a, b)
                ssims.append(s)
                if p is None:
                    same += 1
                    self.line.emit(f"{f:40} PSNR   ∞ ({tr('identiques', 'identical')})  SSIM {s:.4f}")
                else:
                    psnrs.append(p)
                    self.line.emit(f"{f:40} PSNR {p:6.2f} dB  SSIM {s:.4f}")
            except Exception as e:
                self.line.emit(f"❌ {f} : {e}")
        if psnrs or same:
            self.line.emit("─" * 50)
            avg = f"PSNR {sum(psnrs) / len(psnrs):.2f} dB" if psnrs else "PSNR ∞"
            extra = tr(f"  ({same} paire(s) identique(s) hors moyenne PSNR)",
                       f"  ({same} identical pair(s) left out of the PSNR mean)") if same and psnrs else ""
            self.line.emit(tr("MOYENNE  ", "AVERAGE  ") + avg +
                           (f"  SSIM {sum(ssims) / len(ssims):.4f}" if ssims else "") + extra)


class _CheckpointWorker(QThread):
    line = Signal(str)
    event = Signal(object)

    def __init__(self, args, preview=None):
        super().__init__()
        self.args = args
        self.preview = preview

    def run(self):
        try:
            self._run()
        except Exception as e:
            self.line.emit(f"❌ {e}")

    def _run(self):
        py = engine_paths.any_engine_python()
        if not getattr(sys, "frozen", False) and all(importlib.util.find_spec(name) for name in ("torch", "spandrel")):
            py = sys.executable
        if not py:
            raise RuntimeError(tr("Python avec torch et Spandrel introuvable.",
                                  "No Python runtime with torch and Spandrel found."))
        paths, gt, lq = self.args
        cmd = [py, "-B", "-X", "utf8", checkpoint_compare.__file__, *map(str, paths), gt, lq, get_lang()]
        if self.preview is not None:
            cmd.append(self.preview)
        # PyInstaller's __file__ resolves within the bundle. The spec also ships the loose script there.
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            reported = False
            for line in proc.stdout:
                if line.startswith(checkpoint_compare.EVENT_PREFIX):
                    event = json.loads(line[len(checkpoint_compare.EVENT_PREFIX):])
                    reported |= event["kind"] == "error"
                    self.event.emit(event)
                elif line.strip():
                    self.line.emit(line.rstrip())
            code = proc.wait()
        if code and not reported:
            raise RuntimeError(tr(f"Le processus d'inférence a quitté avec le code {code}.",
                                  f"The inference process exited with code {code}."))


class MetricsPage(QWidget):
    compareRequested = Signal(str, bytes, bytes)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.worker = None
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        t = QLabel(tr("Métriques (PSNR / SSIM)", "Metrics (PSNR / SSIM)")); t.setObjectName("title")
        root.addWidget(t)
        self.mode = QComboBox()
        self.mode.addItems([tr("Dossiers GT et SR", "GT and SR folders"), tr("Sans EMA / EMA", "Non-EMA / EMA")])
        root.addWidget(self.mode)
        self.gt = self._row(root, tr("Dossier GT :", "GT Folder:"),
                            tr("Images de référence (vérité terrain, haute qualité).\n"
                            "Chaque résultat SR est comparé à l'image GT du même nom de fichier.",
                            "Reference images (ground truth, high quality).\n"
                            "Each SR result is compared to the GT image of the same file name."))
        self.forms = QStackedWidget()
        original = QWidget()
        sr_form = QVBoxLayout(original); sr_form.setContentsMargins(0, 0, 0, 0)
        self.sr = self._row(sr_form, tr("Dossier SR :", "SR Folder:"),
                            tr("Images produites par le modèle (super-résolues).\n"
                            "Même nom que le GT (extension libre, suffixe Quick Upscale « _UP » accepté).",
                            "Images produced by the model (super-resolved).\n"
                            "Same name as the GT (any extension, Quick Upscale \"_UP\" suffix accepted)."))
        self.forms.addWidget(original)
        checkpoint = QWidget()
        form = QVBoxLayout(checkpoint); form.setContentsMargins(0, 0, 0, 0)
        self.exp = self._row(form, tr("Dossier d’expérience", "Experiment folder"),
                             tr("Choisir l’expérience ou son dossier models. Les poids de resume_models sont aussi détectés.",
                                "Choose the experiment or its models folder. Weights in resume_models are also detected."),
                             self._experiment_start)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Itération", "Iteration")))
        self.iteration = QComboBox()
        self.iteration.setPlaceholderText(tr("Aucune itération appariée", "No paired iteration"))
        row.addWidget(self.iteration, 1)
        refresh = QPushButton("↻")
        refresh.setToolTip(tr("Rechercher les itérations disponibles", "Refresh available iterations"))
        refresh.clicked.connect(self._scan_iterations)
        row.addWidget(refresh)
        form.addLayout(row)
        self.lq = self._row(form, tr("Dossier LQ (facultatif)", "LQ folder (optional)"),
                            tr("Si vide, produit des LQ bicubiques à partir des GT à l’échelle des modèles.",
                               "If empty, makes bicubic LQ inputs from the GT at the models' scale."))
        self.forms.addWidget(checkpoint)
        root.addWidget(self.forms)

        self.btn = QPushButton(tr("Calculer", "Calculate")); self.btn.clicked.connect(self._run)
        root.addWidget(self.btn)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True)
        self.out.setFont(QFont("Consolas", 10)); self.out.setMaximumBlockCount(10000)
        root.addWidget(self.out, 1)

        self.preview_row = QWidget()
        row = QHBoxLayout(self.preview_row); row.setContentsMargins(0, 0, 0, 0)
        self.samples = QComboBox()
        row.addWidget(self.samples, 1)
        self.preview_btn = QPushButton(tr("Ouvrir dans le comparateur", "Open in Comparator"))
        self.preview_btn.clicked.connect(self._preview)
        row.addWidget(self.preview_btn)
        root.addWidget(self.preview_row)
        self.preview_row.hide()
        self._compare_args = None
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.exp.editingFinished.connect(self._scan_iterations)
        self.exp.textChanged.connect(self.iteration.clear)
        for edit in (self.gt, self.lq, self.exp):
            edit.textChanged.connect(self._invalidate)
        self.iteration.currentIndexChanged.connect(self._invalidate)
        self._mode_changed(0)

    def _mode_changed(self, index):
        self.forms.setCurrentIndex(index)
        self._invalidate()
        if index:
            self.btn.setToolTip(tr(
                "Exécute les deux modèles sur CPU. Les dimensions GT doivent correspondre "
                "exactement à l’échelle des LQ appariées.",
                "Runs both models on CPU. GT dimensions must match the exact scale of paired LQ images."))
        else:
            self.btn.setToolTip(tr(
                "Calcule PSNR et SSIM par image, puis la moyenne. Si les tailles diffèrent, "
                "le SR est redimensionné à la taille du GT.",
                "Computes PSNR and SSIM per image, then the average. If sizes differ, "
                "the SR is resized to the GT size."))

    @staticmethod
    def _experiment_start():
        for engine in (engine_paths.redux_path(), engine_paths.neosr_path()):
            folder = os.path.join(engine, "experiments")
            if os.path.isdir(folder):
                return folder
        return engine_paths.base_engine_path()

    def _row(self, parent, label, tip="", start=None):
        row = QHBoxLayout(); row.addWidget(QLabel(label))
        e = QLineEdit(); row.addWidget(e, 1)
        if tip:
            e.setToolTip(tip)
        b = QPushButton("…"); b.setObjectName("ghost"); b.setFixedWidth(40)
        b.setToolTip(tr("Parcourir pour choisir le dossier.", "Browse to choose the folder."))
        def pick():
            folder = QFileDialog.getExistingDirectory(self, tr("Dossier", "Folder"),
                                                       e.text() or (start() if start else ""))
            if folder:
                e.setText(folder)
                e.editingFinished.emit()
        b.clicked.connect(pick)
        row.addWidget(b); parent.addLayout(row)
        return e

    def _run(self):
        if self.mode.currentIndex() == 1:
            self._run_checkpoints()
            return
        gt, sr = self.gt.text().strip(), self.sr.text().strip()
        if not os.path.isdir(gt) or not os.path.isdir(sr):
            self.out.setPlainText(tr("❌ Dossiers GT/SR invalides.", "❌ Invalid GT/SR folders.")); return
        self.out.clear()
        self._start(_Worker(gt, sr))

    def _scan_iterations(self):
        selected = self.iteration.currentText()
        try:
            pairs = checkpoint_compare.checkpoint_pairs(self.exp.text().strip())
        except OSError as e:
            self.out.setPlainText(f"❌ {e}")
            return
        if [(self.iteration.itemText(i), self.iteration.itemData(i)) for i in range(self.iteration.count())] == [
            (str(i), paths) for i, paths in pairs.items()
        ]:
            return
        self.iteration.clear()
        for step, paths in pairs.items():
            self.iteration.addItem(str(step), paths)
        if selected in {str(i) for i in pairs}:
            self.iteration.setCurrentText(selected)
        elif pairs:
            self.iteration.setCurrentIndex(0)

    def _invalidate(self):
        self._compare_args = None
        self.samples.clear()
        self.preview_row.hide()

    def _run_checkpoints(self):
        gt, lq = self.gt.text().strip(), self.lq.text().strip()
        if not os.path.isdir(gt) or (lq and not os.path.isdir(lq)):
            self.out.setPlainText(tr("❌ Dossiers GT/LQ invalides.", "❌ Invalid GT/LQ folders."))
            return
        self._scan_iterations()
        paths = self.iteration.currentData()
        if not paths:
            self.out.setPlainText(tr("❌ Choisir une expérience avec les deux checkpoints à la même itération.",
                                     "❌ Choose an experiment with both checkpoints at the same iteration."))
            return
        self._invalidate()
        self._compare_args = (paths, os.path.abspath(gt), os.path.abspath(lq) if lq else "")
        self.out.setPlainText(tr("Inférence CPU · LQ appariées", "CPU inference · Paired LQ") if lq else
                              tr("Inférence CPU · LQ bicubiques générées depuis le GT",
                                 "CPU inference · Bicubic LQ generated from the GT"))
        self._start(_CheckpointWorker(self._compare_args))

    def _preview(self):
        if self._compare_args and self.samples.count():
            self._start(_CheckpointWorker(self._compare_args, self.samples.currentText()))

    def _start(self, worker):
        self.btn.setEnabled(False); self.btn.setText(tr("Calcul…", "Computing…"))
        self.preview_btn.setEnabled(False)
        self.mode.setEnabled(False)
        self.forms.setEnabled(False)
        self.gt.setEnabled(False)
        self.samples.setEnabled(False)
        self.worker = worker
        self.worker.line.connect(self.out.appendPlainText)
        if isinstance(self.worker, _CheckpointWorker):
            self.worker.event.connect(self._checkpoint_event)
        self.worker.finished.connect(self._done)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def _checkpoint_event(self, event):
        kind = event["kind"]
        if kind in ("image", "summary"):
            labels = []
            for tag, (p, s) in zip((tr("Sans EMA", "Non-EMA"), "EMA"), event["values"]):
                p = "∞" if p is None else f"{p:.2f} dB"
                labels.append(f"{tag}  PSNR {p}  SSIM {s:.4f}")
            if kind == "image":
                name = event["stem"]
                self.samples.addItem(name)
            else:
                n = event["count"]
                name = tr(f"Ensemble ({n}) · PSNR sur l’EQM moyenne",
                          f"Dataset ({n}) · PSNR from mean MSE")
                self.preview_row.show()
            self.out.appendPlainText(f"{name}  |  " + "  |  ".join(labels))
        elif kind == "skip":
            self.out.appendPlainText(tr(f"Ignorée {event['stem']} : {event['reason']}",
                                        f"Skipped {event['stem']}: {event['reason']}"))
        elif kind == "preview":
            self.compareRequested.emit(event["stem"], *map(base64.b64decode, event["images"]))
        else:
            prefix = "❌ " if kind == "error" else ""
            self.out.appendPlainText(prefix + event["text"])

    def _done(self):
        self.btn.setEnabled(True); self.btn.setText(tr("Calculer", "Calculate")); self.worker = None
        self.mode.setEnabled(True)
        self.forms.setEnabled(True)
        self.gt.setEnabled(True)
        self.samples.setEnabled(True)
        self.preview_btn.setEnabled(True)
