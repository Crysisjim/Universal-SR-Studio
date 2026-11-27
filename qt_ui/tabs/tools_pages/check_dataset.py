"""
check_dataset.py — Tools › Check Dataset (PySide6). Folder picker + integrity check
via src.core.dataset_tools.DatasetTools.check_integrity (off-thread, streamed log).
"""
from __future__ import annotations

import os
import math

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QPlainTextEdit, QFileDialog, QListWidget, QMessageBox, QSpinBox,
)
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QFont

from qt_ui import dialog_paths
from qt_ui.i18n import tr
from src.core.dataset_tools import DatasetTools, reject_pairs, restore_rejected_pairs, score_pairs


class _CheckWorker(QThread):
    line = Signal(str)
    result = Signal(object)

    def __init__(self, operation, folder, lq_folder=None, payload=None):
        super().__init__()
        self.operation = operation
        self.folder = folder
        self.lq_folder = lq_folder or None
        self.payload = payload

    def run(self):
        try:
            if self.operation == "score":
                self.result.emit(score_pairs(self.folder, self.lq_folder, self.line.emit))
            elif self.operation == "reject":
                self.result.emit(reject_pairs(self.folder, self.lq_folder, self.payload))
            elif self.operation == "restore":
                self.result.emit(restore_rejected_pairs(self.payload, self.folder, self.lq_folder))
            else:
                DatasetTools().check_integrity(self.folder, callback=self.line.emit, lq_folder_path=self.lq_folder)
        except Exception as e:
            self.line.emit(f"❌ {e}")


class CheckDatasetPage(QWidget):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.worker = None
        self._scores = []
        self._last_manifest = ""
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        t = QLabel(tr("Vérifier le dataset", "Check Dataset")); t.setObjectName("title")
        root.addWidget(t)
        root.addWidget(QLabel(tr("Vérifie l'intégrité des images d'un dossier (corrompues, illisibles…).", "Checks the integrity of a folder's images (corrupted, unreadable…).")))

        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Dossier HR :", "HR Folder:")))
        self.edit = QLineEdit(); row.addWidget(self.edit, 1)
        self.edit.setToolTip(tr("Dossier d'images à vérifier (HR, train ou val).\n"
                             "L'analyse parcourt aussi les sous-dossiers.", "Image folder to check (HR, train or val).\nThe analysis also scans subfolders."))
        b = QPushButton("…"); b.setObjectName("ghost"); b.setFixedWidth(40)
        b.setToolTip(tr("Parcourir pour choisir le dossier à vérifier.", "Browse to choose the folder to check."))
        b.clicked.connect(self._pick); row.addWidget(b)
        root.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel(tr("Dossier LQ (optionnel) :", "LQ Folder (optional):")))
        self.edit_lq = QLineEdit(); row2.addWidget(self.edit_lq, 1)
        self.edit_lq.setToolTip(tr(
            "Optionnel — si renseigné, vérifie aussi que chaque image HR a bien\n"
            "une contrepartie LQ du même nom, et que les résolutions HR/LQ ont\n"
            "un ratio entier cohérent sur les deux axes.",
            "Optional — if set, also checks that every HR image has a matching\n"
            "LQ counterpart with the same name, and that HR/LQ resolutions have\n"
            "a consistent integer ratio on both axes."))
        b2 = QPushButton("…"); b2.setObjectName("ghost"); b2.setFixedWidth(40)
        b2.setToolTip(tr("Parcourir pour choisir le dossier LQ (optionnel).", "Browse to choose the LQ folder (optional)."))
        b2.clicked.connect(self._pick_lq); row2.addWidget(b2)
        root.addLayout(row2)

        row3 = QHBoxLayout()
        self.btn = QPushButton(tr("Vérifier", "Check")); self.btn.clicked.connect(self._run); row3.addWidget(self.btn)
        self.btn.setToolTip(tr("Ouvre chaque image et signale les fichiers corrompus, illisibles,\n"
                            "tronqués ou au mauvais format. Si un dossier LQ est renseigné, vérifie\n"
                            "aussi les paires manquantes et la cohérence des résolutions.\n"
                            "Aucune image n'est modifiée ni supprimée.",
                            "Opens each image and reports corrupted, unreadable,\ntruncated or wrong-format files. If an LQ folder is set, also checks\n"
                            "for missing pairs and resolution consistency.\nNo image is modified or deleted."))
        row3.addStretch(1)
        root.addLayout(row3)

        row4 = QHBoxLayout()
        self.percent = QSpinBox()
        self.percent.setRange(1, 100); self.percent.setValue(10); self.percent.setSuffix(" %")
        self.percent.valueChanged.connect(self._show_worst)
        row4.addWidget(self.percent)
        self.rank = QPushButton(tr("Lister les pires paires", "List worst pairs"))
        self.rank.setToolTip(tr(
            "Classe les paires valides selon le PSNR, le SSIM et le décalage par corrélation de phase. "
            "Le nombre de paires est arrondi au supérieur.",
            "Ranks valid pairs by PSNR, SSIM and phase-correlation shift. The pair count is rounded up."))
        self.rank.clicked.connect(self._rank)
        row4.addWidget(self.rank)
        self.reject = QPushButton(tr("Déplacer la liste…", "Move listed pairs…"))
        self.reject.clicked.connect(self._reject)
        self.reject.setEnabled(False)
        row4.addWidget(self.reject)
        self.restore = QPushButton(tr("Restaurer via CSV…", "Restore from CSV…"))
        self.restore.clicked.connect(self._restore)
        row4.addWidget(self.restore)
        root.addLayout(row4)

        self.ranked = QListWidget()
        self.ranked.setFont(QFont("Consolas", 10))
        self.ranked.hide()
        root.addWidget(self.ranked, 2)
        self.out = QPlainTextEdit(); self.out.setReadOnly(True)
        self.out.setFont(QFont("Consolas", 10)); self.out.setMaximumBlockCount(5000)
        root.addWidget(self.out, 1)
        self._busy_widgets = (self.edit, self.edit_lq, b, b2, self.btn, self.rank, self.restore, self.percent)
        self.edit.textChanged.connect(self._invalidate)
        self.edit_lq.textChanged.connect(self._invalidate)

    def _pick(self):
        start = dialog_paths.start_dir("dataset", self.edit.text(), self.settings)
        p = QFileDialog.getExistingDirectory(self, tr("Dossier dataset", "Dataset folder"), start)
        if p:
            dialog_paths.remember("dataset", p, self.settings)
            self.edit.setText(p)

    def _pick_lq(self):
        start = dialog_paths.start_dir("dataset", self.edit_lq.text(), self.settings)
        p = QFileDialog.getExistingDirectory(self, tr("Dossier LQ (optionnel)", "LQ folder (optional)"), start)
        if p:
            dialog_paths.remember("dataset", p, self.settings)
            self.edit_lq.setText(p)

    def _run(self):
        self._start("check")

    def _rank(self):
        self._invalidate()
        self._start("score")

    def _start(self, operation, payload=None):
        if self.worker is not None:
            return
        folder = self.edit.text().strip()
        lq_folder = self.edit_lq.text().strip()
        if not folder or not os.path.isdir(folder):
            self.out.setPlainText(tr("❌ Dossier introuvable.", "❌ Folder not found."))
            return
        if lq_folder and not os.path.isdir(lq_folder):
            self.out.setPlainText(tr("❌ Dossier LQ introuvable.", "❌ LQ folder not found."))
            return
        if operation != "check" and not lq_folder:
            self.out.setPlainText(tr("❌ Dossier LQ requis.", "❌ LQ folder required."))
            return
        self.out.clear()
        self.out.appendPlainText(tr("Traitement…", "Processing…"))
        self.worker = _CheckWorker(operation, folder, lq_folder, payload)
        self.worker.line.connect(self.out.appendPlainText)
        self.worker.result.connect(self._receive)
        self.worker.finished.connect(self._done)
        self.worker.finished.connect(self.worker.deleteLater)
        for widget in self._busy_widgets:
            widget.setEnabled(False)
        self.reject.setEnabled(False)
        self.worker.start()

    def _done(self):
        self.worker = None
        for widget in self._busy_widgets:
            widget.setEnabled(True)
        self.reject.setEnabled(bool(self._scores))

    def _invalidate(self):
        self._scores = []
        self._show_worst()

    def _worst(self):
        return self._scores[:math.ceil(len(self._scores) * self.percent.value() / 100)]

    def _show_worst(self):
        self.ranked.clear()
        for row in self._worst():
            p = "∞" if row.psnr is None else f"{row.psnr:.2f} dB"
            shift = "—" if row.shift is None else f"({row.shift[0]:+.2f}, {row.shift[1]:+.2f}) px"
            self.ranked.addItem(tr(f"{row.stem}  |  PSNR {p}  SSIM {row.ssim:.4f}  Décalage {shift}",
                                   f"{row.stem}  |  PSNR {p}  SSIM {row.ssim:.4f}  Shift {shift}"))
        self.ranked.setVisible(bool(self._scores))
        self.reject.setEnabled(bool(self._scores) and self.worker is None)

    def _reject(self):
        rows = self._worst()
        n = len(rows)
        if n and QMessageBox.question(
            self, tr("Déplacer les paires", "Move pairs"),
            tr(f"Déplacer les {n} paires listées vers les dossiers voisins _rejected ? "
               "Un CSV permettra de les restaurer.",
               f"Move the {n} listed pairs to the neighboring _rejected folders? "
               "A CSV log will allow you to restore them."),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes:
            self._invalidate()
            self._start("reject", rows)

    def _restore(self):
        start = dialog_paths.start_dir("dataset_log", self._last_manifest, self.settings, source=self.edit.text())
        path, _ = QFileDialog.getOpenFileName(self, tr("Journal des rejets", "Rejection log"), start, "CSV (*.csv)")
        if path:
            dialog_paths.remember("dataset_log", path, self.settings)
            self._invalidate()
            self._start("restore", path)

    def _receive(self, value):
        if self.worker.operation == "score":
            self._scores = value
            self._show_worst()
            n = len(value)
            self.out.appendPlainText(tr(f"{n} paire(s) évaluée(s).", f"{n} pair(s) scored."))
        elif self.worker.operation == "reject":
            self._last_manifest = str(value)
            self.out.appendPlainText(tr(f"Paires déplacées. Journal : {value}", f"Pairs moved. Log: {value}"))
        elif self.worker.operation == "restore":
            self.out.appendPlainText(tr(f"{value} paire(s) restaurée(s).", f"{value} pair(s) restored."))
