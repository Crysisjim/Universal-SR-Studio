"""
descale.py — Tools › Descale / Résolution native (PySide6).

Detects the native production height of an upscaled image (or video frame)
by sweeping candidate heights with `src.core.descale_tool.getnative`, plotting
the relative re-upscale error curve with QPainter, and batch-descaling a folder
of images to PNG.
"""
from __future__ import annotations

import math
import os
import tempfile

from PySide6.QtCore import Qt, QThread, Signal, QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from qt_ui.i18n import tr

_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts", ".wmv", ".flv"}
_MEDIA_FILTER = (
    tr("Images & Vidéos", "Images & Videos")
    + " (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts);;"
    + tr("Tous les fichiers", "All files")
    + " (*)"
)

_KERNEL_ITEMS = [
    ("catmull-rom", "Bicubic — Catmull-Rom (b=0, c=0.5)"),
    ("mitchell", "Bicubic — Mitchell (b=1/3, c=1/3)"),
    ("hermite", "Bicubic — Hermite (b=0, c=0)"),
    ("sharp_bicubic", "Bicubic — Sharp (b=0, c=1)"),
    ("bicubic", tr("Bicubic — Personnalisé (b, c)", "Bicubic — Custom (b, c)")),
    ("bilinear", "Bilinear"),
    ("lanczos", "Lanczos"),
    ("spline16", "Spline16"),
    ("spline36", "Spline36"),
]


class _ErrorCurveWidget(QWidget):
    """QPainter chart showing relative error vs candidate height + local minima."""

    candidateClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(230)
        self._heights: list[int] = []
        self._errors: list[float] = []
        self._candidates: list[dict] = []
        self._log_scale: bool = True
        self._marker_rects: list[tuple[QRectF, int]] = []

    def set_log_scale(self, enabled: bool) -> None:
        self._log_scale = bool(enabled)
        self.update()

    def set_data(self, heights: list[int], errors: list[float], candidates: list[dict]) -> None:
        self._heights = list(heights)
        self._errors = list(errors)
        self._candidates = list(candidates)
        self.update()

    def clear(self) -> None:
        self._heights.clear()
        self._errors.clear()
        self._candidates.clear()
        self._marker_rects.clear()
        self.update()

    def mousePressEvent(self, ev):
        pos = ev.position()
        for rect, h in self._marker_rects:
            if rect.contains(pos):
                self.candidateClicked.emit(h)
                return
        super().mousePressEvent(ev)

    def _y_val(self, e: float) -> float:
        if self._log_scale:
            return math.log10(max(e, 1e-10))
        return e

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        # Card background
        p.fillRect(self.rect(), QColor("#111827"))
        p.setPen(QPen(QColor("#374151"), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 6, 6)

        if not self._heights or not self._errors:
            p.setPen(QColor("#9ca3af"))
            p.drawText(
                self.rect(),
                Qt.AlignCenter,
                tr(
                    "Lancez une analyse pour afficher la courbe d'erreur.",
                    "Run an analysis to display the error curve.",
                ),
            )
            p.end()
            return

        pad_l, pad_r, pad_t, pad_b = 58, 18, 22, 32
        plot = QRectF(pad_l, pad_t, max(10, w - pad_l - pad_r), max(10, h - pad_t - pad_b))

        h_min, h_max = self._heights[0], self._heights[-1]
        if h_max <= h_min:
            h_max = h_min + 1

        ys = [self._y_val(e) for e in self._errors]
        y_min, y_max = min(ys), max(ys)
        if abs(y_max - y_min) < 1e-9:
            y_min -= 1.0
            y_max += 1.0
        else:
            margin = (y_max - y_min) * 0.08
            y_min -= margin
            y_max += margin

        def to_pt(hv: float, yv: float) -> QPointF:
            nx = (hv - h_min) / (h_max - h_min)
            ny = (yv - y_min) / (y_max - y_min)
            return QPointF(plot.left() + nx * plot.width(), plot.bottom() - ny * plot.height())

        # Grid lines
        p.setPen(QPen(QColor("#1f2937"), 1, Qt.DashLine))
        font = QFont()
        font.setPixelSize(10)
        p.setFont(font)
        for i in range(5):
            frac = i / 4.0
            gy = plot.bottom() - frac * plot.height()
            p.drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy))
            yv = y_min + frac * (y_max - y_min)
            lbl = f"1e{yv:.1f}" if self._log_scale else f"{yv:.2e}"
            p.setPen(QColor("#9ca3af"))
            p.drawText(QRectF(4, gy - 8, pad_l - 8, 16), Qt.AlignRight | Qt.AlignVCenter, lbl)
            p.setPen(QPen(QColor("#1f2937"), 1, Qt.DashLine))

        for i in range(6):
            frac = i / 5.0
            gx = plot.left() + frac * plot.width()
            p.drawLine(QPointF(gx, plot.top()), QPointF(gx, plot.bottom()))
            hv = int(round(h_min + frac * (h_max - h_min)))
            p.setPen(QColor("#9ca3af"))
            p.drawText(QRectF(gx - 24, plot.bottom() + 4, 48, 20), Qt.AlignCenter, str(hv))
            p.setPen(QPen(QColor("#1f2937"), 1, Qt.DashLine))

        # Axes border
        p.setPen(QPen(QColor("#4b5563"), 1))
        p.drawRect(plot)

        # Error curve
        path = QPainterPath()
        for idx, (hv, yv) in enumerate(zip(self._heights, ys)):
            pt = to_pt(hv, yv)
            if idx == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        p.setPen(QPen(QColor("#3b82f6"), 1.8))
        p.drawPath(path)

        # Candidate local minima
        self._marker_rects.clear()
        for rank, cand in enumerate(self._candidates[:5]):
            ch = cand["height"]
            ce = self._y_val(cand["error"])
            pt = to_pt(ch, ce)
            color = QColor("#22c55e") if rank == 0 else QColor("#f59e0b")
            p.setPen(QPen(color, 1.2, Qt.DotLine))
            p.drawLine(QPointF(pt.x(), plot.top()), QPointF(pt.x(), plot.bottom()))
            p.setBrush(color)
            p.setPen(Qt.NoPen)
            p.drawEllipse(pt, 4.5 if rank == 0 else 3.5, 4.5 if rank == 0 else 3.5)

            tag = f"{ch}p"
            tag_rect = QRectF(
                min(max(plot.left(), pt.x() - 22), plot.right() - 44),
                max(plot.top(), pt.y() - 20),
                44,
                16,
            )
            p.setPen(color)
            p.drawText(tag_rect, Qt.AlignCenter, tag)
            self._marker_rects.append((tag_rect.adjusted(-4, -4, 4, 4), ch))

        p.end()


class _GetNativeWorker(QThread):
    progress = Signal(int)
    line = Signal(str)
    finished_res = Signal(bool, dict)

    def __init__(
        self,
        media_path: str,
        frame_num: int,
        kernel: str,
        kernel_params: dict,
        h_min: int,
        h_max: int,
        h_step: int,
    ):
        super().__init__()
        self.media_path = media_path
        self.frame_num = frame_num
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.h_min = h_min
        self.h_max = h_max
        self.h_step = max(1, h_step)
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        tmp_frame = None
        try:
            from src.core.descale_tool import getnative, rgb_to_y
            from src.core.image_io import read_float01

            src_path = self.media_path
            ext = os.path.splitext(src_path)[1].lower()
            if ext in _VIDEO_EXTS:
                from src.core.lq_generator import extract_frame_at

                fd, tmp_frame = tempfile.mkstemp(suffix=".png", prefix="usrs_descale_")
                os.close(fd)
                self.line.emit(
                    tr(
                        f"Extraction de la frame {self.frame_num}…",
                        f"Extracting frame {self.frame_num}…",
                    )
                )
                src_path = extract_frame_at(
                    self.media_path,
                    tmp_frame,
                    self.frame_num,
                    img_format="png8",
                    cancel_check=lambda: self._stop_requested,
                )

            img = read_float01(src_path)
            y = rgb_to_y(img)
            src_h, src_w = y.shape
            self.line.emit(
                tr(
                    f"Analyse getnative sur {src_w}×{src_h} ({self.kernel}, {self.h_min}–{self.h_max}, pas={self.h_step})…",
                    f"Running getnative on {src_w}×{src_h} ({self.kernel}, {self.h_min}–{self.h_max}, step={self.h_step})…",
                )
            )

            heights = range(self.h_min, self.h_max + 1, self.h_step)
            last_pct = -1

            def _on_prog(done: int, total: int) -> None:
                nonlocal last_pct
                pct = int(done * 100 / max(1, total))
                if pct != last_pct:
                    last_pct = pct
                    self.progress.emit(min(99, pct))

            res = getnative(
                y,
                kernel=self.kernel,
                heights=heights,
                progress_cb=_on_prog,
                cancel_check=lambda: self._stop_requested,
                **self.kernel_params,
            )
            res["src_w"] = src_w
            res["src_h"] = src_h
            self.finished_res.emit(not res["cancelled"], res)
        except Exception as e:
            self.line.emit(f"❌ {e}")
            self.finished_res.emit(False, {})
        finally:
            if tmp_frame and os.path.exists(tmp_frame):
                try:
                    os.remove(tmp_frame)
                except OSError:
                    pass


class _FolderDescaleWorker(QThread):
    progress = Signal(int)
    line = Signal(str)
    finished_res = Signal(bool, dict)

    def __init__(
        self,
        in_dir: str,
        out_dir: str,
        height: int,
        kernel: str,
        kernel_params: dict,
        luma_only: bool,
        bit_depth: int,
    ):
        super().__init__()
        self.in_dir = in_dir
        self.out_dir = out_dir
        self.height = height
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.luma_only = luma_only
        self.bit_depth = bit_depth
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            from src.core.descale_tool import descale_folder

            def _on_prog(done: int, total: int, fname: str) -> None:
                self.progress.emit(min(99, int(done * 100 / max(1, total))))
                if done == 1 or done == total or done % 10 == 0:
                    self.line.emit(f"[{done}/{total}] {fname}")

            res = descale_folder(
                self.in_dir,
                self.out_dir,
                height=self.height,
                kernel=self.kernel,
                luma_only=self.luma_only,
                bit_depth=self.bit_depth,
                progress_cb=_on_prog,
                cancel_check=lambda: self._stop_requested,
                **self.kernel_params,
            )
            self.finished_res.emit(not res["cancelled"] and res["written"] > 0, res)
        except Exception as e:
            self.line.emit(f"❌ {e}")
            self.finished_res.emit(False, {})


class DescalePage(QWidget):
    toolProgress = Signal(int)
    toolFinished = Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._worker: QThread | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        title = QLabel(tr("🔍 Descale / Résolution native", "🔍 Descale / Native Resolution"))
        title.setObjectName("title")
        root.addWidget(title)

        sub = QLabel(
            tr(
                "Trouve la hauteur native d'un anime upscalé (getnative) et inverse l'upscale par moindres carrés sans VapourSynth.",
                "Find the native production height of an upscaled image/frame (getnative) and invert the upscale via least squares without VapourSynth.",
            )
        )
        sub.setObjectName("subtitle")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # ── Input media row ──
        row_in = QHBoxLayout()
        row_in.addWidget(QLabel(tr("Image / Vidéo :", "Image / Video:")))
        self.ed_media = QLineEdit()
        self.ed_media.setPlaceholderText(tr("Chemin vers une image ou vidéo…", "Path to an image or video…"))
        self.ed_media.textChanged.connect(self._on_media_changed)
        row_in.addWidget(self.ed_media, 1)
        b_browse = QPushButton(tr("Parcourir", "Browse"))
        b_browse.clicked.connect(self._pick_media)
        row_in.addWidget(b_browse)

        self.lbl_frame = QLabel(tr("Frame :", "Frame:"))
        self.sp_frame = QSpinBox()
        self.sp_frame.setRange(1, 9_999_999)
        self.sp_frame.setValue(100)
        self.lbl_frame.setVisible(False)
        self.sp_frame.setVisible(False)
        row_in.addWidget(self.lbl_frame)
        row_in.addWidget(self.sp_frame)
        root.addLayout(row_in)

        # ── Kernel & range row ──
        row_k = QHBoxLayout()
        row_k.addWidget(QLabel(tr("Noyau :", "Kernel:")))
        self.cb_kernel = QComboBox()
        for k_id, k_lbl in _KERNEL_ITEMS:
            self.cb_kernel.addItem(k_lbl, k_id)
        self.cb_kernel.currentIndexChanged.connect(self._sync_kernel_params)
        row_k.addWidget(self.cb_kernel, 1)

        self.lbl_b = QLabel("b:")
        self.sp_b = QDoubleSpinBox()
        self.sp_b.setRange(-2.0, 2.0); self.sp_b.setSingleStep(0.05); self.sp_b.setDecimals(3)
        self.lbl_c = QLabel("c:")
        self.sp_c = QDoubleSpinBox()
        self.sp_c.setRange(-2.0, 2.0); self.sp_c.setSingleStep(0.05); self.sp_c.setDecimals(3)
        self.lbl_taps = QLabel("Taps:")
        self.sp_taps = QSpinBox()
        self.sp_taps.setRange(1, 8); self.sp_taps.setValue(3)
        for w in (self.lbl_b, self.sp_b, self.lbl_c, self.sp_c, self.lbl_taps, self.sp_taps):
            row_k.addWidget(w)
        root.addLayout(row_k)

        row_r = QHBoxLayout()
        row_r.addWidget(QLabel(tr("Hauteur min :", "Min height:")))
        self.sp_hmin = QSpinBox(); self.sp_hmin.setRange(100, 4320); self.sp_hmin.setValue(500)
        row_r.addWidget(self.sp_hmin)
        row_r.addWidget(QLabel(tr("max :", "max:")))
        self.sp_hmax = QSpinBox(); self.sp_hmax.setRange(100, 4320); self.sp_hmax.setValue(1000)
        row_r.addWidget(self.sp_hmax)
        row_r.addWidget(QLabel(tr("pas :", "step:")))
        self.sp_hstep = QSpinBox(); self.sp_hstep.setRange(1, 20); self.sp_hstep.setValue(1)
        row_r.addWidget(self.sp_hstep)

        self.chk_log = QCheckBox(tr("Échelle log", "Log scale"))
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(lambda on: self.chart.set_log_scale(on))
        row_r.addWidget(self.chk_log)
        row_r.addStretch(1)

        self.btn_run = QPushButton(tr("▶ Analyser (getnative)", "▶ Analyze (getnative)"))
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self._run_getnative)
        row_r.addWidget(self.btn_run)

        self.btn_stop = QPushButton(tr("⏹ Stop", "⏹ Stop"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_worker)
        row_r.addWidget(self.btn_stop)
        root.addLayout(row_r)

        # ── Chart + candidates ──
        self.chart = _ErrorCurveWidget()
        self.chart.candidateClicked.connect(self._apply_candidate_height)
        root.addWidget(self.chart)

        self.cand_row = QHBoxLayout()
        self.lbl_cands = QLabel(tr("Candidats :", "Candidates:"))
        self.cand_row.addWidget(self.lbl_cands)
        self._cand_btns_box = QHBoxLayout()
        self.cand_row.addLayout(self._cand_btns_box)
        self.cand_row.addStretch(1)
        root.addLayout(self.cand_row)

        # ── Batch folder descale card ──
        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(12, 10, 12, 10)
        cv.setSpacing(8)
        cv.addWidget(QLabel(tr("📁 Descale d'un dossier (PNG)", "📁 Descale folder (PNG)")))

        r_dir = QHBoxLayout()
        self.ed_in_dir = QLineEdit()
        self.ed_in_dir.setPlaceholderText(tr("Dossier source…", "Source folder…"))
        b_in_dir = QPushButton(tr("Source", "Source"))
        b_in_dir.clicked.connect(lambda: self._pick_dir(self.ed_in_dir))
        self.ed_out_dir = QLineEdit()
        self.ed_out_dir.setPlaceholderText(tr("Dossier sortie…", "Output folder…"))
        b_out_dir = QPushButton(tr("Sortie", "Output"))
        b_out_dir.clicked.connect(lambda: self._pick_dir(self.ed_out_dir))
        r_dir.addWidget(self.ed_in_dir, 1); r_dir.addWidget(b_in_dir)
        r_dir.addWidget(self.ed_out_dir, 1); r_dir.addWidget(b_out_dir)
        cv.addLayout(r_dir)

        r_opt = QHBoxLayout()
        r_opt.addWidget(QLabel(tr("Hauteur cible :", "Target height:")))
        self.sp_tgt_h = QSpinBox(); self.sp_tgt_h.setRange(64, 4320); self.sp_tgt_h.setValue(720)
        r_opt.addWidget(self.sp_tgt_h)
        self.chk_luma = QCheckBox(tr("Luma uniquement (Y)", "Luma only (Y)"))
        r_opt.addWidget(self.chk_luma)
        self.cb_bits = QComboBox()
        self.cb_bits.addItem("PNG 8-bit", 8)
        self.cb_bits.addItem("PNG 16-bit", 16)
        r_opt.addWidget(self.cb_bits)
        r_opt.addStretch(1)
        self.btn_folder = QPushButton(tr("⬇ Descale dossier", "⬇ Descale folder"))
        self.btn_folder.clicked.connect(self._run_folder)
        r_opt.addWidget(self.btn_folder)
        cv.addLayout(r_opt)
        root.addWidget(card)

        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        root.addWidget(self.prog)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        root.addWidget(self.log)

        self._sync_kernel_params()

    def _on_media_changed(self, path: str) -> None:
        is_vid = os.path.splitext(path.strip())[1].lower() in _VIDEO_EXTS
        self.lbl_frame.setVisible(is_vid)
        self.sp_frame.setVisible(is_vid)

    def _pick_media(self) -> None:
        p, _ = QFileDialog.getOpenFileName(
            self, tr("Choisir une image ou vidéo", "Choose an image or video"), "", _MEDIA_FILTER
        )
        if p:
            self.ed_media.setText(p)

    def _pick_dir(self, target: QLineEdit) -> None:
        p = QFileDialog.getExistingDirectory(self, tr("Choisir un dossier", "Choose a folder"))
        if p:
            target.setText(p)

    def _sync_kernel_params(self) -> None:
        k = self.cb_kernel.currentData()
        is_custom_bicubic = k == "bicubic"
        is_lanczos = k == "lanczos"
        for w in (self.lbl_b, self.sp_b, self.lbl_c, self.sp_c):
            w.setVisible(is_custom_bicubic)
        self.lbl_taps.setVisible(is_lanczos)
        self.sp_taps.setVisible(is_lanczos)

    def _current_kernel_and_params(self) -> tuple[str, dict]:
        k = self.cb_kernel.currentData()
        params: dict = {}
        if k == "bicubic":
            params = {"b": self.sp_b.value(), "c": self.sp_c.value()}
        elif k == "lanczos":
            params = {"taps": self.sp_taps.value()}
        return k, params

    def _set_busy(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)
        self.btn_folder.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)

    def _stop_worker(self) -> None:
        if self._worker is not None and hasattr(self._worker, "stop"):
            self._worker.stop()
            self.log.appendPlainText(tr("⏹ Arrêt demandé…", "⏹ Stop requested…"))

    def _apply_candidate_height(self, h: int) -> None:
        self.sp_tgt_h.setValue(h)
        self.log.appendPlainText(
            tr(f"Hauteur cible réglée sur {h}p.", f"Target height set to {h}p.")
        )

    def _clear_candidates(self) -> None:
        while self._cand_btns_box.count():
            item = self._cand_btns_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _run_getnative(self) -> None:
        path = self.ed_media.text().strip()
        if not path or not os.path.isfile(path):
            self.log.appendPlainText(tr("⚠ Sélectionnez une image ou vidéo valide.", "⚠ Select a valid image or video."))
            return
        h_min, h_max = self.sp_hmin.value(), self.sp_hmax.value()
        if h_min > h_max:
            h_min, h_max = h_max, h_min
        k, params = self._current_kernel_and_params()

        self._clear_candidates()
        self.prog.setValue(0)
        self._set_busy(True)
        self.toolProgress.emit(0)

        w = _GetNativeWorker(
            path, self.sp_frame.value(), k, params, h_min, h_max, self.sp_hstep.value()
        )
        w.progress.connect(self._on_progress)
        w.line.connect(self.log.appendPlainText)
        w.finished_res.connect(self._on_getnative_done)
        self._worker = w
        w.start()

    def _on_progress(self, pct: int) -> None:
        self.prog.setValue(pct)
        self.toolProgress.emit(pct)

    def _on_getnative_done(self, ok: bool, res: dict) -> None:
        self._set_busy(False)
        self._worker = None
        self.toolFinished.emit(ok)
        if not res:
            return
        self.prog.setValue(100 if ok else self.prog.value())
        heights = res.get("heights", [])
        errors = res.get("errors", [])
        cands = res.get("candidates", [])
        self.chart.set_data(heights, errors, cands)

        self._clear_candidates()
        for rank, c in enumerate(cands[:5]):
            ch = c["height"]
            btn = QPushButton(f"{ch}p ({c['error']:.2e})")
            if rank == 0:
                btn.setObjectName("primary")
            btn.clicked.connect(lambda _=False, hh=ch: self._apply_candidate_height(hh))
            self._cand_btns_box.addWidget(btn)

        if cands:
            best = cands[0]
            self.sp_tgt_h.setValue(best["height"])
            self.log.appendPlainText(
                tr(
                    f"✅ Meilleur candidat : {best['height']}p (erreur relative {best['error']:.3e})",
                    f"✅ Best candidate: {best['height']}p (relative error {best['error']:.3e})",
                )
            )

    def _run_folder(self) -> None:
        in_dir = self.ed_in_dir.text().strip()
        out_dir = self.ed_out_dir.text().strip()
        if not in_dir or not os.path.isdir(in_dir):
            self.log.appendPlainText(tr("⚠ Dossier source invalide.", "⚠ Invalid source folder."))
            return
        if not out_dir:
            self.log.appendPlainText(tr("⚠ Spécifiez un dossier de sortie.", "⚠ Specify an output folder."))
            return

        k, params = self._current_kernel_and_params()
        self.prog.setValue(0)
        self._set_busy(True)
        self.toolProgress.emit(0)

        w = _FolderDescaleWorker(
            in_dir,
            out_dir,
            self.sp_tgt_h.value(),
            k,
            params,
            self.chk_luma.isChecked(),
            int(self.cb_bits.currentData() or 8),
        )
        w.progress.connect(self._on_progress)
        w.line.connect(self.log.appendPlainText)
        w.finished_res.connect(self._on_folder_done)
        self._worker = w
        w.start()

    def _on_folder_done(self, ok: bool, res: dict) -> None:
        self._set_busy(False)
        self._worker = None
        self.toolFinished.emit(ok)
        if res:
            self.prog.setValue(100 if ok else self.prog.value())
            self.log.appendPlainText(
                tr(
                    f"✅ {res.get('written', 0)}/{res.get('total', 0)} image(s) écrite(s) dans {res.get('out_dir', '')}",
                    f"✅ {res.get('written', 0)}/{res.get('total', 0)} image(s) written to {res.get('out_dir', '')}",
                )
            )

