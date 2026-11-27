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
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qt_ui import dialog_paths
from qt_ui.i18n import tr

_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts", ".wmv", ".flv"}

def _kernel_items():
    return [
        ("catmull-rom", tr("Bicubique Catmull-Rom", "Bicubic Catmull-Rom") + " (b=0, c=0.5)", tr(
            "Premier essai si le filtre du studio est inconnu. Bon point de départ pour des contours nets.",
            "Try this first if the studio filter is unknown. A good starting point for crisp edges.")),
        ("mitchell", tr("Bicubique Mitchell", "Bicubic Mitchell") + " (b=c=1/3)", tr(
            "Essayez ce bicubique plus doux si Catmull-Rom donne un creux peu marqué.",
            "Try this softer bicubic if Catmull-Rom gives a shallow dip.")),
        ("hermite", tr("Bicubique Hermite", "Bicubic Hermite") + " (b=0, c=0)", tr(
            "À essayer si vous soupçonnez un bicubique sans halo autour des contours.",
            "Try this if you suspect a bicubic filter without halos around edges.")),
        ("sharp_bicubic", tr("Bicubique Sharp", "Bicubic Sharp") + " (b=0, c=1)", tr(
            "À essayer pour un agrandissement bicubique très accentué autour des contours.",
            "Try this for bicubic upscaling with strongly sharpened edges.")),
        ("bicubic", tr("Bicubique personnalisé", "Custom bicubic"), tr(
            "Utilisez ce réglage si vous connaissez les coefficients b et c du filtre d’agrandissement.",
            "Use this if you know the b and c coefficients of the upscaling filter.")),
        ("bilinear", tr("Bilinéaire", "Bilinear"), tr(
            "À essayer si les contours paraissent doux, avec peu ou pas de halos.",
            "Try this if the edges look soft, with little or no ringing.")),
        ("lanczos", "Lanczos", tr(
            "À essayer pour des contours très nets avec de fins halos. Commencez avec 3 lobes.",
            "Try this for very sharp edges with subtle ringing. Start with 3 lobes.")),
        ("spline16", "Spline16", tr(
            "À essayer si vous soupçonnez un filtre Spline à support court ou un rendu assez doux.",
            "Try this if you suspect a short-support Spline filter or a softer upscale.")),
        ("spline36", "Spline36", tr(
            "À essayer si vous soupçonnez un filtre Spline plus net, avec un support plus large.",
            "Try this if you suspect a sharper Spline filter with wider support.")),
    ]


class _ErrorCurveWidget(QWidget):
    """QPainter chart showing relative error vs candidate height + local minima."""

    candidateClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(168)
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
        if ev.button() == Qt.LeftButton:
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
            self._marker_rects.append((QRectF(pt.x() - 7, pt.y() - 7, 14, 14), ch))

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
    lqGeneratorRequested = Signal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._worker: _GetNativeWorker | _FolderDescaleWorker | None = None
        self._worker_ok = False
        self._analysis_kernel: tuple[str, dict] | None = None
        self._folder_kernel: tuple[str, dict] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        content = QWidget()
        self.scroll.setWidget(content)
        root.addWidget(self.scroll, 1)

        page = QVBoxLayout(content)
        page.setContentsMargins(16, 12, 16, 8)
        page.setSpacing(8)

        title = QLabel(tr("Descale / Résolution native", "Descale / Native Resolution"))
        title.setObjectName("title")
        page.addWidget(title)
        page.addWidget(self._note(tr(
            "Beaucoup d’animes sont produits sous 1080p, puis agrandis par le studio.\n"
            "Trouvez la hauteur native et ramenez vos images à cette taille pour préparer un jeu de données HR propre.\n"
            "Le Générateur LQ crée ensuite les images LQ à partir de ces images HR.",
            "Many anime are produced below 1080p and then upscaled by the studio.\n"
            "Find the native height and descale your images to that size to prepare a clean HR dataset.\n"
            "The LQ Generator then makes LQ images from those HR images.",
        )))

        self._build_analysis(self._section(page, tr("1. Analyser une image", "1. Analyze one frame")))
        self._build_results(self._section(page, tr("2. Lire le résultat", "2. Read the result")))
        self._build_folder(self._section(page, tr("3. Descaler un dossier", "3. Descale a folder")))

        self.btn_lq = QPushButton(tr("→ Générateur LQ", "→ LQ Generator"))
        self.btn_lq.setObjectName("ghost")
        self.btn_lq.setToolTip(tr(
            "Ouvrir le Générateur LQ pour créer des images LQ à partir des PNG HR.",
            "Open the LQ Generator to make LQ images from the HR PNGs.",
        ))
        self.btn_lq.clicked.connect(self.lqGeneratorRequested)
        page.addWidget(self.btn_lq, alignment=Qt.AlignRight)
        page.addStretch(1)

        footer = QVBoxLayout()
        footer.setContentsMargins(16, 0, 16, 8)
        footer.setSpacing(4)
        progress_row = QHBoxLayout()
        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.prog.setToolTip(tr("Avancement de la tâche en cours.", "Progress of the current task."))
        progress_row.addWidget(self.prog, 1)

        self.btn_stop = QPushButton(tr("Arrêter", "Stop"))
        self.btn_stop.setObjectName("ghost")
        self.btn_stop.setToolTip(tr(
            "Demander l’arrêt de l’analyse ou du traitement du dossier.",
            "Request cancellation of the analysis or folder batch.",
        ))
        self.btn_stop.clicked.connect(self._stop_worker)
        progress_row.addWidget(self.btn_stop)
        footer.addLayout(progress_row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(48)
        self.log.setToolTip(tr("Messages et résultat de la dernière tâche.", "Messages and outcome of the latest task."))
        self.log.hide()
        footer.addWidget(self.log)
        root.addLayout(footer)

        self._sync_kernel_params()
        self._set_busy(False)

    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("subtitle")
        label.setWordWrap(True)
        return label

    @staticmethod
    def _section(page: QVBoxLayout, title: str) -> QVBoxLayout:
        card = QFrame()
        card.setObjectName("card")
        section = QVBoxLayout(card)
        section.setContentsMargins(12, 8, 12, 8)
        section.setSpacing(6)
        heading = QLabel(title)
        heading.setObjectName("h2")
        section.addWidget(heading)
        page.addWidget(card)
        return section

    def _build_analysis(self, section: QVBoxLayout) -> None:
        row_in = QHBoxLayout()
        self.ed_media = QLineEdit()
        self.ed_media.setPlaceholderText(tr("Chemin de l’image ou de la vidéo…", "Path to an image or video…"))
        media_label = QLabel(tr("Image / Vidéo", "Image / Video"))
        media_label.setBuddy(self.ed_media)
        row_in.addWidget(media_label)
        self.ed_media.setToolTip(tr(
            "Image agrandie à analyser ou vidéo dont extraire une image.",
            "Upscaled image to analyze, or a video to extract a frame from.",
        ))
        row_in.addWidget(self.ed_media, 1)
        browse = QPushButton(tr("Parcourir", "Browse"))
        browse.setObjectName("ghost")
        browse.setToolTip(tr("Choisir le fichier à analyser.", "Choose the file to analyze."))
        browse.clicked.connect(self._pick_media)
        row_in.addWidget(browse)

        self.lbl_frame = QLabel(tr("Image n°", "Frame #"))
        self.sp_frame = QSpinBox()
        self.sp_frame.setRange(1, 9_999_999)
        self.sp_frame.setValue(100)
        self.sp_frame.setToolTip(tr(
            "Numéro de l’image dans la vidéo, en comptant à partir de 1.",
            "Frame number in the video, counting from 1.",
        ))
        self.lbl_frame.setBuddy(self.sp_frame)
        row_in.addWidget(self.lbl_frame)
        row_in.addWidget(self.sp_frame)
        self.ed_media.textChanged.connect(self._on_media_changed)
        self._on_media_changed("")
        section.addLayout(row_in)

        section.addWidget(self._note(tr(
            "Choisissez le noyau utilisé pour l’agrandissement. Si vous l’ignorez, commencez par Catmull-Rom.",
            "Choose the kernel used for upscaling. If it’s unknown, start with Catmull-Rom.",
        )))
        row_k = QHBoxLayout()
        self.cb_kernel = QComboBox()
        kernel_label = QLabel(tr("Noyau", "Kernel"))
        kernel_label.setBuddy(self.cb_kernel)
        row_k.addWidget(kernel_label)
        for key, label, tip in _kernel_items():
            self.cb_kernel.addItem(label, key)
            self.cb_kernel.setItemData(self.cb_kernel.count() - 1, tip, Qt.ToolTipRole)
        row_k.addWidget(self.cb_kernel)

        self.lbl_b = QLabel("b")
        self.sp_b = QDoubleSpinBox()
        self.lbl_c = QLabel("c")
        self.sp_c = QDoubleSpinBox()
        for label, spin in ((self.lbl_b, self.sp_b), (self.lbl_c, self.sp_c)):
            spin.setRange(-2.0, 2.0)
            spin.setSingleStep(0.05)
            spin.setDecimals(3)
            label.setBuddy(spin)
        self.sp_b.setToolTip(tr("Coefficient b du bicubique personnalisé.", "Custom bicubic coefficient b."))
        self.sp_c.setToolTip(tr("Coefficient c du bicubique personnalisé.", "Custom bicubic coefficient c."))
        self.lbl_taps = QLabel(tr("Lobes", "Lobes"))
        self.sp_taps = QSpinBox()
        self.sp_taps.setRange(1, 8)
        self.sp_taps.setValue(3)
        self.sp_taps.setToolTip(tr(
            "Nombre de lobes du noyau Lanczos, généralement 3.",
            "Number of lobes in the Lanczos kernel, usually 3.",
        ))
        self.lbl_taps.setBuddy(self.sp_taps)
        for widget in (self.lbl_b, self.sp_b, self.lbl_c, self.sp_c, self.lbl_taps, self.sp_taps):
            row_k.addWidget(widget)
        row_k.addStretch(1)
        self.cb_kernel.currentIndexChanged.connect(self._sync_kernel_params)
        for spin in (self.sp_b, self.sp_c, self.sp_taps):
            spin.valueChanged.connect(self._sync_folder_kernel)
        section.addLayout(row_k)

        row_range = QHBoxLayout()
        self.sp_hmin = QSpinBox()
        self.sp_hmax = QSpinBox()
        self.sp_hstep = QSpinBox()
        for spin, value in ((self.sp_hmin, 500), (self.sp_hmax, 1000)):
            spin.setRange(100, 4320)
            spin.setValue(value)
        self.sp_hstep.setRange(1, 20)
        self.sp_hstep.setValue(1)
        self.sp_hmin.setToolTip(tr(
            "Borne basse de la recherche, en pixels.",
            "Lower search bound, in pixels.",
        ))
        self.sp_hmax.setToolTip(tr(
            "Borne haute de la recherche, en pixels. Gardez-la sous la hauteur de la source pour chercher un agrandissement.",
            "Upper search bound, in pixels. Keep it below the source height when looking for an upscale.",
        ))
        self.sp_hstep.setToolTip(tr(
            "Intervalle entre deux hauteurs testées. 1 px teste chaque hauteur. Un pas plus grand accélère la recherche.",
            "Interval between tested heights. 1 px checks every height. A larger step speeds up the search.",
        ))
        for name, spin in (
            (tr("Hauteur min.", "Min height"), self.sp_hmin),
            (tr("Max.", "Max"), self.sp_hmax),
            (tr("Pas", "Step"), self.sp_hstep),
        ):
            label = QLabel(name)
            label.setBuddy(spin)
            row_range.addWidget(label)
            row_range.addWidget(spin)
        row_range.addStretch(1)
        self.btn_run = QPushButton(tr("Analyser", "Analyze"))
        self.btn_run.setToolTip(tr(
            "Comparer l’erreur de reconstruction pour chaque hauteur testée.",
            "Compare reconstruction error across the tested heights.",
        ))
        self.btn_run.clicked.connect(self._run_getnative)
        row_range.addWidget(self.btn_run)
        section.addLayout(row_range)

    def _build_results(self, section: QVBoxLayout) -> None:
        self.result_status = self._note(tr(
            "Lancez l’analyse pour afficher la courbe et les hauteurs candidates.",
            "Run an analysis to see the curve and candidate heights.",
        ))
        section.addWidget(self.result_status)
        self.chart = _ErrorCurveWidget()
        self.chart.setAccessibleName(tr("Courbe d’erreur relative", "Relative error curve"))
        self.chart.setToolTip(tr(
            "Erreur relative par hauteur testée. Cliquez sur un marqueur pour sélectionner sa ligne.",
            "Relative error by tested height. Click a marker to select its row.",
        ))
        self.chart.candidateClicked.connect(self._select_candidate)
        section.addWidget(self.chart)

        curve_key = QHBoxLayout()
        curve_key.addWidget(self._note(tr(
            "Le creux le plus profond indique la hauteur native la plus probable.",
            "The deepest dip indicates the most likely native height.",
        )), 1)
        self.chk_log = QCheckBox(tr("Échelle logarithmique", "Log scale"))
        self.chk_log.setChecked(True)
        self.chk_log.setToolTip(tr(
            "Utilise une échelle logarithmique pour mieux distinguer les petites erreurs sur la courbe.",
            "Use a logarithmic axis to make small errors easier to distinguish on the curve.",
        ))
        self.chk_log.toggled.connect(self.chart.set_log_scale)
        curve_key.addWidget(self.chk_log)

        self.result_details = QWidget()
        details = QVBoxLayout(self.result_details)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(4)
        details.addLayout(curve_key)
        self.candidates = QTreeWidget()
        self.candidates.setAccessibleName(tr("Hauteurs candidates", "Candidate heights"))
        self.candidates.setToolTip(tr(
            "Hauteurs candidates classées par erreur croissante. Sélectionnez une ligne pour l’utiliser à l’étape 3.",
            "Candidate heights ranked by increasing error. Select a row to use it in step 3.",
        ))
        self.candidates.setHeaderLabels([
            tr("Hauteur (px)", "Height (px)"),
            tr("Largeur (px)", "Width (px)"),
            tr("Erreur relative", "Relative error"),
            tr("Résultat", "Result"),
        ])
        self.candidates.setRootIsDecorated(False)
        self.candidates.setUniformRowHeights(True)
        self.candidates.setSelectionMode(QAbstractItemView.SingleSelection)
        self.candidates.header().setSectionResizeMode(QHeaderView.Stretch)
        self.candidates.itemSelectionChanged.connect(self._sync_candidate_button)
        details.addWidget(self.candidates)

        self.btn_use_candidate = QPushButton(tr("Utiliser pour l’étape 3", "Use for descale"))
        self.btn_use_candidate.setObjectName("ghost")
        self.btn_use_candidate.setToolTip(tr(
            "Copier la hauteur sélectionnée et le noyau de cette analyse dans l’étape 3.",
            "Copy the selected height and the kernel from this analysis to step 3.",
        ))
        self.btn_use_candidate.clicked.connect(self._use_selected_candidate)
        details.addWidget(self.btn_use_candidate, alignment=Qt.AlignRight)
        section.addWidget(self.result_details)
        self.chart.hide()
        self.result_details.hide()

    def _build_folder(self, section: QVBoxLayout) -> None:
        row_dirs = QHBoxLayout()
        self.ed_in_dir = QLineEdit()
        self.ed_out_dir = QLineEdit()
        for edit, name, hint, tip in (
            (self.ed_in_dir, tr("Source", "Source"), tr("Dossier d’images agrandies…", "Folder of upscaled images…"),
             tr("Dossier contenant les images à ramener à leur taille native.",
                "Folder containing images to descale to their native size.")),
            (self.ed_out_dir, tr("Sortie", "Output"), tr("Dossier des PNG HR…", "Folder for the HR PNGs…"),
             tr("Dossier dans lequel écrire les PNG HR.",
                "Folder in which to write the HR PNGs.")),
        ):
            edit.setPlaceholderText(hint)
            edit.setAccessibleName(name)
            edit.setToolTip(tip)
            browse = QPushButton(name)
            browse.setObjectName("ghost")
            browse.setToolTip(tip)
            browse.clicked.connect(lambda _checked=False, target=edit: self._pick_dir(target))
            row_dirs.addWidget(edit, 1)
            row_dirs.addWidget(browse)
        section.addLayout(row_dirs)

        row_kernel = QHBoxLayout()
        self.lbl_folder_kernel = self._note("")
        self.lbl_folder_kernel.setToolTip(tr(
            "Noyau et paramètres utilisés pour le dossier. Un candidat reprend les réglages de son analyse.",
            "Kernel and settings used for the folder. A candidate uses the settings from its analysis.",
        ))
        row_kernel.addWidget(self.lbl_folder_kernel, 1)
        self.btn_use_current_kernel = QPushButton(tr("Reprendre le noyau de l’étape 1", "Use the kernel from step 1"))
        self.btn_use_current_kernel.setObjectName("ghost")
        self.btn_use_current_kernel.setToolTip(tr(
            "Utiliser le noyau et les paramètres actuellement réglés à l’étape 1.",
            "Use the kernel and settings currently selected in step 1.",
        ))
        self.btn_use_current_kernel.clicked.connect(self._use_current_kernel)
        row_kernel.addWidget(self.btn_use_current_kernel)
        section.addLayout(row_kernel)

        row_options = QHBoxLayout()
        height_label = QLabel(tr("Hauteur cible", "Target height"))
        self.sp_tgt_h = QSpinBox()
        self.sp_tgt_h.setRange(64, 4320)
        self.sp_tgt_h.setValue(720)
        self.sp_tgt_h.setToolTip(tr(
            "Hauteur des PNG HR, en pixels. La largeur suit les proportions de chaque image.",
            "Height of the HR PNGs, in pixels. Width follows each image’s aspect ratio.",
        ))
        height_label.setBuddy(self.sp_tgt_h)
        row_options.addWidget(height_label)
        row_options.addWidget(self.sp_tgt_h)
        self.chk_luma = QCheckBox(tr("Luma seule (Y)", "Luma only (Y)"))
        self.chk_luma.setToolTip(tr(
            "Exporte uniquement la luminance en niveaux de gris. Laissez décoché pour garder la couleur.",
            "Export luminance as grayscale. Leave unchecked to keep color.",
        ))
        row_options.addWidget(self.chk_luma)
        self.cb_bits = QComboBox()
        for label, depth, tip in (
            (tr("PNG 8 bits", "8-bit PNG"), 8,
             tr("8 bits par canal pour des fichiers plus légers.", "8 bits per channel for smaller files.")),
            (tr("PNG 16 bits", "16-bit PNG"), 16,
             tr("16 bits par canal pour conserver davantage de précision.",
                "16 bits per channel to retain more precision.")),
        ):
            self.cb_bits.addItem(label, depth)
            self.cb_bits.setItemData(self.cb_bits.count() - 1, tip, Qt.ToolTipRole)
        self.cb_bits.setAccessibleName(tr("Profondeur PNG", "PNG bit depth"))
        self.cb_bits.setToolTip(tr(
            "Choisissez la profondeur des PNG. 8 bits réduit la taille. 16 bits conserve davantage de précision.",
            "Choose the PNG bit depth. 8-bit saves space. 16-bit retains more precision.",
        ))
        row_options.addWidget(self.cb_bits)
        row_options.addStretch(1)
        self.btn_folder = QPushButton(tr("Descaler le dossier", "Descale folder"))
        self.btn_folder.setToolTip(tr(
            "Appliquer la hauteur et le noyau affichés à toutes les images du dossier source.",
            "Apply the displayed height and kernel to all images in the source folder.",
        ))
        self.btn_folder.clicked.connect(self._run_folder)
        row_options.addWidget(self.btn_folder)
        section.addLayout(row_options)

    def _on_media_changed(self, path: str) -> None:
        is_vid = os.path.splitext(path.strip())[1].lower() in _VIDEO_EXTS
        self.lbl_frame.setVisible(is_vid)
        self.sp_frame.setVisible(is_vid)

    def _pick_media(self) -> None:
        media_filter = (
            tr("Images et vidéos", "Images and videos")
            + " (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts);;"
            + tr("Tous les fichiers", "All files")
            + " (*)"
        )
        start = dialog_paths.start_dir("media", self.ed_media.text(), self.settings)
        p, _ = QFileDialog.getOpenFileName(
            self, tr("Choisir une image ou une vidéo", "Choose an image or video"), start, media_filter
        )
        if p:
            dialog_paths.remember("media", p, self.settings)
            self.ed_media.setText(p)

    def _pick_dir(self, target: QLineEdit) -> None:
        kind = "images" if target is self.ed_in_dir else "output"
        start = dialog_paths.start_dir(kind, target.text(), self.settings, source=self.ed_in_dir.text())
        p = QFileDialog.getExistingDirectory(self, tr("Choisir un dossier", "Choose a folder"), start)
        if p:
            dialog_paths.remember(kind, p, self.settings)
            target.setText(p)

    def _sync_kernel_params(self) -> None:
        k = self.cb_kernel.currentData()
        self.cb_kernel.setToolTip(self.cb_kernel.currentData(Qt.ToolTipRole))
        is_custom_bicubic = k == "bicubic"
        is_lanczos = k == "lanczos"
        for w in (self.lbl_b, self.sp_b, self.lbl_c, self.sp_c):
            w.setVisible(is_custom_bicubic)
        self.lbl_taps.setVisible(is_lanczos)
        self.sp_taps.setVisible(is_lanczos)
        self._sync_folder_kernel()

    def _current_kernel_and_params(self) -> tuple[str, dict]:
        k = self.cb_kernel.currentData()
        params: dict = {}
        if k == "bicubic":
            params = {"b": self.sp_b.value(), "c": self.sp_c.value()}
        elif k == "lanczos":
            params = {"taps": self.sp_taps.value()}
        return k, params

    def _sync_folder_kernel(self) -> None:
        current = self._current_kernel_and_params()
        kernel, params = self._folder_kernel or current
        name = self.cb_kernel.itemText(self.cb_kernel.findData(kernel))
        if kernel == "bicubic":
            name += f" (b={params['b']:g}, c={params['c']:g})"
        elif kernel == "lanczos":
            name += f" ({params['taps']} lobes)"
        self.lbl_folder_kernel.setText(tr(f"Noyau utilisé · {name}", f"Kernel used · {name}"))
        self.btn_use_current_kernel.setVisible(self._folder_kernel is not None and self._folder_kernel != current)

    def _use_current_kernel(self) -> None:
        self._folder_kernel = None
        self._sync_folder_kernel()

    def _set_busy(self, busy: bool) -> None:
        self.btn_run.setEnabled(not busy)
        self.btn_folder.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)
        self.btn_stop.setVisible(busy)
        self.prog.setVisible(busy)
        self._sync_candidate_button()

    def _stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self.btn_stop.setEnabled(False)
            self._append_log(tr("Arrêt demandé…", "Stop requested…"))

    def _append_log(self, line: str) -> None:
        self.log.appendPlainText(line)
        self.log.show()

    def _sync_candidate_button(self) -> None:
        self.btn_use_candidate.setEnabled(self._worker is None and bool(self.candidates.selectedItems()))

    def _select_candidate(self, height: int) -> None:
        matches = self.candidates.findItems(str(height), Qt.MatchExactly, 0)
        if matches:
            self.candidates.setCurrentItem(matches[0])
            self.candidates.scrollToItem(matches[0])

    def _set_folder_candidate(self, height: int) -> None:
        self.sp_tgt_h.setValue(height)
        self._folder_kernel = self._analysis_kernel
        self._sync_folder_kernel()

    def _use_selected_candidate(self) -> None:
        selected = self.candidates.selectedItems()
        if selected:
            self._set_folder_candidate(selected[0].data(0, Qt.UserRole))
            self.scroll.ensureWidgetVisible(self.ed_in_dir.parentWidget(), 0, 8)

    def _show_result_status(self, message: str) -> None:
        self.candidates.clear()
        self.chart.clear()
        self.chart.hide()
        self.result_details.hide()
        self.result_status.setText(message)
        self.result_status.show()

    def _start_worker(self, worker: _GetNativeWorker | _FolderDescaleWorker) -> None:
        self._worker = worker
        self._worker_ok = False
        self.log.clear()
        self.log.hide()
        self.prog.setValue(0)
        self._set_busy(True)
        worker.progress.connect(self._on_progress)
        worker.line.connect(self._append_log)
        worker.finished.connect(self._on_worker_finished)
        self.toolProgress.emit(0)
        worker.start()

    def _on_worker_finished(self) -> None:
        self._worker = None
        self._set_busy(False)
        self.toolFinished.emit(self._worker_ok)

    def _run_getnative(self) -> None:
        if self._worker is not None:
            return
        path = self.ed_media.text().strip()
        if not path or not os.path.isfile(path):
            self._append_log(tr("Sélectionnez une image ou une vidéo valide.", "Select a valid image or video."))
            return
        h_min, h_max = self.sp_hmin.value(), self.sp_hmax.value()
        if h_min > h_max:
            h_min, h_max = h_max, h_min
        k, params = self._current_kernel_and_params()
        self._analysis_kernel = k, params
        self._show_result_status(tr("Analyse en cours…", "Analysis in progress…"))

        worker = _GetNativeWorker(
            path, self.sp_frame.value(), k, params, h_min, h_max, self.sp_hstep.value()
        )
        worker.finished_res.connect(self._on_getnative_done)
        self._start_worker(worker)

    def _on_progress(self, pct: int) -> None:
        self.prog.setValue(pct)
        self.toolProgress.emit(pct)

    def _on_getnative_done(self, ok: bool, res: dict) -> None:
        self._worker_ok = ok
        if not res:
            self._show_result_status(tr("Analyse interrompue. Consultez le journal.", "Analysis interrupted. See the log."))
            return
        cands = res["candidates"]
        if not cands:
            self._worker_ok = False
            if res["cancelled"]:
                message = tr("Analyse arrêtée.", "Analysis stopped.")
            else:
                message = tr(
                    "Aucune hauteur testée. Vérifiez la plage par rapport à la hauteur de l’image.",
                    "No heights were tested. Check the range against the source image height.",
                )
            self._show_result_status(message)
            return

        from src.core.descale_tool import compute_native_width

        if res["cancelled"]:
            self.result_status.setText(tr("Analyse arrêtée. Résultats partiels.", "Analysis stopped. Partial results."))
        else:
            self.result_status.hide()
        self.chart.set_data(res["heights"], res["errors"], cands)
        self.chart.show()
        self.result_details.show()
        for rank, candidate in enumerate(cands):
            height = candidate["height"]
            width = compute_native_width(height, res["src_w"], res["src_h"])
            marker = tr("Meilleur", "Best") if rank == 0 else ""
            item = QTreeWidgetItem([str(height), str(width), f"{candidate['error']:.3e}", marker])
            item.setData(0, Qt.UserRole, height)
            self.candidates.addTopLevelItem(item)
        self.candidates.setCurrentItem(self.candidates.topLevelItem(0))
        self.candidates.setFixedHeight(
            self.candidates.header().sizeHint().height()
            + min(len(cands), 4) * self.candidates.sizeHintForRow(0)
            + 2 * self.candidates.frameWidth()
        )
        if ok:
            self._set_folder_candidate(cands[0]["height"])
            self._append_log(tr("Analyse terminée.", "Analysis complete."))

    def _run_folder(self) -> None:
        if self._worker is not None:
            return
        in_dir = self.ed_in_dir.text().strip()
        out_dir = self.ed_out_dir.text().strip()
        if not in_dir or not os.path.isdir(in_dir):
            self._append_log(tr("Dossier source invalide.", "Invalid source folder."))
            return
        if not out_dir:
            self._append_log(tr("Spécifiez un dossier de sortie.", "Specify an output folder."))
            return

        k, params = self._folder_kernel or self._current_kernel_and_params()
        worker = _FolderDescaleWorker(
            in_dir,
            out_dir,
            self.sp_tgt_h.value(),
            k,
            params,
            self.chk_luma.isChecked(),
            int(self.cb_bits.currentData() or 8),
        )
        worker.finished_res.connect(self._on_folder_done)
        self._start_worker(worker)

    def _on_folder_done(self, ok: bool, res: dict) -> None:
        self._worker_ok = ok
        if res:
            self._append_log(
                tr(
                    f"{res['written']}/{res['total']} image(s) écrite(s) dans {res['out_dir']}",
                    f"{res['written']}/{res['total']} image(s) written to {res['out_dir']}",
                )
            )

