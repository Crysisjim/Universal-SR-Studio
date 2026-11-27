import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from src.core.dataset_paths import is_lmdb_path, lmdb_image_sizes
from src.core.translations import script_tr as tr

class DatasetTools:
    def __init__(self):
        pass

    def log(self, message, callback=None):
        if callback:
            callback(message)
        else:
            print(message)

    _IMG_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')

    @staticmethod
    def _t(fr, en):
        try:
            from qt_ui.i18n import tr
            return tr(fr, en)
        except Exception:
            return fr

    def _list_images(self, folder_path, collisions=None, ambiguous=None):
        """Recursive image listing → {relative_path_no_ext: full_path}. Two files with the
        same stem (a.png + a.jpg) used to hide one another silently: they are reported in
        `collisions` (the engines pair HR/LQ by stem, so this is a real dataset problem)."""
        out = {}
        for root, dirs, filenames in os.walk(folder_path):
            dirs[:] = sorted(d for d in dirs if d.casefold() != "_rejected")
            for f in sorted(filenames):
                if f.lower().endswith(self._IMG_EXTS):
                    rel = os.path.relpath(os.path.join(root, f), folder_path)
                    stem = os.path.splitext(rel)[0].replace("\\", "/")
                    if stem in out and collisions is not None:
                        collisions.append(f"{os.path.basename(out[stem])} / {f}")
                    if stem in out and ambiguous is not None:
                        ambiguous.add(stem)
                    out[stem] = os.path.join(root, f)
        return out

    def match_pairs(self, gt, lq, callback=None, translate=None):
        """Match unambiguous pairs by relative stem, reporting skipped entries."""
        t = translate or self._t
        duplicates = set()
        gts = self._list_images(gt, ambiguous=duplicates)
        lqs = self._list_images(lq, ambiguous=duplicates)
        for stem in sorted(duplicates):
            self.log(t(f"Nom ambigu : {stem}", f"Ambiguous name: {stem}"), callback)
        for stem in sorted(gts.keys() - lqs.keys() - duplicates):
            self.log(t(f"LQ manquant : {stem}", f"Missing LQ: {stem}"), callback)
        for stem in sorted(lqs.keys() - gts.keys() - duplicates):
            self.log(t(f"GT manquant : {stem}", f"Missing GT: {stem}"), callback)
        return [(s, Path(gts[s]), Path(lqs[s])) for s in sorted((gts.keys() & lqs.keys()) - duplicates)]

    @staticmethod
    def _decode(path):
        """Full decode (verify() alone does not read the pixel data: a truncated file
        passed). Returns the size."""
        with Image.open(path) as img:
            img.load()
            return img.size

    def check_integrity(self, folder_path, callback=None, lq_folder_path=None):
        """Checks that every image decodes (recursive), and with lq_folder_path that every
        HR image has its LQ (same name, any extension) with an integer HR/LQ ratio."""
        t = self._t
        if is_lmdb_path(folder_path) or is_lmdb_path(lq_folder_path):
            self.log(t("Pour vérifier l’intégrité des images LMDB, sélectionnez les dossiers d’images sources.",
                       "To check the integrity of LMDB images, select the source image folders."), callback)
            return
        if not os.path.exists(folder_path):
            self.log(t("[ERREUR] Le dossier n'existe pas.", "[ERROR] The folder does not exist."), callback)
            return
        coll = []
        images = self._list_images(folder_path, coll)
        total = len(images)
        if total == 0:
            self.log(t("[ERREUR] Aucune image prise en charge (png, jpg, webp, bmp, tif) dans ce dossier.",
                       "[ERROR] No supported image (png, jpg, webp, bmp, tif) in this folder."), callback)
            return
        self.log(t(f"--- Vérification de {total} images (sous-dossiers inclus, décodage complet) ---",
                   f"--- Checking {total} images (subfolders included, full decode) ---"), callback)
        if coll:
            self.log(t(f"[NOMS EN DOUBLE] {len(coll)} fichier(s) au même nom avec une autre extension "
                       f"(un seul est utilisé) : {', '.join(coll[:20])}",
                       f"[DUPLICATE NAMES] {len(coll)} file(s) with the same name and another extension "
                       f"(only one is used): {', '.join(coll[:20])}"), callback)
        corrupted, dims = [], {}
        for stem, full_path in images.items():
            try:
                dims[stem] = self._decode(full_path)
            except Exception as e:
                corrupted.append(stem)
                self.log(t(f"[CORROMPU] {stem} : {e}", f"[CORRUPTED] {stem}: {e}"), callback)
        if not corrupted:
            self.log(t(f"[OK] Aucune image corrompue sur {total} fichiers.",
                       f"[OK] No corrupted image among {total} files."), callback)
        else:
            self.log(t(f"[ATTENTION] {len(corrupted)} image(s) corrompue(s) !",
                       f"[WARNING] {len(corrupted)} corrupted image(s)!"), callback)

        if not lq_folder_path:
            return
        if not os.path.exists(lq_folder_path):
            self.log(t("[ERREUR] Le dossier LQ n'existe pas.", "[ERROR] The LQ folder does not exist."), callback)
            return
        lq_coll = []
        lq_images = self._list_images(lq_folder_path, lq_coll)
        if lq_coll:
            self.log(t(f"[NOMS EN DOUBLE LQ] {', '.join(lq_coll[:20])}", f"[DUPLICATE LQ NAMES] {', '.join(lq_coll[:20])}"), callback)
        missing_lq = sorted(set(images) - set(lq_images))
        missing_hr = sorted(set(lq_images) - set(images))
        self.log(t(f"--- Vérification des paires HR/LQ ({len(images)} HR, {len(lq_images)} LQ) ---",
                   f"--- Checking HR/LQ pairs ({len(images)} HR, {len(lq_images)} LQ) ---"), callback)
        if missing_lq:
            self.log(t(f"[PAIRE MANQUANTE] {len(missing_lq)} HR sans LQ : ", f"[MISSING PAIR] {len(missing_lq)} HR without LQ: ")
                     + f"{', '.join(missing_lq[:20])}{' …' if len(missing_lq) > 20 else ''}", callback)
        if missing_hr:
            self.log(t(f"[PAIRE MANQUANTE] {len(missing_hr)} LQ sans HR : ", f"[MISSING PAIR] {len(missing_hr)} LQ without HR: ")
                     + f"{', '.join(missing_hr[:20])}{' …' if len(missing_hr) > 20 else ''}", callback)
        bad_ratio, lq_bad = [], []
        for stem in sorted(set(images) & set(lq_images)):
            try:
                lw, lh = self._decode(lq_images[stem])
            except Exception as e:
                lq_bad.append(stem)
                self.log(t(f"[LQ CORROMPU] {stem} : {e}", f"[LQ CORRUPTED] {stem}: {e}"), callback)
                continue
            if stem in corrupted:
                continue
            hw, hh = dims.get(stem, (0, 0))
            if lw <= 0 or lh <= 0 or hw % lw != 0 or hh % lh != 0 or (hw // lw) != (hh // lh):
                bad_ratio.append(f"{stem} (HR {hw}x{hh} / LQ {lw}x{lh})")
        if bad_ratio:
            self.log(t(f"[RÉSOLUTION INCOHÉRENTE] {len(bad_ratio)} paire(s) sans ratio HR/LQ entier : ",
                       f"[RESOLUTION MISMATCH] {len(bad_ratio)} pair(s) without an integer HR/LQ ratio: ")
                     + f"{', '.join(bad_ratio[:20])}{' …' if len(bad_ratio) > 20 else ''}", callback)
        if not (missing_lq or missing_hr or bad_ratio or lq_bad or corrupted or coll or lq_coll):
            self.log(t("[OK] Toutes les paires HR/LQ sont présentes, lisibles et cohérentes en résolution.",
                       "[OK] Every HR/LQ pair is present, readable and resolution-consistent."), callback)

    def resize_images(self, input_folder, output_folder, max_size, callback=None):
        """Redimensionne les images pour qu'elles rentrent dans max_size x max_size"""
        if not os.path.exists(input_folder):
            self.log(tr("[ERREUR] Dossier source introuvable.", "[ERROR] Source folder not found."), callback)
            return
        
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            self.log(tr(f"[INFO] Dossier destination créé : {output_folder}", f"[INFO] Created output folder: {output_folder}"), callback)

        files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        total = len(files)
        
        self.log(tr(f"--- Début Redimensionnement (Max: {max_size}px) ---", f"--- Resizing (max: {max_size}px) ---"), callback)

        # Fonction interne pour le multithreading
        def process_one(filename):
            try:
                in_path = os.path.join(input_folder, filename)
                out_path = os.path.join(output_folder, filename)
                
                with Image.open(in_path) as img:
                    # Convertir en RGB si nécessaire (pour éviter crash PNG transparent vers JPG)
                    if img.mode in ("RGBA", "P"):
                        img = img.convert("RGB")
                    
                    # Calcul ratio
                    w, h = img.size
                    if w > max_size or h > max_size:
                        img.thumbnail((max_size, max_size), Image.LANCZOS)
                        img.save(out_path, quality=95)
                        return f"[RESIZE] {filename} -> {img.size}"
                    else:
                        # Si déjà plus petit, on copie juste (ou on resave)
                        img.save(out_path, quality=95)
                        return tr(f"[COPY] {filename} (Déjà ok)", f"[COPY] {filename} (Already ok)")
            except Exception as e:
                return tr(f"[ERREUR] {filename} : {e}", f"[ERROR] {filename}: {e}")

        # Utilisation de ThreadPool pour aller plus vite (IO bound)
        with ThreadPoolExecutor(max_workers=4) as executor:
            for result in executor.map(process_one, files):
                # On pourrait logger chaque fichier mais ça spamme trop l'UI
                pass 
        
        self.log(tr(
            f"[TERMINÉ] Traitement fini. Images sauvegardées dans {output_folder}",
            f"[DONE] Processing complete. Images saved in {output_folder}",
        ), callback)


@dataclass(frozen=True)
class PairScore:
    stem: str
    gt: Path
    lq: Path
    psnr: float | None
    ssim: float
    shift: tuple[float, float] | None
    score: float
    stamps: tuple


def _phase_shift(gt, upscaled, limit=512):
    """Estimate the displacement in GT pixels, or None for an ambiguous peak."""
    import numpy as np

    height, width = gt.shape[:2]
    factor = min(1., limit / max(width, height))
    w, h = round(width * factor), round(height * factor)
    if min(w, h) < 8:
        return None

    def spectrum(image):
        gray = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
        if factor < 1:
            gray = np.asarray(Image.fromarray(gray).resize((w, h), Image.Resampling.BOX))
        if gray.std() < .005:
            return None
        return np.fft.rfft2((gray - gray.mean()) * np.outer(np.hanning(h), np.hanning(w)))

    a, b = spectrum(gt), spectrum(upscaled)
    if a is None or b is None:
        return None
    cross = b * a.conj()
    surface = np.fft.irfft2(cross / np.maximum(abs(cross), 1e-12), s=(h, w), axes=(0, 1))
    y, x = np.unravel_index(surface.argmax(), surface.shape)
    peak = surface[y, x]

    def offset(left, right):
        curvature = 2 * (2 * peak - left - right)
        return (right - left) / curvature if curvature > 0 else 0.

    dy = offset(surface[(y - 1) % h, x], surface[(y + 1) % h, x])
    dx = offset(surface[y, (x - 1) % w], surface[y, (x + 1) % w])
    surface[np.ix_((y + np.arange(-2, 3)) % h, (x + np.arange(-2, 3)) % w)] = 0
    if peak < max(.05, 8 * surface.std(), 1.15 * surface.max()):
        return None
    return ((x + dx + w / 2) % w - w / 2) * width / w, ((y + dy + h / 2) % h - h / 2) * height / h


def _dataset_roots(gt, lq):
    if is_lmdb_path(gt) or is_lmdb_path(lq):
        raise ValueError(tr("Le classement et le déplacement des paires nécessitent des dossiers d’images.",
                            "Ranking and moving pairs require image folders."))
    roots = Path(gt).resolve(strict=True), Path(lq).resolve(strict=True)
    a, b = roots
    if (a == b or a in b.parents or b in a.parents
            or any(not p.is_dir() or p == p.parent or "_rejected" in map(str.casefold, p.parts) for p in roots)):
        raise ValueError(DatasetTools._t("Choisir deux dossiers GT et LQ distincts, hors des rejets.",
                                        "Choose two separate GT and LQ folders outside the rejects."))
    return roots


def _file_stamp(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ino


def _check_scored_file(path, stamp):
    if path.resolve(strict=True) != path or _file_stamp(path) != stamp:
        raise ValueError(DatasetTools._t(f"Image changée depuis l’analyse : {path}",
                                        f"Image changed since analysis: {path}"))


def score_pairs(gt, lq, log=None):
    """Rank by (1 − SSIM) + RGB RMSE + a penalty for a confident shift."""
    import numpy as np
    from .image_io import resize_float
    from .image_metrics import load01, psnr, ssim

    gt, lq = _dataset_roots(gt, lq)
    tools = DatasetTools()
    t = tools._t
    scores = []
    for stem, gt_path, lq_path in tools.match_pairs(gt, lq, log):
        try:
            if any(path.resolve(strict=True) != path for path in (gt_path, lq_path)):
                raise ValueError(t("lien vers un autre fichier", "link to another file"))
            stamps = _file_stamp(gt_path), _file_stamp(lq_path)
            a, b = load01(gt_path), load01(lq_path)
            h, w = a.shape[:2]
            lh, lw = b.shape[:2]
            if h % lh or w % lw or h // lh != w // lw:
                raise ValueError(t("ratio GT/LQ incohérent", "inconsistent GT/LQ ratio"))
            up = np.clip(resize_float(b, (w, h)), 0., 1.)
            p, s = psnr(a, up), ssim(a, up)
            shift = _phase_shift(a, up)
            # A half-pixel tolerance leaves ordinary interpolation offsets unpenalized.
            penalty = min(.5, max(0., math.hypot(*shift) - .5) / 8) if shift else 0.
            scores.append(PairScore(stem, gt_path, lq_path, p, s, shift,
                                    1 - s + (10 ** (-p / 20) if p is not None else 0.) + penalty,
                                    stamps))
        except Exception as e:
            tools.log(t(f"Paire ignorée {stem} : {e}", f"Skipped pair {stem}: {e}"), log)
    return sorted(scores, key=lambda row: (-row.score, row.stem))


def _reject_dir(root, batch):
    return root.parent / "_rejected" / root.name / batch


def _move_file(src, dst):
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    src.rename(dst)


def _move_pair(paths):
    moved = []
    try:
        for src, dst in paths:
            _move_file(src, dst)
            moved.append((src, dst))
    except OSError:
        for src, dst in reversed(moved):
            _move_file(dst, src)
        raise


_MOVE_FIELDS = ("stem", "gt_original", "gt_rejected", "lq_original", "lq_rejected")


def reject_pairs(gt, lq, rows):
    """Quarantine pairs with a write-ahead CSV, preserving their relative paths."""
    gt, lq = _dataset_roots(gt, lq)
    if not rows:
        raise ValueError(DatasetTools._t("Aucune paire sélectionnée.", "No selected pairs."))
    batch = uuid4().hex
    reject_gt, reject_lq = _reject_dir(gt, batch), _reject_dir(lq, batch)
    for folder in (reject_gt, reject_lq):
        if folder.resolve() != folder:
            raise ValueError(str(folder))
    manifest = reject_gt / "moves.csv"
    entries = []
    for row in rows:
        paths = []
        for root, folder, src, stamp in zip((gt, lq), (reject_gt, reject_lq), (row.gt, row.lq), row.stamps):
            _check_scored_file(src, stamp)
            paths.extend((src, folder / src.relative_to(root)))
        entries.append((row.stem, *paths))
    for folder in (reject_gt, reject_lq):
        folder.mkdir(parents=True)
    with manifest.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_MOVE_FIELDS)
        writer.writerows(entries)
        f.flush()
        os.fsync(f.fileno())
    try:
        for row, (_, g, gr, l, lr) in zip(rows, entries):
            gr.parent.mkdir(parents=True, exist_ok=True)
            lr.parent.mkdir(parents=True, exist_ok=True)
            _check_scored_file(g, row.stamps[0])
            _check_scored_file(l, row.stamps[1])
            _move_pair(((g, gr), (l, lr)))
    except (OSError, ValueError) as e:
        raise OSError(DatasetTools._t(f"Déplacement interrompu. Journal : {manifest} — {e}",
                                      f"Move interrupted. Log: {manifest} — {e}")) from e
    return manifest


def restore_rejected_pairs(manifest, gt, lq):
    """Undo completed or interrupted moves from a CSV for the selected dataset."""
    gt, lq = _dataset_roots(gt, lq)
    manifest = Path(manifest).resolve(strict=True)
    batch = manifest.parent.name
    if (len(batch) != 32 or any(c not in "0123456789abcdef" for c in batch)
            or manifest != _reject_dir(gt, batch) / "moves.csv"):
        raise ValueError(DatasetTools._t("Le journal ne correspond pas au dossier GT.",
                                        "The log does not match the GT folder."))
    restore = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != _MOVE_FIELDS:
            raise ValueError(DatasetTools._t("Format de journal invalide.", "Invalid log format."))
        for row in reader:
            candidates = []
            for root, prefix in ((gt, "gt"), (lq, "lq")):
                src, dst = Path(row[prefix + "_rejected"]), Path(row[prefix + "_original"])
                if (dst.resolve() != dst or src.resolve() != src
                        or dst.relative_to(root).with_suffix("").as_posix() != row["stem"]
                        or src != _reject_dir(root, batch) / dst.relative_to(root)):
                    raise ValueError(str(dst))
                candidates.append((src, dst))
            # The log also includes pairs that were never moved or are already restored.
            paths = []
            for src, dst in candidates:
                if src.is_file() and not os.path.lexists(dst):
                    paths.append((src, dst))
                elif os.path.lexists(src) or not dst.is_file():
                    raise ValueError(DatasetTools._t(f"Restauration impossible pour {dst}",
                                                    f"Cannot restore {dst}"))
            if paths:
                restore.append(paths)
    for paths in restore:
        for _, dst in paths:
            dst.parent.mkdir(parents=True, exist_ok=True)
        _move_pair(paths)
    return len(restore)


def val_scale_mismatch(gt_dirs, lq_dirs, scale, sample=8):
    """Checks that validation LQ images are their GT divided by `scale`.

    A paired validation set whose LQ has the GT size (a 1x restoration set) is
    accepted silently by the engine: the x`scale` output gets resized back to the
    GT size before PSNR/SSIM, so the metrics (and the automatic GAN start) no
    longer measure the upscale. Returns up to `sample` mismatches as
    (name, (gt_w, gt_h), (lq_w, lq_h)); empty when the set is fine, scale <= 1,
    or the folders or LMDB metadata cannot be read."""
    try:
        scale = int(scale)
    except (TypeError, ValueError):
        return []
    if scale <= 1:
        return []
    gt_dirs = [gt_dirs] if isinstance(gt_dirs, (str, os.PathLike)) else list(gt_dirs or [])
    lq_dirs = [lq_dirs] if isinstance(lq_dirs, (str, os.PathLike)) else list(lq_dirs or [])
    tools = DatasetTools()

    def collect(roots):
        entries = {}
        for root in roots:
            if is_lmdb_path(root):
                try:
                    sizes = lmdb_image_sizes(root)
                except (OSError, UnicodeError):
                    continue
                entries.update((os.path.splitext(name)[0], (name, size)) for name, size in sizes.items())
            elif root and os.path.isdir(root):
                entries.update((stem, (os.path.basename(path), path))
                               for stem, path in tools._list_images(root).items())
        return entries

    def image_size(source):
        if isinstance(source, tuple):
            return source
        with Image.open(source) as image:
            return image.size

    gts, lqs = collect(gt_dirs), collect(lq_dirs)
    bad = []
    for stem in sorted(set(gts) & set(lqs))[:sample]:
        name, gt_source = gts[stem]
        _, lq_source = lqs[stem]
        try:
            gw, gh = image_size(gt_source)
            lw, lh = image_size(lq_source)
        except Exception:
            continue
        if abs(lw * scale - gw) > scale or abs(lh * scale - gh) > scale:
            bad.append((name, (gw, gh), (lw, lh)))
    return bad
