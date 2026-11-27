"""
onnx_runner.py — Standalone ONNX super-resolution inference subprocess.

Run inside an engine venv (which has onnxruntime-gpu) because the frozen
portable exe does not bundle onnxruntime. Mirrors _onnx_upscale() in
quick_upscale.py.

Usage:
    python onnx_runner.py <model.onnx> <input> <output> [out_format] [bit_depth] [quality] [ort_options_json]
    python onnx_runner.py --persistent   # JSON-lines protocol used by Quick Upscale
"""
import json
import sys
import os

if __package__:
    from .translations import script_tr as tr
else:
    from translations import script_tr as tr

# Force UTF-8 stdout so emoji/accents don't crash on cp1252
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _imwrite_u(path, arr):
    """cv2.imwrite that also works with non-ASCII Windows paths (imencode + tofile)."""
    import os as _os
    import cv2 as _cv2
    ext = _os.path.splitext(path)[1] or ".png"
    ok, buf = _cv2.imencode(ext, arr)
    if not ok:
        return False
    buf.tofile(path)
    return True


def _save_output(arr, path, out_format, bit_depth, quality):
    import numpy as np
    from PIL import Image
    out_format = (out_format or "PNG").upper()
    if bit_depth == 16 and out_format in ("PNG", "TIFF"):
        a16 = (arr.clip(0, 1) * 65535.0).round().astype(np.uint16)
        # PIL doesn't support uint16 RGB directly — use cv2 (always in venv)
        import cv2
        bgr = a16[:, :, ::-1] if a16.ndim == 3 else a16  # RGB→BGR for cv2
        if not _imwrite_u(path, np.ascontiguousarray(bgr)):
            raise RuntimeError(f"16-bit write failed: {path}")
        return
    a8 = (arr.clip(0, 1) * 255.0).round().astype(np.uint8)
    im = Image.fromarray(a8)
    if out_format in ("JPG", "JPEG"):
        im.save(path, quality=int(quality))
    elif out_format == "WEBP":
        im.save(path, quality=int(quality))
    else:
        im.save(path)


def _infer_image(session, input_path, output_path, out_format, bit_depth, quality, log):
    import numpy as np
    from PIL import Image

    with Image.open(input_path) as img:
        img_np = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    img_t = np.transpose(img_np, (2, 0, 1))[np.newaxis]  # [1,3,H,W]
    log(f"[ONNX] Inference {img_t.shape[3]}x{img_t.shape[2]}...")
    out_np = session.run(img_t)

    out_np = out_np.astype(np.float32).squeeze(0).clip(0, 1)  # [3,H,W]
    out_np = np.transpose(out_np, (1, 2, 0))                  # [H,W,3]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    _save_output(out_np, output_path, out_format, bit_depth, quality)
    log(tr(f"[ONNX] Sauvegarde : {output_path}", f"[ONNX] Saving: {output_path}"))


def _persistent(session_class):
    session = None
    notes = []
    for line in sys.stdin:
        notes.clear()
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                return
            if cmd == "init":
                session = session_class(req["model"], req.get("ort_options"), notes.append)
                notes.append(tr(
                    f"[ONNX] Providers actifs = {session.session.get_providers()}",
                    f"[ONNX] Active providers = {session.session.get_providers()}",
                ))
                reply = {"status": "ready", "arch": "onnx"}
            elif cmd == "infer" and session is not None:
                save = req.get("save", {})
                _infer_image(session, req["input"], req["output"], save.get("format", "PNG"),
                             save.get("bit_depth", 8), save.get("quality", 95), lambda _: None)
                reply = {"status": "ok", "msg": req["output"]}
            else:
                reply = {"status": "error", "msg": f"Unknown ONNX worker command: {cmd}"}
        except Exception as e:
            reply = {"status": "error", "msg": str(e)}
        if notes:
            reply["note"] = "\n".join(notes)
        print(json.dumps(reply, ensure_ascii=False), flush=True)


def main():
    # The portable app ships raw src/core scripts for the engine venv to run.
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from src.core.ort_session import OrtImageSession

    if sys.argv[1:] == ["--persistent"]:
        _persistent(OrtImageSession)
        return
    if len(sys.argv) < 4:
        print("Usage: onnx_runner.py <model.onnx> <input> <output> [fmt] [bits] [quality] [ort_options_json]", flush=True)
        sys.exit(2)

    model_path, input_path, output_path = sys.argv[1:4]
    out_format = sys.argv[4] if len(sys.argv) > 4 else "PNG"
    bit_depth = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    quality = int(sys.argv[6]) if len(sys.argv) > 6 else 95
    options = json.loads(sys.argv[7]) if len(sys.argv) > 7 else None

    def log(message):
        print(message, flush=True)

    log(tr("[ONNX] Chargement du modele...", "[ONNX] Loading model..."))
    try:
        session = OrtImageSession(model_path, options, log)
        log(tr(
            f"[ONNX] Providers actifs = {session.session.get_providers()}",
            f"[ONNX] Active providers = {session.session.get_providers()}",
        ))
        _infer_image(session, input_path, output_path, out_format, bit_depth, quality, log)
    except Exception as e:
        log(tr(f"[ONNX] ERREUR : {e}", f"[ONNX] ERROR: {e}"))
        sys.exit(1)


if __name__ == "__main__":
    main()
