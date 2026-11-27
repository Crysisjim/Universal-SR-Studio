"""
src/core/ort_session.py
═══════════════════════════════════════════════════════════════════════════════
Module-level OnnxRuntime InferenceSession cache.

Problem Chaiinner / every ONNX pipeline:
  Creating InferenceSession is slow (1-10s on GPU — CUDA context init, TRT
  engine build).  If recreated per frame or per upscale job, the first image
  of every batch "freezes" for several seconds.

Fix:
  Post-processing sessions are keyed by path, model revision, providers and settings.
  Even if TemporalFixProcessor / UndistortProcessor instances are garbage-
  collected between jobs, the ORT session stays warm in GPU VRAM.

  Only evict if user explicitly calls evict() or the process exits.

Usage:
    from src.core.ort_session import get_ort_session
    sess = get_ort_session("/path/model.onnx", backend="ort")
    out  = sess.run(None, {inp_name: inp_np})

TRT engine and timing caches live under the application's engine root.

v2.5.7 — Universal SR Studio
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ONNX_OK = False
torch = None
try:
    # torch first: onnxruntime-gpu then reuses torch's CUDA 12 / cuDNN 9 DLLs.
    import torch  # noqa: F401
except Exception:
    pass
try:
    import onnxruntime as ort
    _ONNX_OK = True
    try:
        ort.set_default_logger_severity(3)  # native log is UTF-16: garbage in the UI log
    except Exception:
        pass
except ImportError:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Provider helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_onnx_available() -> bool:
    return _ONNX_OK


def available_providers() -> List[str]:
    if not _ONNX_OK:
        return []
    return ort.get_available_providers()


def providers_for_backend(backend: str) -> List[str]:
    """
    Map user backend name → ORT provider chain (most preferred first).

    backend
    -------
    "trt"  → TensorRT EP → CUDA EP → CPU EP
    "ort"  → CUDA EP → CPU EP          (default, GPU auto)
    "cuda" → CUDA EP → CPU EP          (alias for ort)
    "cpu"  → CPU EP only

    Providers not present on the system are still included; ORT will log a
    warning and skip them, falling through to the next available one.
    CPU EP is always present and acts as final fallback.
    """
    if backend in ("trt", "tensorrt"):
        return ["TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider"]
    elif backend in ("ort", "cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:  # "cpu"
        return ["CPUExecutionProvider"]


def detect_active_backend(onnx_path: str) -> Optional[str]:
    """Return the backend key of a cached session for onnx_path, or None."""
    return _SESSION_CACHE.active_backend(onnx_path)


_GRAPH_LEVELS = {"disabled": "ORT_DISABLE_ALL", "basic": "ORT_ENABLE_BASIC",
                 "extended": "ORT_ENABLE_EXTENDED", "all": "ORT_ENABLE_ALL",
                 "5": "ORT_ENABLE_ALL"}
_CUDA = "CUDAExecutionProvider"
_TRT = "TensorrtExecutionProvider"
_CPU = "CPUExecutionProvider"


def _model_revision(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _trt_cache_paths(onnx_path, graph_level, fp16, engine_cache, timing_cache):
    from src.core.engine_paths import base_engine_path

    def fingerprint(*parts):
        return hashlib.sha256(repr(parts).encode()).hexdigest()[:24]

    gpu = None
    if torch is not None and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = (p.name, p.major, p.minor, str(getattr(p, "uuid", "")))
    root = Path(base_engine_path()) / "cache" / "onnxruntime" / "tensorrt"
    runtime = fingerprint(ort.__version__, gpu)
    paths = {}
    if engine_cache:
        path = Path(onnx_path).resolve()
        paths["trt_engine_cache_path"] = root / "engines" / runtime / fingerprint(
            str(path), _model_revision(path), graph_level, fp16)
    if timing_cache:
        paths["trt_timing_cache_path"] = root / "timing" / runtime
    for key, folder in paths.items():
        folder.mkdir(parents=True, exist_ok=True)
        paths[key] = str(folder)
    return paths


def _build_session(onnx_path, providers, options, *, cuda_graph=False, trt_fp16=False):
    if not _ONNX_OK:
        raise ImportError("onnxruntime-gpu not found. Install: pip install onnxruntime-gpu")
    # The community's "level 5" refers to the highest level, an enum value in ORT.
    level = _GRAPH_LEVELS.get(str(options.get("optimization", "all")), "ORT_ENABLE_ALL")
    so = ort.SessionOptions()
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    so.log_severity_level = 4

    chain = []
    available = available_providers()
    for provider in providers:
        if provider not in available:
            continue
        if provider == _TRT:
            engine_cache = options.get("trt_engine_cache", True)
            timing_cache = options.get("trt_timing_cache", True)
            trt_options = {"trt_engine_cache_enable": engine_cache,
                           "trt_timing_cache_enable": timing_cache,
                           "trt_fp16_enable": trt_fp16,
                           "trt_max_workspace_size": 2 << 30}
            if engine_cache or timing_cache:
                trt_options.update(_trt_cache_paths(onnx_path, level, trt_fp16, engine_cache, timing_cache))
            chain.append((provider, trt_options))
        elif provider == _CUDA:
            cuda_options = {"cudnn_conv_use_max_workspace": "1"}
            if cuda_graph:
                cuda_options["enable_cuda_graph"] = True
            chain.append((provider, cuda_options))
        else:
            chain.append(provider)
    return ort.InferenceSession(onnx_path, sess_options=so, providers=chain)


class OrtImageSession:
    """Single-worker RGB SR session with optional persistent CUDA Graph I/O binding."""

    def __init__(self, path, options=None, log=None):
        self.path = path
        self.options = options or {}
        self.log = log or (lambda _: None)
        backend = self.options.get("backend", "auto")
        resolved = backend
        if backend == "auto":
            resolved = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self.providers = providers_for_backend(resolved)
        self.session = _build_session(path, self.providers, self.options)
        self.binding = self.input_value = self.output_value = None
        if self.options.get("cuda_graph") and backend in ("auto", "cuda", "ort"):
            self._enable_cuda_graph()
        active = self.session.get_providers()
        if self.providers[0] not in active:
            self.log(self._t(f"ONNX : {self.providers[0]} indisponible. Fournisseur actif : {active[0]}.",
                             f"ONNX: {self.providers[0]} unavailable. Active provider: {active[0]}."))

    def _t(self, fr, en):
        return en if self.options.get("lang") == "en" else fr

    def _enable_cuda_graph(self):
        import numpy as np

        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        if (_CUDA not in self.session.get_providers() or len(inputs) != 1 or len(outputs) != 1
                or any(n.type not in dtypes or not n.shape or not all(type(d) is int and d > 0 for d in n.shape)
                       for n in (*inputs, *outputs))):
            self.log(self._t("CUDA Graph requiert le fournisseur CUDA et des entrées/sorties statiques.",
                             "CUDA Graph requires the CUDA provider and static inputs/outputs."))
            return
        inp, out = inputs[0], outputs[0]
        self.session = None  # Release the ordinary session before allocating the captured one.
        try:
            self.session = _build_session(self.path, self.providers, self.options, cuda_graph=True)
            if _CUDA not in self.session.get_providers():
                raise RuntimeError("CUDAExecutionProvider")
            binding = self.session.io_binding()
            input_value = ort.OrtValue.ortvalue_from_shape_and_type(inp.shape, dtypes[inp.type], "cuda", 0)
            output_value = ort.OrtValue.ortvalue_from_shape_and_type(out.shape, dtypes[out.type], "cuda", 0)
            binding.bind_ortvalue_input(inp.name, input_value)
            binding.bind_ortvalue_output(out.name, output_value)
            self.binding, self.input_value, self.output_value = binding, input_value, output_value
        except Exception as e:
            self._disable_cuda_graph(e)

    def _disable_cuda_graph(self, error):
        self.binding = self.input_value = self.output_value = self.session = None
        self.log(self._t(f"CUDA Graph indisponible ({error}). Reprise en inférence standard.",
                         f"CUDA Graph unavailable ({error}). Resuming with standard inference."))
        self.session = _build_session(self.path, self.providers, self.options)

    def run(self, image):
        import numpy as np

        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(self._t("Ce modèle ONNX attend plusieurs entrées.",
                                     "This ONNX model requires multiple inputs."))
        inp = inputs[0]
        if len(inp.shape) != image.ndim or any(type(d) is int and d != size for d, size in zip(inp.shape, image.shape)):
            raise ValueError(self._t(f"Forme d’entrée ONNX attendue {inp.shape}, reçue {list(image.shape)}.",
                                     f"Expected ONNX input shape {inp.shape}, got {list(image.shape)}."))
        image = np.ascontiguousarray(image, dtype=np.float16 if inp.type == "tensor(float16)" else np.float32)
        if self.binding is not None:
            try:
                self.input_value.update_inplace(image)
                self.session.run_with_iobinding(self.binding)
                return self.output_value.numpy()
            except Exception as e:
                self._disable_cuda_graph(e)
        return self.session.run(None, {inp.name: image})[0]


# ─────────────────────────────────────────────────────────────────────────────
# Session cache
# ─────────────────────────────────────────────────────────────────────────────

class _OrtSessionCache:
    """Thread-safe, process-wide InferenceSession registry."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple, "ort.InferenceSession"] = {}
        self._lock  = threading.Lock()

    def get(self,
            onnx_path: str,
            providers: List[str], options: dict) -> "ort.InferenceSession":
        """Return cached session, creating it on first call."""
        if not _ONNX_OK:
            raise ImportError(
                "onnxruntime-gpu not found.\n"
                "Install: pip install onnxruntime-gpu"
            )
        key = (onnx_path, tuple(providers), _model_revision(onnx_path),
               options.get("optimization", "all"), options.get("trt_engine_cache", True),
               options.get("trt_timing_cache", True))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = _build_session(onnx_path, providers, options, trt_fp16=True)
            return self._cache[key]

    def evict(self, onnx_path: Optional[str] = None) -> None:
        """Remove cached session(s).  None = clear everything."""
        with self._lock:
            if onnx_path is None:
                self._cache.clear()
            else:
                gone = [k for k in self._cache if k[0] == onnx_path]
                for k in gone:
                    del self._cache[k]

    def active_backend(self, onnx_path: str) -> Optional[str]:
        with self._lock:
            for key, session in self._cache.items():
                path = key[0]
                if path == onnx_path:
                    p0 = session.get_providers()[0]
                    if p0 == "TensorrtExecutionProvider":
                        return "trt"
                    elif p0 == "CUDAExecutionProvider":
                        return "ort"
                    else:
                        return "cpu"
            return None

# Module-level singleton
_SESSION_CACHE = _OrtSessionCache()


def get_ort_session(onnx_path: str, backend: str = "ort", options: Optional[dict] = None) -> "ort.InferenceSession":
    """
    Get (or create and cache) an ORT session.

    Parameters
    ----------
    onnx_path : str
        Absolute path to .onnx file.
    backend : str
        "ort" | "cuda"  → CUDA EP → CPU EP  (default)
        "trt"           → TRT EP → CUDA EP → CPU EP
        "cpu"           → CPU EP only
    options : dict, optional
        Optimization level and TensorRT cache flags. CUDA Graph uses OrtImageSession
        so bound buffers remain valid across repeated image inference.

    Returns
    -------
    ort.InferenceSession  (loaded once, returned instantly on subsequent calls)
    """
    providers = providers_for_backend(backend)
    return _SESSION_CACHE.get(onnx_path, providers, options or {})
