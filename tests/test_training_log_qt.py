import os
import shutil
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QFileDialog

from qt_ui.i18n import tr
from qt_ui.tabs.config_tab import ConfigTab
from qt_ui.tabs.run_tab import RunTab, _load_any_config
from src.core.compute_estimator import estimate_training_time, run_params_from_config


class _Mem:
    def __init__(self):
        self.values = {}

    def get(self, key, default=""):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


@pytest.fixture
def test_root(monkeypatch):
    test_dir = Path(__file__).resolve().parent
    root = test_dir / f"training_log_{uuid4().hex}"
    root.mkdir()
    monkeypatch.setenv("USRS_EXPERIMENTAL_ROOT", str(root))
    yield root
    if root.resolve().parent == test_dir:
        shutil.rmtree(root)


@pytest.fixture
def app(monkeypatch, test_root):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def run_tab(app):
    with patch.object(RunTab, "_poll_stats"), patch.object(RunTab, "_auto_load"):
        tab = RunTab(_Mem())
        yield tab
        tab.close()


def test_idle_timer_releases_startup_info_and_leaves_wrapped_iterations(run_tab):
    tab = run_tab
    assert tab._log_idle.interval() == 1500
    tab._log_idle.setInterval(25)
    idle = QSignalSpy(tab._log_idle.timeout)
    tab._on_runner_log("\x1b[2m[11/28/26 16:33:56]\x1b[0m INFO     "
                       "Start training from epoch: \x1b[1m0\x1b[0m, iter: training.py:448\n")
    assert idle.wait(500)
    assert "Start training" not in tab.log.toPlainText()
    tab._on_runner_log("                             0.\n")
    tab._on_runner_log("C:\\torch\\autograd.py:1072: UserWarning: non-deterministic CUDA op\n")
    assert idle.wait(500)
    assert "Start training from epoch: 0, iter: 0." in tab.log.toPlainText()

    tab._on_runner_log("[11/28/26 16:33:57] INFO     [epoch:   0, iter:      10,           logger.py:161\n")
    tab._on_runner_log("                             lr:(1.0e-4)] [performance: 2.0 it/s]\n")
    assert idle.wait(500)
    assert not tab.hist["loss"]
    tab._on_runner_log("                             l_g_total: 0.125 scale_g: 1.0\n")
    assert tab.hist["loss"] == [(10, 0.125)]


def test_resume_path_rejoins_hard_and_soft_wraps(run_tab):
    first_word = "C:\\" + "a" * 82
    path = f"{first_word} with spaces\\net_g_ema_151.safetensors"
    lines = ["Set pretrain_network_g to ", first_word[:80], path[80:]]
    for line in lines:
        run_tab._on_runner_log(line + "\n")
    assert run_tab.log.toPlainText().splitlines() == [f"Set pretrain_network_g to {path}"]


def test_vram_warning_requires_persistent_saturation_and_progress_problem(run_tab):
    tab = run_tab
    warning = tr("[ATTENTION] VRAM GPU", "[WARNING] GPU VRAM")
    with patch("qt_ui.tabs.run_tab.time.monotonic", return_value=0):
        tab._track_vram_log("Start training from epoch: 0, iter: 0.", False)
        tab._vram_log_freq = 10
        tab._track_vram_iteration(10, "2.0")
        tab._track_vram_iteration(20, "2.0")
    tab._check_vram_overflow(97, 5)
    with patch("qt_ui.tabs.run_tab.time.monotonic", return_value=15):
        tab._track_vram_iteration(30, "1.95")
    tab._check_vram_overflow(97, 20)
    assert warning not in tab.log.toPlainText()

    with patch("qt_ui.tabs.run_tab.time.monotonic", return_value=25):
        tab._track_vram_iteration(40, "0.2")
    tab._check_vram_overflow(98, 26)
    assert warning not in tab.log.toPlainText()
    with patch("qt_ui.tabs.run_tab.time.monotonic", return_value=40):
        tab._track_vram_iteration(50, "0.2")
    tab._check_vram_overflow(98, 40)
    tab._check_vram_overflow(99, 41)
    assert tab.log.toPlainText().count(warning) == 1

    tab._reset_vram_watch()
    tab._vram_expected_speed = 0.25  # 400 s between reports at print_freq=100.
    tab._vram_last_progress = 0
    tab._check_vram_overflow(97, 0)
    tab._check_vram_overflow(97, 799)
    tab._check_vram_overflow(96, 800)
    assert tab.log.toPlainText().count(warning) == 1
    tab._check_vram_overflow(97, 801)
    tab._check_vram_overflow(97, 1601)
    assert tab.log.toPlainText().count(warning) == 2

    tab._reset_vram_watch()
    tab._vram_last_progress = 0
    tab._check_vram_overflow(97, 0)
    with patch("qt_ui.tabs.run_tab.time.monotonic", return_value=110):
        tab._track_vram_log("Test tsurune084:  40% -------- 8/20", False)
    tab._check_vram_overflow(97, 350)
    assert tab.log.toPlainText().count(warning) == 2


def test_large_pulse_gan_estimate_uses_hr_patch_and_dunet_width():
    config = {
        "scale": 2,
        "network_g": {"type": "pulse"},
        "network_d": {"type": "dunet", "num_feat": 64},
        "datasets": {"train": {"batch_size_per_gpu": 8, "lq_size": 192}},
        "train": {"losses": [{"type": "perceptualloss"}, {"type": "ganloss"}]},
        "high_order_degradation": True,
    }
    full = estimate_training_time(gpu_name="GTX 1080 Ti", **run_params_from_config(config))
    config["network_d"]["num_feat"] = 16
    narrow = estimate_training_time(gpu_name="GTX 1080 Ti", **run_params_from_config(config))
    assert narrow["vram_gb"] < 11 < full["vram_gb"]
    assert full["itps"] < narrow["itps"]


@pytest.mark.parametrize("engine, extension", [("TraiNNer-Redux", ".yml"), ("NeoSR", ".toml")])
def test_pipeline_estimate_follows_saved_phase_two(app, monkeypatch, test_root, engine, extension):
    from src.core import compute_estimator

    monkeypatch.setattr(compute_estimator, "detect_gpu_info", lambda: {"name": "GTX 1080 Ti", "vram_gb": 4.0})
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(test_root))
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", lambda folder: None)
    tab = ConfigTab(_Mem())
    tab.engine_combo.setCurrentText(engine)
    tab.fields["name"].setText("pipeline_test")
    tab.fields["batch_size"].set_value(16)
    tab.fields["patch_size"].set_value(192)
    tab.fields["scale"].setCurrentText("2")
    tab._show("pipeline")
    tab._do_vram()
    warning = tr("Phase 2 (GAN) au-dessus", "Phase 2 (GAN) exceeds")
    assert "Batch 16" in tab._pipe_vram.text()
    assert warning in tab.lbl_config_alerts.text()

    tab._pipe["gan_batch"].setText("1")
    tab._pipe["gan_patch"].setText("64")
    tab._do_vram()
    tab._gen_pipeline()
    params = run_params_from_config(_load_any_config(test_root / f"pipeline_test_GAN{extension}"))
    assert (params["batch_size"], params["patch_size"]) == (1, 64)
    assert params["discs"] and params["gan_start_iter"] == 0
    expected = estimate_training_time(**params)["vram_gb"]
    assert f"{expected:.2f}" in tab._pipe_vram.text()
    assert warning not in tab.lbl_config_alerts.text()
    tab.close()
