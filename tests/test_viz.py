"""Tests unitaires pour le module de visualisation (src/viz.py)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import viz
from tests.conftest import CHAN_NAMES, FS, make_seizures_df, make_sine_signal


@pytest.fixture
def long_signal():
    """Signal synthétique de 10 s à 256 Hz sur 3 canaux."""
    n = int(10.0 * FS)
    sig = make_sine_signal(freq=3.0, n=n, fs=FS, n_chans=3, seed=7)
    t = np.arange(n) / FS
    sz = pd.DataFrame([{"Patient": "P00", "Debut_Sec": 3.0, "Fin_Sec": 6.0, "Duree_Sec": 3.0}])
    return t, sig, sz


def test_report_style_and_save_fig(tmp_path, monkeypatch):
    monkeypatch.setattr(viz.config, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(viz.config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(viz.config, "REPORT_DIR", tmp_path)
    viz.set_report_style(fig_width=6.0, height_max=5.0)
    try:
        assert viz._fw(10.0) == 6.0
        assert viz._fh(8.0) == 5.0
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        out = viz.save_fig(fig, "unit_test_fig", dpi=80, ext="png")
        assert out.exists()
        plt.close(fig)
    finally:
        viz._REPORT.update(on=False, w=6.2, hmax=5.8)


def test_signal_plots(long_signal):
    t, sig, sz = long_signal
    figs = [
        viz.plot_multichannel_stack(t, sig, CHAN_NAMES, seizures=sz, fs=FS, t_min=1.0, t_max=8.0),
        viz.plot_signal_overview(t, sig, CHAN_NAMES, channel=CHAN_NAMES[0], seizures=sz, fs=FS),
        viz.plot_channel_heatmap(sig, CHAN_NAMES, fs=FS, seizures=sz, normalize="zscore"),
        viz.plot_channel_heatmap(sig, CHAN_NAMES, fs=FS, seizures=sz, normalize="none"),
        viz.plot_spectrogram(sig, CHAN_NAMES, channel=CHAN_NAMES[0], fs=FS, seizures=sz, whiten=True),
        viz.plot_seizure_spectrogram(sig, CHAN_NAMES, channel=CHAN_NAMES[0], fs=FS, seizures=sz),
        viz.plot_band_power_heatmap(sig, CHAN_NAMES, fs=FS, seizures=sz),
    ]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_cohort_and_evaluation_plots(long_signal):
    t, sig, _ = long_signal
    seizures = make_seizures_df(["P00", "P01", "P02"])
    # Ajoute une 2e crise pour tester inter_crisis_intervals
    seizures = pd.concat(
        [
            seizures,
            pd.DataFrame([{"Patient": "P00", "Debut_Sec": 30.0, "Fin_Sec": 38.0, "Duree_Sec": 8.0}]),
        ],
        ignore_index=True,
    )
    intervals = viz.inter_crisis_intervals(seizures)
    assert len(intervals) == 1
    assert intervals[0] == pytest.approx(10.0)

    figs = [
        viz.plot_cohort_timeline({"P00": 60.0, "P01": 80.0, "P02": 120.0}, seizures),
        viz.plot_duration_violin(seizures),
        viz.plot_interval_hist(intervals),
        viz.plot_detection(t, sig, CHAN_NAMES, CHAN_NAMES[0], [(3.0, 6.0)], [(3.5, 6.0)]),
        viz.plot_probability(np.arange(10.0), np.linspace(0.1, 0.9, 10), threshold=0.5, true_events=[(3.0, 6.0)]),
        viz.plot_top_features(pd.Series({"f1": 0.4, "f2": 0.3, "f3": 0.2}), top_n=3),
        viz.plot_band_importance({"Delta": 0.5, "Theta": 0.3, "Alpha": 0.15, "Beta": 0.05}),
    ]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_topomap_fallback_without_mne(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "mne", None)
    ch_imp = {
        "EEGFp1": 0.9,
        "EEGFp2": 0.85,
        "EEGC3": 0.6,
        "EEGC4": 0.55,
        "EEGT3": 0.4,
        "EEGT4": 0.35,
        "EEGO1": 0.2,
        "EEGO2": 0.15,
    }
    fig = viz.plot_channel_topomap(ch_imp)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
