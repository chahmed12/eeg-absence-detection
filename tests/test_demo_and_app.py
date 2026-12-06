"""Tests du mode démo autonome, de l'application Streamlit et de run_pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import run_pipeline
from src import config
from src.demo import DEMO_SPECS, build_demo_bundle

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_build_demo_bundle():
    bundle = build_demo_bundle()

    assert set(bundle.signals.keys()) == set(DEMO_SPECS.keys())
    expected_seizures = sum(len(spec["seizures"]) for spec in DEMO_SPECS.values())
    assert len(bundle.seizures) == expected_seizures
    assert not bundle.features.empty
    assert len(bundle.predictions_lgbm) == len(bundle.features)
    assert len(bundle.predictions_eegnet) == len(bundle.features)

    for rec in bundle.signals.values():
        assert rec.fs == config.FS
        assert rec.names == list(config.COMMON_EEG_CHANNELS)
        assert rec.sig.shape[1] == len(config.COMMON_EEG_CHANNELS)

    assert set(bundle.channel_importance.index) == set(config.COMMON_EEG_CHANNELS)
    assert isinstance(bundle.protocol_results["results_groupkfold.parquet"], pd.DataFrame)


def test_streamlit_app_boots_in_demo_mode(monkeypatch, tmp_path):
    """Vérifie que l'app Streamlit démarre sans données cliniques locales."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "missing_data")
    monkeypatch.setattr(config, "ANNOTATIONS_FILE", tmp_path / "missing_data" / "Annotations MAJ.xlsx")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "missing_cache")
    monkeypatch.setattr(config, "FEATURES_PARQUET", tmp_path / "missing_cache" / "features.parquet")
    monkeypatch.setattr(config, "PREDICTIONS_PARQUET", tmp_path / "missing_cache" / "predictions.parquet")

    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 9
    assert any("Mode Démo Autonome" in info.value for info in at.info)


def test_run_pipeline_dry_run():
    ns = run_pipeline.parse_args(["--stage", "p0", "--dry-run"])
    assert ns.stage == "p0"
    assert ns.dry_run is True
    assert run_pipeline.run_steps(stage="p0", dry_run=True) == 0
    assert run_pipeline.run_steps(stage="verify", start_from="benchmark", dry_run=True) == 0
    with pytest.raises(ValueError, match="introuvable"):
        run_pipeline.run_steps(stage="p0", start_from="unknown_step", dry_run=True)
