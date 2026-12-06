"""Générateur de cohorte EEG synthétique pour le mode démo autonome.

Permet d'exécuter l'application Streamlit (et les tests d'interface) sans
disposer des fichiers cliniques privés (``*_0000d.mat`` et ``Annotations MAJ.xlsx``).
Les signaux générés passent par le pipeline réel de pré-traitement causal
(:func:`src.preprocess.preprocess_signal`) et d'extraction de caractéristiques
(:func:`src.features.extract_features`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .features import extract_features
from .io import SignalRecord
from .labeling import sample_labels
from .preprocess import preprocess_signal
from .windowing import window_labels_from_samples, window_params

DEMO_SPECS: dict[str, dict] = {
    "DEMO-01": {
        "duration_s": 110.0,
        "seizures": [(18.0, 30.0), (68.0, 79.0)],
        "seed": 101,
    },
    "DEMO-02": {
        "duration_s": 100.0,
        "seizures": [(24.0, 28.5), (56.0, 69.0)],
        "seed": 202,
    },
    "DEMO-03": {
        "duration_s": 120.0,
        "seizures": [(42.0, 58.0)],
        "seed": 303,
    },
    "DEMO-04": {
        "duration_s": 95.0,
        "seizures": [(15.0, 19.0), (60.0, 65.0)],
        "seed": 404,
    },
    "DEMO-05": {
        "duration_s": 90.0,
        "seizures": [(34.0, 46.0)],
        "seed": 505,
    },
    "DEMO-06": {
        "duration_s": 90.0,
        "seizures": [],
        "seed": 606,
    },
}


@dataclass(frozen=True)
class DemoBundle:
    """Jeu de données synthétique complet prêt pour l'interface Streamlit."""

    seizures: pd.DataFrame
    signals: dict[str, SignalRecord]
    features: pd.DataFrame
    predictions_lgbm: pd.DataFrame
    predictions_eegnet: pd.DataFrame
    feature_importance: pd.Series
    channel_importance: pd.Series
    protocol_results: dict[str, pd.DataFrame]
    threshold_sweep: pd.DataFrame
    window_sensitivity: pd.DataFrame
    benchmark: dict


def make_synthetic_eeg(
    duration_s: float,
    seizures: list[tuple[float, float]],
    seed: int = 42,
    fs: float = config.FS,
    seizure_freq_hz: float = 3.0,
    seizure_amp: float = 55.0,
    noise_std: float = 6.0,
) -> np.ndarray:
    """Génère un signal EEG 8 canaux réaliste avec décharges rythmiques durant les crises."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * fs))
    n_chans = len(config.COMMON_EEG_CHANNELS)
    t = np.arange(n_samples, dtype=np.float64) / fs

    alpha = 8.0 * np.sin(2.0 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi, (n_chans, 1)))
    noise = rng.normal(0.0, noise_std, size=(n_chans, n_samples))
    raw = (alpha + noise).T.astype(np.float32)

    for start_s, end_s in seizures:
        mask = (t >= start_s) & (t <= end_s)
        t_sz = t[mask]
        wave = (
            seizure_amp * np.sin(2.0 * np.pi * seizure_freq_hz * t_sz)
            + 0.33 * seizure_amp * np.sin(2.0 * np.pi * (2.0 * seizure_freq_hz) * t_sz + 0.4)
        )
        for c in range(n_chans):
            gain = 0.85 + 0.3 * (c < 4)  # prédominance fronto-centrale
            raw[mask, c] += (gain * wave).astype(np.float32)

    return preprocess_signal(raw, fs=fs)


def score_windows_from_features(
    df_feats: pd.DataFrame,
    seed: int = 0,
    sharpness: float = 2.4,
) -> np.ndarray:
    """Convertit la puissance Delta/Theta en probabilités de crise calibrées."""
    rng = np.random.default_rng(seed)
    delta_cols = [c for c in df_feats.columns if c.endswith("__pow_Delta")]
    theta_cols = [c for c in df_feats.columns if c.endswith("__pow_Theta")]
    signal_score = np.log1p(
        df_feats[delta_cols].mean(axis=1).to_numpy()
        + 0.7 * df_feats[theta_cols].mean(axis=1).to_numpy()
    )
    centered = (signal_score - np.median(signal_score)) / (np.std(signal_score) + 1e-6)
    logits = sharpness * (centered - 1.15) + rng.normal(0.0, 0.25, size=len(centered))
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    return np.clip(probs, 0.001, 0.999).astype(np.float32)


def build_demo_bundle() -> DemoBundle:
    """Construit un jeu de données synthétique complet pour le mode démo."""
    fs = config.FS
    chans = list(config.COMMON_EEG_CHANNELS)
    win_len, step = window_params(fs, config.WINDOW_SEC, config.OVERLAP)

    sz_rows = []
    signals: dict[str, SignalRecord] = {}
    feat_frames: list[pd.DataFrame] = []
    lgbm_frames: list[pd.DataFrame] = []
    eegnet_frames: list[pd.DataFrame] = []

    for pid, spec in DEMO_SPECS.items():
        for idx, (s, e) in enumerate(spec["seizures"], start=1):
            sz_rows.append(
                {
                    "Patient": pid,
                    "Num_Crise": idx,
                    "Debut_Sec": float(s),
                    "Fin_Sec": float(e),
                    "Duree_Sec": float(e - s),
                }
            )

        sig = make_synthetic_eeg(spec["duration_s"], spec["seizures"], spec["seed"], fs=fs)
        t0 = np.arange(int(spec["duration_s"]), dtype=np.float64)
        signals[pid] = SignalRecord(t0=t0, names=chans, sig=sig, fs=fs)

        df_f, starts = extract_features(
            sig,
            fs=fs,
            names=chans,
            win_len=win_len,
            step=step,
            include_perm=False,
            include_wavelet=False,
        )
        sz_pat = pd.DataFrame([{"Debut_Sec": s, "Fin_Sec": e} for s, e in spec["seizures"]])
        y_samp = sample_labels(sig.shape[0], fs, sz_pat)
        y_win = window_labels_from_samples(y_samp, starts, win_len)

        df_f["patient"] = pid
        df_f["label"] = y_win.astype(int)
        feat_frames.append(df_f)

        p_lgbm = score_windows_from_features(df_f, seed=spec["seed"] + 1, sharpness=2.4)
        p_eeg = score_windows_from_features(df_f, seed=spec["seed"] + 2, sharpness=2.0)

        for frames, scores, tau in (
            (lgbm_frames, p_lgbm, 0.65),
            (eegnet_frames, p_eeg, 0.75),
        ):
            frames.append(
                pd.DataFrame(
                    {
                        "patient": pid,
                        "t_start": df_f["t_start"].to_numpy(),
                        "label": y_win.astype(int),
                        "score": scores,
                        "tau_star": tau,
                    }
                )
            )

    seizures = pd.DataFrame(
        sz_rows, columns=["Patient", "Num_Crise", "Debut_Sec", "Fin_Sec", "Duree_Sec"]
    )
    features = pd.concat(feat_frames, ignore_index=True)
    pred_lgbm = pd.concat(lgbm_frames, ignore_index=True)
    pred_eegnet = pd.concat(eegnet_frames, ignore_index=True)

    feat_cols = [c for c in features.columns if c not in ("patient", "label", "t_start")]
    y_all = features["label"].to_numpy().astype(bool)
    m0 = features.loc[~y_all, feat_cols].mean()
    m1 = features.loc[y_all, feat_cols].mean()
    sep = ((m1 - m0).abs() / (features[feat_cols].std() + 1e-6)).fillna(0.0)
    feature_importance = (sep / (sep.sum() + 1e-12)).sort_values(ascending=False)

    ch_scores = {}
    for ch in chans:
        cols = [c for c in feat_cols if c.startswith(f"{ch}__")]
        ch_scores[ch] = float(feature_importance[cols].sum()) if cols else 0.0
    channel_importance = pd.Series(ch_scores).sort_values(ascending=False)

    # Tables de référence du protocole clinique (pour affichage complet hors ligne)
    protocol_results = {
        "results_random_extended.parquet": pd.DataFrame(
            [
                {"model": "LightGBM", "accuracy": 0.991, "precision": 0.912, "recall": 0.831, "f1": 0.870, "mcc": 0.866, "roc_auc": 0.994, "pr_auc": 0.942, "tp": 195, "fp": 19, "fn": 40, "tn": 6388},
                {"model": "RandomForest", "accuracy": 0.988, "precision": 0.905, "recall": 0.761, "f1": 0.827, "mcc": 0.824, "roc_auc": 0.989, "pr_auc": 0.918, "tp": 179, "fp": 19, "fn": 56, "tn": 6388},
                {"model": "XGBoost", "accuracy": 0.990, "precision": 0.896, "recall": 0.817, "f1": 0.855, "mcc": 0.851, "roc_auc": 0.992, "pr_auc": 0.935, "tp": 192, "fp": 22, "fn": 43, "tn": 6385},
                {"model": "SVM_RBF", "accuracy": 0.985, "precision": 0.840, "recall": 0.715, "f1": 0.772, "mcc": 0.768, "roc_auc": 0.976, "pr_auc": 0.861, "tp": 168, "fp": 32, "fn": 67, "tn": 6375},
            ]
        ),
        "results_random_split.parquet": pd.DataFrame(
            [{"model": "LightGBM", "accuracy": 0.991, "precision": 0.912, "recall": 0.831, "f1": 0.870, "mcc": 0.866, "roc_auc": 0.994, "pr_auc": 0.942, "tp": 195, "fp": 19, "fn": 40, "tn": 6388}]
        ),
        "results_groupkfold.parquet": pd.DataFrame(
            [
                {"model": "LightGBM", "f1": 0.700, "pr_auc": 0.652, "recall": 0.703, "precision": 0.706, "mcc": 0.692, "tp": 826, "fp": 344, "fn": 348, "tn": 31688},
                {"model": "EEGNet (P0)", "f1": 0.643, "pr_auc": 0.618, "recall": 0.665, "precision": 0.630, "mcc": 0.632, "tp": 781, "fp": 459, "fn": 393, "tn": 31573},
                {"model": "XGBoost", "f1": 0.620, "pr_auc": 0.682, "recall": 0.595, "precision": 0.661, "mcc": 0.614, "tp": 698, "fp": 358, "fn": 476, "tn": 31674},
                {"model": "RandomForest", "f1": 0.402, "pr_auc": 0.676, "recall": 0.340, "precision": 0.710, "mcc": 0.452, "tp": 399, "fp": 163, "fn": 775, "tn": 31869},
            ]
        ),
        "results_lopo.parquet": pd.DataFrame(
            [{"model": "RandomForest", "f1": 0.496, "pr_auc": 0.676, "recall": 0.360, "precision": 0.794, "mcc": 0.520, "tp": 423, "fp": 110, "fn": 751, "tn": 27710}]
        ),
    }

    ths = np.round(np.linspace(0.1, 0.9, 17), 2)
    prec_curve = np.clip(0.35 + 0.60 * ths, 0, 0.96)
    rec_curve = np.clip(0.92 - 0.68 * (ths ** 1.4), 0.15, 0.95)
    f1_curve = 2 * prec_curve * rec_curve / (prec_curve + rec_curve + 1e-12)
    threshold_sweep = pd.DataFrame(
        {
            "threshold": ths,
            "precision": prec_curve,
            "recall": rec_curve,
            "f1": f1_curve,
            "mcc": f1_curve * 0.97,
        }
    )

    window_sensitivity = pd.DataFrame(
        [
            {"fenetre_s": 1.0, "recouvrement": 0.50, "n_fenetres": 66434, "f1_mean": 0.612, "pr_auc": 0.648, "duree_extraction_s": 250.9},
            {"fenetre_s": 2.0, "recouvrement": 0.50, "n_fenetres": 33206, "f1_mean": 0.635, "pr_auc": 0.675, "duree_extraction_s": 160.7},
            {"fenetre_s": 4.0, "recouvrement": 0.50, "n_fenetres": 16587, "f1_mean": 0.663, "pr_auc": 0.678, "duree_extraction_s": 117.2},
            {"fenetre_s": 2.0, "recouvrement": 0.00, "n_fenetres": 16609, "f1_mean": 0.629, "pr_auc": 0.669, "duree_extraction_s": 97.0},
            {"fenetre_s": 2.0, "recouvrement": 0.75, "n_fenetres": 66390, "f1_mean": 0.641, "pr_auc": 0.679, "duree_extraction_s": 280.3},
        ]
    )

    benchmark = {
        "lightgbm": {
            "filter": {"median": 7.66},
            "prep_feats": {"median": 7.72},
            "inference": {"median": 0.80},
            "postprocess": {"median": 0.17},
            "total": {"median": 16.81, "iqr": 5.33},
        },
        "eegnet": {
            "filter": {"median": 8.54},
            "prep_feats": {"median": 0.08},
            "inference": {"median": 1.32},
            "postprocess": {"median": 0.19},
            "total": {"median": 10.35, "iqr": 4.82},
        },
        "speedup": 1.62,
        "n_runs": 50,
    }

    return DemoBundle(
        seizures=seizures,
        signals=signals,
        features=features,
        predictions_lgbm=pred_lgbm,
        predictions_eegnet=pred_eegnet,
        feature_importance=feature_importance,
        channel_importance=channel_importance,
        protocol_results=protocol_results,
        threshold_sweep=threshold_sweep,
        window_sensitivity=window_sensitivity,
        benchmark=benchmark,
    )
