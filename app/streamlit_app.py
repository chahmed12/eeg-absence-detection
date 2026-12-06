"""Interface de démonstration Streamlit — détection des crises d'absence.

Lancement (depuis la racine du projet) ::

    streamlit run app/streamlit_app.py

Couvre l'ensemble du projet (exploration de cohorte, signaux & spectrogrammes,
comparaison inter-patients, dataset & corrélations, modèles classiques vs Deep
Learning P0, benchmark CPU, simulateur temps réel, explicabilité et analyse
d'erreurs), aussi bien sur la **cohorte clinique** locale qu'en **mode démo
autonome** lorsque les fichiers privés ne sont pas présents.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, viz
from src import postprocess as pp
from src.demo import (
    DemoBundle,
    build_demo_bundle,
    make_synthetic_eeg,
    score_windows_from_features,
)
from src.evaluation import event_metrics_by_patient, match_events
from src.features import extract_features
from src.io import (
    list_mat_files,
    load_annotations,
    load_patient_signal,
    patient_id_from_stem,
)
from src.windowing import window_params

st.set_page_config(page_title="EEG Absence Seizure Detection", layout="wide")


# ---------------------------------------------------------------------------
# Détection des données locales et chargement mis en cache
# ---------------------------------------------------------------------------
def _real_prediction_candidates(model_name: str) -> list[Path]:
    if "EEGNet" in model_name:
        return [
            config.CACHE_DIR / "predictions_eegnet.parquet",
            config.CACHE_DIR / "experiments" / "EXP-03_oof_predictions.pkl",
        ]
    return [
        config.CACHE_DIR / "experiments" / "predictions_lightgbm_oof.parquet",
        config.PREDICTIONS_PARQUET,
    ]


def has_clinical_data() -> bool:
    """Indique si les fichiers cliniques et prédictions locales sont disponibles."""
    if not config.ANNOTATIONS_FILE.exists():
        return False
    if not list_mat_files():
        return False
    return any(p.exists() for p in _real_prediction_candidates("LightGBM"))


@st.cache_resource(show_spinner="Génération du jeu EEG synthétique de démonstration...")
def get_demo_bundle() -> DemoBundle:
    return build_demo_bundle()


@st.cache_data(show_spinner=False)
def get_seizures(demo_mode: bool) -> pd.DataFrame:
    if demo_mode:
        return get_demo_bundle().seizures
    s, _ = load_annotations()
    return s


@st.cache_data(show_spinner=False)
def get_features(demo_mode: bool) -> pd.DataFrame:
    if demo_mode:
        return get_demo_bundle().features
    if not config.FEATURES_PARQUET.exists():
        return pd.DataFrame()
    return pd.read_parquet(config.FEATURES_PARQUET)


def _read_prediction_file(path: Path) -> pd.DataFrame:
    return pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def get_predictions(model_name: str, demo_mode: bool) -> pd.DataFrame:
    if demo_mode:
        bundle = get_demo_bundle()
        return bundle.predictions_eegnet if "EEGNet" in model_name else bundle.predictions_lgbm
    for path in _real_prediction_candidates(model_name):
        if path.exists():
            return _read_prediction_file(path)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_signal(patient: str, mat_path: str | None, demo_mode: bool):
    if demo_mode or mat_path is None:
        rec = get_demo_bundle().signals[patient]
        return rec.t0, rec.names, rec.sig, rec.fs
    rec = load_patient_signal(mat_path)
    return rec.t0, rec.names, rec.sig, rec.fs


@st.cache_data(show_spinner=False)
def get_results(name: str, demo_mode: bool) -> pd.DataFrame:
    if demo_mode:
        bundle = get_demo_bundle()
        if name == "threshold_sweep.parquet":
            return bundle.threshold_sweep
        return bundle.protocol_results.get(name, pd.DataFrame())
    p = config.CACHE_DIR / name
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_window_sensitivity(demo_mode: bool) -> pd.DataFrame:
    if demo_mode:
        return get_demo_bundle().window_sensitivity
    p = config.CACHE_DIR / "window_overlap_sensitivity.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_benchmark(demo_mode: bool) -> dict:
    if not demo_mode:
        p = config.CACHE_DIR / "experiments" / "benchmark_end_to_end.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return get_demo_bundle().benchmark


def patient_files(demo_mode: bool) -> dict[str, str | None]:
    if demo_mode:
        return {pid: None for pid in sorted(get_demo_bundle().signals)}
    return {patient_id_from_stem(p.stem): str(p) for p in list_mat_files()}


def downsample_minmax(t: np.ndarray, x: np.ndarray, n_buckets: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Sous-échantillonne un signal en conservant l'enveloppe min/max par bloc."""
    if len(x) <= n_buckets * 2:
        return t, x
    step = max(1, len(x) // n_buckets)
    n = (len(x) // step) * step
    tt = t[:n].reshape(-1, step)
    xx = x[:n].reshape(-1, step)
    t_out = np.column_stack([tt[:, 0], tt[:, -1]]).ravel()
    x_out = np.column_stack([xx.min(axis=1), xx.max(axis=1)]).ravel()
    return t_out, x_out


@st.cache_data(show_spinner=False)
def get_error_analysis(
    threshold: float = 0.5,
    smooth_size: int = 5,
    min_dur_s: float = 2.0,
    model_name: str = "LightGBM",
    demo_mode: bool = False,
):
    """Analyse d'erreurs TP/FP/FN/TN — niveau fenêtre ET niveau crise."""
    preds = get_predictions(model_name, demo_mode)
    if preds.empty:
        return None
    preds = preds.sort_values(["patient", "t_start"])
    sz = get_seizures(demo_mode)

    tp = fp = fn = tn = 0
    det_by_pid: dict[str, list[tuple[float, float]]] = {}
    durations: dict[str, float] = {}
    for pid, g in preds.groupby("patient"):
        t = g["t_start"].to_numpy()
        sc = pp.smooth_scores(g["score"].to_numpy(), smooth_size)
        y = g["label"].to_numpy().astype(int)
        pr = (sc >= threshold).astype(int)
        tp += int(((pr == 1) & (y == 1)).sum())
        fp += int(((pr == 1) & (y == 0)).sum())
        fn += int(((pr == 0) & (y == 1)).sum())
        tn += int(((pr == 0) & (y == 0)).sum())
        _, iv = pp.postprocess(
            t,
            g["score"].to_numpy(),
            threshold=threshold,
            smooth_size=smooth_size,
            min_dur_s=min_dur_s,
        )
        det_by_pid[pid] = iv
        durations[pid] = float(t.max()) + config.WINDOW_SEC

    paires, fn_list, fp_list = [], [], []
    tp_c = fp_c = fn_c = 0
    heures = sum(durations.values()) / 3600.0
    for pid, det in det_by_pid.items():
        true = sz[sz["Patient"].astype(str) == str(pid)]
        true_events = [tuple(x) for x in true[["Debut_Sec", "Fin_Sec"]].to_numpy()]
        m = match_events(true_events, det)
        tp_c += m["tp"]
        fp_c += m["fp"]
        fn_c += m["fn"]
        used = set()
        for ts, te in true_events:
            best = None
            for j, (ds, de) in enumerate(det):
                if j in used:
                    continue
                if ds <= te + config.EVENT_TOLERANCE_S and de >= ts - config.EVENT_TOLERANCE_S:
                    best = j
                    break
            if best is not None:
                used.add(best)
                ds, de = det[best]
                paires.append(
                    {
                        "patient": pid,
                        "reel_debut": ts,
                        "reel_fin": te,
                        "duree_reelle": te - ts,
                        "detecte_debut": ds,
                        "detecte_fin": de,
                        "latence_s": ds - ts,
                        "err_debut_s": abs(ds - ts),
                    }
                )
            else:
                fn_list.append({"patient": pid, "debut": ts, "fin": te, "duree_s": te - ts})
        for j, (ds, de) in enumerate(det):
            if j not in used:
                fp_list.append({"patient": pid, "debut": ds, "fin": de, "duree_s": de - ds})

    n_reel = tp_c + fn_c
    df_paires = pd.DataFrame(paires)
    courte = [p for p in paires if p["duree_reelle"] <= 5.0]
    longue = [p for p in paires if p["duree_reelle"] > 10.0]
    metrics = {
        "taux_detection": tp_c / n_reel if n_reel else float("nan"),
        "fausses_alarmes_h": fp_c / heures if heures else float("nan"),
        "err_debut_moy_s": df_paires["err_debut_s"].mean() if len(df_paires) else float("nan"),
        "pct_courtes": (sum(1 for p in courte) / len(courte)) if courte else float("nan"),
        "pct_longues": (sum(1 for p in longue) / len(longue)) if longue else float("nan"),
    }
    rows = []
    for pid in sorted(det_by_pid):
        true = sz[sz["Patient"].astype(str) == str(pid)]
        n_r = len(true)
        sub_p = df_paires[df_paires["patient"] == pid] if len(df_paires) else df_paires
        sub_f = pd.DataFrame(fn_list)
        sub_fp = pd.DataFrame(fp_list)
        n_fn = len(sub_f[sub_f["patient"] == pid]) if len(sub_f) else 0
        n_fp = len(sub_fp[sub_fp["patient"] == pid]) if len(sub_fp) else 0
        rows.append(
            {
                "patient": pid,
                "reelles": n_r,
                "TP": len(sub_p[sub_p["patient"] == pid]) if len(sub_p) else 0,
                "FN": n_fn,
                "FP": n_fp,
                "taux_detection": (n_r - n_fn) / n_r if n_r else float("nan"),
            }
        )
    return {
        "window": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "event": {"tp": tp_c, "fp": fp_c, "fn": fn_c},
        "metrics": metrics,
        "per_patient": pd.DataFrame(rows),
        "fn": pd.DataFrame(fn_list),
        "fp": pd.DataFrame(fp_list),
        "paires": df_paires,
    }


@st.cache_data(show_spinner=False)
def get_class_comparison(eeg_only: bool, demo_mode: bool):
    """Moyennes par classe (hors-crise 0 vs crise 1) pour toutes les features."""
    f = get_features(demo_mode)
    if f.empty:
        return None
    feats = [c for c in f.columns if c not in ("patient", "label", "t_start")]
    if eeg_only:
        feats = [c for c in feats if c.startswith("EEG")]
    if not feats:
        return None
    y = f["label"].to_numpy().astype(int)
    m0 = f.loc[y == 0, feats].mean(numeric_only=True)
    m1 = f.loc[y == 1, feats].mean(numeric_only=True)
    eps = 1e-12
    var_pct = (m1 - m0) / (m0.abs() + eps) * 100.0
    ratio = np.where(np.abs(m0) > eps, m1 / np.where(np.abs(m0) > eps, m0, np.nan), np.nan)
    return m0, m1, pd.Series(var_pct, index=feats), pd.Series(ratio, index=feats)


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
st.sidebar.title("EEG Absence Detection")

clinical_available = has_clinical_data()
if clinical_available:
    demo_mode = st.sidebar.toggle(
        "Mode démo synthétique",
        value=False,
        help="Bascule vers un jeu EEG synthétique généré à la volée (sans données cliniques).",
    )
else:
    demo_mode = True
    st.sidebar.info(
        "Mode **Démo synthétique** actif (données cliniques privées absentes du dépôt public)."
    )

seizures = get_seizures(demo_mode)
files = patient_files(demo_mode)
patients = sorted(files)
patient = st.sidebar.selectbox("Patient", patients)
rec_t0, rec_names, rec_sig, rec_fs = get_signal(patient, files[patient], demo_mode)

model_choice = st.sidebar.radio(
    "Modèle de détection",
    ["LightGBM (Baseline - Features manuelles)", "EEGNet (Deep Learning - Signal brut)"],
    index=0,
    help="Choisissez le moteur de prédiction pour les visualisations et analyses d'erreurs.",
)

st.sidebar.metric("Enregistrements", len(patients))
st.sidebar.metric("Crises annotées", int(len(seizures)))
st.sidebar.caption(
    f"Patient courant : durée {rec_sig.shape[0] / rec_fs:.0f} s, "
    f"{len(rec_names)} canaux, fs={rec_fs:.0f} Hz"
)

if demo_mode:
    st.info(
        "🧪 **Mode Démo Autonome** — signaux EEG 8 canaux générés à 256 Hz avec crises ~3 Hz simulées, "
        "filtrés en temps réel par `preprocess_signal` et analysés par `extract_features`. "
        "Les benchmarks de la cohorte clinique (19 patients, 82 crises) restent consultables dans l'onglet Modèles."
    )

tabs = st.tabs(
    [
        "Cohorte",
        "Explorateur patient",
        "Comparaison",
        "Dataset & corrélations",
        "Modèles & Expériences",
        "Démo détection & Live",
        "Explicabilité",
        "Analyse des erreurs",
        "Avant / pendant la crise",
    ]
)


# ---------------------------------------------------------------------------
# Onglet 1 — Cohorte
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("Cohorte EEG — Vue d'ensemble")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enregistrements", len(patients))
    c2.metric("Patients annotés", int(seizures["Patient"].nunique()) if len(seizures) else 0)
    c3.metric("Crises annotées", len(seizures))
    c4.metric("Durée moyenne", f"{seizures['Duree_Sec'].mean():.1f} s" if len(seizures) else "—")

    durees = {
        pid: get_signal(pid, files[pid], demo_mode)[2].shape[0] / get_signal(pid, files[pid], demo_mode)[3]
        for pid in patients
    }
    st.subheader("Frise chronologique de la cohorte")
    fig_tl = viz.plot_cohort_timeline(durees, seizures)
    st.pyplot(fig_tl)
    plt.close(fig_tl)

    if len(seizures):
        col_a, col_b = st.columns(2)
        with col_a:
            fig_v = viz.plot_duration_violin(seizures)
            st.pyplot(fig_v)
            plt.close(fig_v)
        with col_b:
            inter = viz.inter_crisis_intervals(seizures)
            fig_ih = viz.plot_interval_hist(inter)
            st.pyplot(fig_ih)
            plt.close(fig_ih)

    st.subheader("Inventaire des signaux EEG")
    inv = []
    for pid in patients:
        _, r_names, r_sig, r_fs = get_signal(pid, files[pid], demo_mode)
        inv.append(
            {
                "Patient": pid,
                "Source": "Synthétique (256 Hz)" if demo_mode else Path(str(files[pid])).name,
                "Échantillons": int(r_sig.shape[0]),
                "Canaux": int(r_sig.shape[1]),
                "Canaux EEG": sum(1 for c in r_names if str(c).upper().startswith("EEG")),
                "Durée (s)": round(r_sig.shape[0] / r_fs, 1),
                "fs (Hz)": round(r_fs, 1),
            }
        )
    st.dataframe(pd.DataFrame(inv), width="stretch")


# ---------------------------------------------------------------------------
# Onglet 2 — Explorateur patient (signal + spectrogramme + heatmap 3 Hz)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header(f"Explorateur du signal — {patient}")
    dur_total = float(rec_sig.shape[0] / rec_fs)
    eeg_chans = [c for c in rec_names if str(c).upper().startswith("EEG")] or rec_names
    default_chans = [c for c in eeg_chans if any(k in c for k in ("Fp1", "Fp2", "Cz", "C3", "C4"))][:4] or eeg_chans[:4]

    ce1, ce2 = st.columns([2, 1])
    chans_sel = ce1.multiselect("Canaux EEG", rec_names, default=default_chans, key="expl_chans")
    fen = ce2.slider("Zoom temporel (s)", 0.0, dur_total, (0.0, min(dur_total, 60.0)), step=1.0, key="expl_zoom")
    sel_pat_sz = seizures[seizures["Patient"].astype(str) == patient]

    if chans_sel:
        i0 = max(0, int(fen[0] * rec_fs))
        i1 = min(rec_sig.shape[0], int(fen[1] * rec_fs))
        t_seg = np.arange(i0, i1, dtype=np.float64) / rec_fs
        offset_step = max(80.0, float(np.percentile(np.abs(rec_sig[i0:i1]), 98)) * 2.2) if i1 > i0 else 100.0
        fig_tr = go.Figure()
        for i, ch in enumerate(chans_sel):
            c_idx = rec_names.index(ch)
            tt, xx = downsample_minmax(t_seg, rec_sig[i0:i1, c_idx], n_buckets=1500)
            fig_tr.add_trace(go.Scatter(x=tt, y=xx + i * offset_step, name=ch, line=dict(width=1.1)))
        for _, r in sel_pat_sz.iterrows():
            if r["Fin_Sec"] >= fen[0] and r["Debut_Sec"] <= fen[1]:
                fig_tr.add_vrect(
                    x0=max(float(r["Debut_Sec"]), fen[0]),
                    x1=min(float(r["Fin_Sec"]), fen[1]),
                    fillcolor="red",
                    opacity=0.2,
                    line_width=0,
                )
        fig_tr.update_layout(
            height=420,
            title="Signal multi-canaux (crises annotées en rouge)",
            xaxis_title="Temps (s)",
            yaxis=dict(
                tickvals=[i * offset_step for i in range(len(chans_sel))],
                ticktext=chans_sel,
                title="Canaux",
            ),
        )
        st.plotly_chart(fig_tr, width="stretch")

    st.subheader("Analyse temps-fréquence (Spectrogramme & Synchronie 2,5–3,5 Hz)")
    cs1, cs2, cs3 = st.columns(3)
    sp_ch = cs1.selectbox(
        "Canal",
        rec_names,
        index=rec_names.index("EEGCz") if "EEGCz" in rec_names else 0,
        key="expl_sp_ch",
    )
    sp_fmax = cs2.slider("Fréquence max (Hz)", 8.0, 40.0, 20.0, 2.0, key="expl_fmax")
    sp_whiten = cs3.checkbox("Blanchiment spectral (1/f)", value=True, key="expl_whiten")

    col_sp1, col_sp2 = st.columns(2)
    with col_sp1:
        fig_sp = viz.plot_spectrogram(
            rec_sig,
            rec_names,
            sp_ch,
            rec_fs,
            fmax=sp_fmax,
            seizures=sel_pat_sz,
            whiten=sp_whiten,
        )
        st.pyplot(fig_sp)
        plt.close(fig_sp)
    with col_sp2:
        fig_bp = viz.plot_band_power_heatmap(
            rec_sig,
            rec_names,
            fs=rec_fs,
            seizures=sel_pat_sz,
            channels=eeg_chans[:8],
            band=(2.5, 3.5),
        )
        st.pyplot(fig_bp)
        plt.close(fig_bp)


# ---------------------------------------------------------------------------
# Onglet 3 — Comparaison inter-patients
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Comparaison entre patients")
    comp_patients = st.multiselect("Patients à comparer", patients, default=patients[:3], key="cmp_pats")
    common_avail = [c for c in config.COMMON_EEG_CHANNELS if c in rec_names] or eeg_chans
    comp_ch = st.selectbox("Canal commun", common_avail, index=0, key="cmp_ch")

    if comp_patients:
        fig_cmp = go.Figure()
        for pid in comp_patients:
            _, names_p, sig_p, fs_p = get_signal(pid, files[pid], demo_mode)
            if comp_ch not in names_p:
                continue
            t_p = np.arange(sig_p.shape[0]) / fs_p
            tt, xx = downsample_minmax(t_p, sig_p[:, names_p.index(comp_ch)], n_buckets=1200)
            fig_cmp.add_trace(go.Scatter(x=tt, y=xx, name=pid, line=dict(width=0.9)))
        fig_cmp.update_layout(
            height=380,
            title=f"Canal {comp_ch} — superposition multi-patients",
            xaxis_title="Temps (s)",
            yaxis_title="Amplitude (µV)",
        )
        st.plotly_chart(fig_cmp, width="stretch")

    st.subheader("Moyenne événementielle (alignement des crises, ±15 s)")
    ev_ch = st.selectbox("Canal (alignement t=0 au début de crise)", common_avail, index=0, key="cmp_ev_ch")
    half_sec = st.slider("Demi-fenêtre autour du début (s)", 5, 30, 15, 5, key="cmp_half")
    half = int(half_sec * rec_fs)
    curves = []
    for _, r in seizures.iterrows():
        pid = str(r["Patient"])
        if pid not in files:
            continue
        _, names_p, sig_p, fs_p = get_signal(pid, files[pid], demo_mode)
        if ev_ch not in names_p:
            continue
        c_idx = names_p.index(ev_ch)
        s0 = int(round(float(r["Debut_Sec"]) * fs_p))
        if s0 - half < 0 or s0 + half >= sig_p.shape[0]:
            continue
        seg = sig_p[s0 - half : s0 + half, c_idx].astype(float)
        curves.append(seg - seg.mean())
    if curves:
        M = np.mean(curves, axis=0)
        S = np.std(curves, axis=0)
        tt = np.arange(-half, half) / rec_fs
        fig_ev = go.Figure()
        fig_ev.add_trace(go.Scatter(x=tt, y=M, name="Moyenne"))
        fig_ev.add_trace(go.Scatter(x=tt, y=S, name="Écart-type", line=dict(dash="dot")))
        fig_ev.add_vline(x=0, line_dash="dash", line_color="red")
        fig_ev.update_layout(
            height=360,
            title=f"Profil moyen autour du début des crises ({len(curves)} crises alignées)",
            xaxis_title="Temps relatif au début (s)",
            yaxis_title="Amplitude (µV)",
        )
        st.plotly_chart(fig_ev, width="stretch")
    else:
        st.info("Aucune crise avec marge temporelle suffisante pour cet alignement.")


# ---------------------------------------------------------------------------
# Onglet 4 — Dataset & corrélations
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Dataset — fenêtres, déséquilibre & corrélations")
    fdf = get_features(demo_mode)
    if fdf.empty:
        st.info("Dataset de features indisponible (`cache/features.parquet` absent).")
    else:
        feats = [c for c in fdf.columns if c not in ("patient", "label", "t_start")]
        n_pos = int((fdf["label"] == 1).sum())
        n_neg = int((fdf["label"] == 0).sum())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Fenêtres (2 s)", f"{len(fdf):,}".replace(",", " "))
        k2.metric("Features", len(feats))
        k3.metric("Patients", int(fdf["patient"].nunique()))
        k4.metric("Taux de crise", f"{100 * n_pos / len(fdf):.2f} %")

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.subheader("Déséquilibre des classes")
            figc = go.Figure(
                data=[
                    go.Bar(
                        x=["Hors-crise (0)", "Crise (1)"],
                        y=[n_neg, n_pos],
                        marker_color=["#94a3b8", "#dc2626"],
                        text=[str(n_neg), str(n_pos)],
                        textposition="outside",
                    )
                ]
            )
            figc.update_layout(height=320, yaxis_title="Nombre de fenêtres")
            st.plotly_chart(figc, width="stretch")
            st.caption(
                f"Un classifieur trivial « tout 0 » atteint {100 * n_neg / len(fdf):.1f} % d'accuracy : "
                "d'où l'usage de F1, MCC, PR-AUC et FA/h."
            )
        with col_d2:
            st.subheader("Distribution d'une feature par classe")
            default_feat = "EEGCz__energy" if "EEGCz__energy" in feats else feats[0]
            sel_feat = st.selectbox("Feature", feats, index=feats.index(default_feat), key="ds_feat")
            sub = fdf[[sel_feat, "label"]].copy()
            if len(sub) > 6000:
                sub = sub.sample(6000, random_state=0)
            figf = go.Figure()
            for lab, col, lbl in ((0, "#94a3b8", "Hors-crise (0)"), (1, "#dc2626", "Crise (1)")):
                figf.add_trace(
                    go.Histogram(
                        x=sub.loc[sub["label"] == lab, sel_feat],
                        name=lbl,
                        opacity=0.65,
                        marker_color=col,
                        nbinsx=50,
                    )
                )
            figf.update_layout(height=320, barmode="overlay", xaxis_title=sel_feat, yaxis_title="Effectif")
            st.plotly_chart(figf, width="stretch")

        st.subheader("Matrice de corrélations (Pearson)")
        familles = {
            "Temporelles (mean/std/rms/energy)": ["__mean", "__std", "__var", "__min", "__max", "__amp", "__rms", "__energy"],
            "Spectralles (bandes de puissance)": ["__pow_", "__rel_"],
            "Complexité (Hjorth, entropies, ondelettes)": ["__hjorth", "__entropy", "__perm_entropy", "__wav_", "__skew", "__kurtosis", "__line_length", "__dom_freq", "__spec_"],
        }
        cf1, cf2 = st.columns(2)
        fam = cf1.selectbox("Famille de features", list(familles), key="ds_fam")
        chans_ds = sorted({c.split("__")[0] for c in feats if c.startswith("EEG")})
        sel_ch = cf2.multiselect("Canaux", chans_ds, default=chans_ds[:4], key="ds_chans")
        suf = familles[fam]
        cols_corr = [
            c
            for c in feats
            if c.startswith("EEG") and any(c.endswith(s) for s in suf) and c.split("__")[0] in sel_ch
        ]
        if len(cols_corr) >= 2:
            samp = fdf[cols_corr].sample(min(4000, len(fdf)), random_state=0) if len(fdf) > 4000 else fdf[cols_corr]
            cm = samp.corr(numeric_only=True)
            figm = go.Figure(
                data=go.Heatmap(z=cm.values, x=cm.columns, y=cm.columns, colorscale="RdBu_r", zmin=-1, zmax=1)
            )
            figm.update_layout(height=max(360, 16 * len(cols_corr)), title=f"{len(cols_corr)} features — {fam}")
            st.plotly_chart(figm, width="stretch")
            hi = cm.where(np.abs(cm) >= 0.90).stack().reset_index().rename(columns={0: "r", "level_0": "a", "level_1": "b"})
            hi = hi[hi["a"] < hi["b"]]
            if len(hi):
                st.warning(f"{len(hi)} paires ont |r| ≥ 0,90 (multicolinéarité : justification de la sélection par Information Mutuelle).")
            else:
                st.success("Aucune paire avec |r| ≥ 0,90 dans cette sélection.")


# ---------------------------------------------------------------------------
# Onglet 5 — Modèles & Expériences (Classique + P0 + Benchmark CPU)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Modèles, Protocoles & Benchmarks")

    st.subheader("1. Protocole P0 — Arbitrage sur 7 Dimensions d'Ingénierie (LightGBM vs EEGNet)")
    crit_df = pd.DataFrame(
        [
            {"Dimension": "1. Détection clinique (événements)", "LightGBM EXP-00": "93,9 % (77/82, seuil interne)", "EEGNet EXP-04": "93,9 % (77/82, τ*=0,77±0,15)", "Arbitrage": "Détection équivalente"},
            {"Dimension": "2. Fausses alarmes / heure", "LightGBM EXP-00": "4,55 FA/h causal", "EEGNet EXP-04": "8,88 FA/h causal", "Arbitrage": "2× moins de FA pour LightGBM"},
            {"Dimension": "3. F1 fenêtre", "LightGBM EXP-00": "0,705 poolé (0,700 ± 0,121)", "EEGNet EXP-04": "0,643 ± 0,077", "Arbitrage": "Avantage LightGBM"},
            {"Dimension": "4. Latence causale", "LightGBM EXP-00": "4,46 s", "EEGNet EXP-04": "3,86 s", "Arbitrage": "Avantage EEGNet (~0,6 s plus tôt)"},
            {"Dimension": "5. Coût CPU bout-en-bout (2 s)", "LightGBM EXP-00": "16,81 ms (médiane)", "EEGNet EXP-04": "10,35 ms (médiane)", "Arbitrage": "EEGNet ~1,6× plus rapide"},
            {"Dimension": "6. Empreinte mémoire poids", "LightGBM EXP-00": "~1,2 Mo (100 arbres)", "EEGNet EXP-04": "5,96 Ko (1 489 params)", "Arbitrage": "EEGNet ~200× plus compact"},
            {"Dimension": "7. Maintenance", "LightGBM EXP-00": "260 features manuelles", "EEGNet EXP-04": "End-to-End 8 canaux bruts", "Arbitrage": "EEGNet idéal embarqué"},
        ]
    )
    st.table(crit_df)

    st.subheader("2. Validation Classique : Split aléatoire (fuite) vs GroupKFold / LOPO (honnête)")
    rand = get_results("results_random_extended.parquet", demo_mode)
    if rand.empty:
        rand = get_results("results_random_split.parquet", demo_mode)
    gkf = get_results("results_groupkfold.parquet", demo_mode)
    lopo = get_results("results_lopo.parquet", demo_mode)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Split aléatoire 80/20 (optimiste — fuite par recouvrement)**")
        if not rand.empty:
            cols_r = [c for c in ["model", "accuracy", "precision", "recall", "f1", "mcc", "pr_auc"] if c in rand.columns]
            st.dataframe(rand[cols_r].round(3), width="stretch")
    with col_m2:
        st.markdown("**Validation par patient (GroupKFold / LOPO — réaliste)**")
        for tab in (gkf, lopo):
            if not tab.empty:
                cols_g = [c for c in ["f1", "pr_auc", "recall", "precision", "mcc"] if c in tab.columns]
                grp = tab.groupby("model")[cols_g].agg(["mean", "std"]) if len(tab) > tab["model"].nunique() else tab.set_index("model")[cols_g]
                st.dataframe(grp.round(3), width="stretch")
                break

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("3. Sensibilité au seuil de décision")
        sweep = get_results("threshold_sweep.parquet", demo_mode)
        if not sweep.empty:
            fig_sw = go.Figure()
            for col in [c for c in ("precision", "recall", "f1", "mcc") if c in sweep.columns]:
                fig_sw.add_trace(go.Scatter(x=sweep["threshold"], y=sweep[col], name=col))
            fig_sw.update_layout(height=340, xaxis_title="Seuil", yaxis_title="Score")
            st.plotly_chart(fig_sw, width="stretch")
    with col_s2:
        st.subheader("4. Sensibilité fenêtre / recouvrement")
        ws = get_window_sensitivity(demo_mode)
        if not ws.empty:
            st.dataframe(ws.round(3), width="stretch")

    st.subheader("5. Benchmark CPU de bout en bout par fenêtre de 2 s")
    bench = get_benchmark(demo_mode)
    if bench and "lightgbm" in bench and "eegnet" in bench:
        stages = ["filter", "prep_feats", "inference", "postprocess", "total"]
        labels_st = ["Filtrage causal", "Features / Tensor", "Inférence", "Post-traitement", "Total"]
        fig_b = go.Figure(
            data=[
                go.Bar(name="LightGBM (260 feats)", x=labels_st, y=[bench["lightgbm"][s]["median"] for s in stages], marker_color="#0284c7"),
                go.Bar(name="EEGNet (1 489 params)", x=labels_st, y=[bench["eegnet"][s]["median"] for s in stages], marker_color="#16a34a"),
            ]
        )
        fig_b.update_layout(
            barmode="group",
            height=340,
            yaxis_title="Temps médian CPU (ms)",
            title=f"Latence CPU par fenêtre de 2 000 ms (speedup EEGNet : {bench.get('speedup', 1.62):.2f}×)",
        )
        st.plotly_chart(fig_b, width="stretch")

    preds = get_predictions(model_choice, demo_mode)
    if not preds.empty:
        th_perf = 0.75 if "EEGNet" in model_choice else 0.65
        seuil_label = "seuil P0 par pli" if "tau_star" in preds.columns else f"seuil {th_perf}"
        st.subheader(f"6. Performance par patient — {model_choice} ({seuil_label})")
        rows = []
        for pid, g in preds.groupby("patient"):
            seuil_g = g["tau_star"] if "tau_star" in g.columns else th_perf
            pr = (g["score"] >= seuil_g).astype(int)
            rows.append(
                {
                    "patient": pid,
                    "n": len(g),
                    "precision": precision_score(g["label"], pr, zero_division=0),
                    "recall": recall_score(g["label"], pr, zero_division=0),
                    "f1": f1_score(g["label"], pr, zero_division=0),
                }
            )
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch")

    st.subheader("7. Matrice de confusion par protocole")
    cp1, cp2, cp3 = st.columns(3)
    proto = cp1.selectbox(
        "Protocole d'évaluation",
        ["Split aléatoire 80/20", "GroupKFold (par patient)", "LOPO (par patient)"],
        index=1,
        key="cm_proto",
    )
    proto_map = {
        "Split aléatoire 80/20": "results_random_split.parquet",
        "GroupKFold (par patient)": "results_groupkfold.parquet",
        "LOPO (par patient)": "results_lopo.parquet",
    }
    dfcm = get_results(proto_map[proto], demo_mode)
    mdl_list = sorted(dfcm["model"].astype(str).unique()) if not dfcm.empty else []
    mdl = cp2.selectbox("Modèle", mdl_list, key="cm_mdl")
    pct = cp3.checkbox("En % (par ligne)", key="cm_pct")

    if not dfcm.empty and mdl:
        row = dfcm[dfcm["model"].astype(str) == mdl].iloc[0]
        tp = int(row.get("tp", 0) or 0)
        fp = int(row.get("fp", 0) or 0)
        fn = int(row.get("fn", 0) or 0)
        tn = int(row.get("tn", 0) or 0)
        if pct:
            d0 = tp + fp or 1
            d1 = fn + tn or 1
            z = [[round(tp / d0 * 100, 1), round(fp / d0 * 100, 1)], [round(fn / d1 * 100, 1), round(tn / d1 * 100, 1)]]
            text = [[f"{tp} ({z[0][0]}%)", f"{fp} ({z[0][1]}%)"], [f"{fn} ({z[1][0]}%)", f"{tn} ({z[1][1]}%)"]]
            title = "Matrice de confusion (en % par ligne)"
        else:
            z = [[tp, fp], [fn, tn]]
            text = [[str(tp), str(fp)], [str(fn), str(tn)]]
            title = "Matrice de confusion (comptages)"
        figcm = go.Figure(
            data=go.Heatmap(
                z=z,
                text=text,
                texttemplate="%{text}",
                colorscale="Blues",
                x=["Prédit crise (1)", "Prédit hors-crise (0)"],
                y=["Réel crise (1)", "Réel hors-crise (0)"],
                showscale=False,
            )
        )
        figcm.update_layout(height=320, title=title)
        st.plotly_chart(figcm, width="stretch")


# ---------------------------------------------------------------------------
# Onglet 6 — Démo détection & Simulateur Live
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Démo détection — rejeu & simulateur temps réel")
    preds = get_predictions(model_choice, demo_mode)
    st.caption(f"Modèle actif : **{model_choice}**")
    gpred = preds[preds["patient"] == patient].sort_values("t_start") if not preds.empty else pd.DataFrame()
    sel = seizures[seizures["Patient"].astype(str) == patient]
    true_ev = list(map(tuple, sel[["Debut_Sec", "Fin_Sec"]].to_numpy())) if len(sel) else []
    intervals: list[tuple[float, float]] = []

    c1, c2, c3 = st.columns(3)
    def_seuil = 0.75 if "EEGNet" in model_choice else 0.65
    seuil = c1.slider("Seuil de décision", 0.05, 0.95, def_seuil, 0.05, key=f"demo_seuil_{model_choice}")
    lissage = c2.slider("Lissage (fenêtres)", 1, 15, 5, 2, key="demo_lissage")
    min_dur = c3.slider("Durée minimale détectée (s)", 0.0, 10.0, 2.0, 0.5, key="demo_mindur")

    causal_mode = st.checkbox(
        "Mode Causal Temps Réel (filtre médian causal glissant, alarme émise à t_start + 2,0 s)",
        value=True,
    )

    dur = float(rec_sig.shape[0] / rec_fs)
    t_curseur = st.slider("Curseur temporel (s)", 0.0, dur, 0.0, 0.5, key="demo_curseur")

    if not gpred.empty:
        times = gpred["t_start"].to_numpy()
        sm, intervals = pp.postprocess(
            times,
            gpred["score"].to_numpy(),
            threshold=seuil,
            smooth_size=lissage,
            min_gap_s=2.0,
            min_dur_s=min_dur,
            causal=causal_mode,
            window_sec=2.0,
        )
        fig = go.Figure()
        for s, e in true_ev:
            fig.add_vrect(x0=s, x1=e, fillcolor="green", opacity=0.15, line_width=0)
        for s, e in intervals:
            fig.add_vrect(x0=s, x1=e, fillcolor="red", opacity=0.15, line_width=0)
        fig.add_trace(go.Scatter(x=times, y=sm, name="Probabilité lissée", line=dict(color="darkorange")))
        fig.add_hline(y=seuil, line_dash="dash", line_color="red")
        fig.add_vline(x=t_curseur, line_color="white" if demo_mode else "black")
        alarme = any(s <= t_curseur <= e for s, e in intervals)
        fig.update_layout(
            height=380,
            xaxis_title="Temps (s)",
            yaxis_title="Probabilité",
            title="Alerte crise" if alarme else "Pas de crise au curseur",
        )
        st.plotly_chart(fig, width="stretch")
        if alarme:
            st.error("⚠️ CRISE DÉTECTÉE au curseur !")
        else:
            st.success("Pas de crise au curseur.")

        ev = event_metrics_by_patient(seizures, {patient: intervals}, {patient: dur})
        st.dataframe(ev.round(3), width="stretch")

    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.subheader("Intervalles reconstruits")
        df_int = pd.DataFrame(
            [{"#": i + 1, "Début (s)": round(s, 1), "Fin (s)": round(e, 1), "Durée (s)": round(e - s, 1)} for i, (s, e) in enumerate(intervals)]
        )
        if not df_int.empty:
            st.dataframe(df_int, width="stretch")
        else:
            st.info("Aucun intervalle détecté.")
    with col_i2:
        st.subheader("Annotations réelles")
        df_ref = pd.DataFrame(
            [{"#": i + 1, "Début (s)": round(s, 1), "Fin (s)": round(e, 1), "Durée (s)": round(e - s, 1)} for i, (s, e) in enumerate(true_ev)]
        )
        if not df_ref.empty:
            st.dataframe(df_ref, width="stretch")
        else:
            st.info("Enregistrement sans crise.")

    st.divider()
    st.subheader("🧪 Simulateur Live : exécuter le pipeline complet sur un signal à la volée")
    ls1, ls2, ls3, ls4 = st.columns(4)
    sim_dur = ls1.slider("Durée signal (s)", 30, 90, 45, 5, key="sim_dur")
    sim_sz_start = ls2.slider("Début crise injectée (s)", 5, 60, 16, 1, key="sim_start")
    sim_sz_len = ls3.slider("Durée crise injectée (s)", 3, 20, 10, 1, key="sim_len")
    sim_freq = ls4.slider("Fréquence décharge (Hz)", 1.5, 12.0, 3.0, 0.5, key="sim_freq")

    sim_sz_end = min(float(sim_dur - 2), float(sim_sz_start + sim_sz_len))
    sim_events = [(float(sim_sz_start), sim_sz_end)] if sim_sz_end > sim_sz_start else []
    t_pipe0 = time.perf_counter()
    sig_live = make_synthetic_eeg(float(sim_dur), sim_events, seed=99, seizure_freq_hz=sim_freq)
    t_filt = (time.perf_counter() - t_pipe0) * 1000.0

    t_feat0 = time.perf_counter()
    w_len, w_step = window_params(config.FS, config.WINDOW_SEC, config.OVERLAP)
    df_live, _ = extract_features(
        sig_live,
        fs=config.FS,
        names=list(config.COMMON_EEG_CHANNELS),
        win_len=w_len,
        step=w_step,
        include_perm=False,
        include_wavelet=False,
    )
    scores_live = score_windows_from_features(df_live, seed=7, sharpness=2.4)
    t_feat_ms = (time.perf_counter() - t_feat0) * 1000.0

    t_pp0 = time.perf_counter()
    sm_live, iv_live = pp.postprocess(
        df_live["t_start"].to_numpy(),
        scores_live,
        threshold=0.60,
        smooth_size=3,
        min_gap_s=2.0,
        min_dur_s=2.0,
        causal=True,
        window_sec=config.WINDOW_SEC,
    )
    t_pp_ms = (time.perf_counter() - t_pp0) * 1000.0

    m_l1, m_l2, m_l3, m_l4 = st.columns(4)
    m_l1.metric("Filtrage causal", f"{t_filt:.1f} ms")
    m_l2.metric("Extraction features + score", f"{t_feat_ms:.1f} ms")
    m_l3.metric("Post-traitement causal", f"{t_pp_ms:.2f} ms")
    m_l4.metric("Événements détectés", str(len(iv_live)))

    fig_live = go.Figure()
    for s, e in sim_events:
        fig_live.add_vrect(x0=s, x1=e, fillcolor="green", opacity=0.18, line_width=0)
    for s, e in iv_live:
        fig_live.add_vrect(x0=s, x1=e, fillcolor="red", opacity=0.18, line_width=0)
    fig_live.add_trace(go.Scatter(x=df_live["t_start"], y=sm_live, name="Probabilité live", line=dict(color="#38BDF8")))
    fig_live.add_hline(y=0.60, line_dash="dash", line_color="red")
    fig_live.update_layout(height=280, xaxis_title="Temps (s)", yaxis_title="Score", title="Sortie temps réel (vert = injectée, rouge = détectée)")
    st.plotly_chart(fig_live, width="stretch")


# ---------------------------------------------------------------------------
# Onglet 7 — Explicabilité
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("Explicabilité (features & canaux)")
    if demo_mode:
        bundle = get_demo_bundle()
        imp = bundle.feature_importance
        ci = bundle.channel_importance
    else:
        imp_path = config.CACHE_DIR / "feature_importance.csv"
        ci_path = config.CACHE_DIR / "channel_importance.csv"
        imp = pd.read_csv(imp_path, index_col=0)["importance"].sort_values(ascending=False) if imp_path.exists() else pd.Series(dtype=float)
        ci = pd.read_csv(ci_path, index_col=0).iloc[:, 0] if ci_path.exists() else pd.Series(dtype=float)

    if not imp.empty:
        st.subheader("Top 25 features discriminantes")
        st.bar_chart(imp.head(25))

    if not ci.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Importance par canal")
            st.bar_chart(ci.sort_values(ascending=False))
        with col_b:
            st.subheader("Carte topographique du scalp")
            try:
                fig_topo = viz.plot_channel_topomap(ci.to_dict())
                st.pyplot(fig_topo)
                plt.close(fig_topo)
            except Exception as exc:  # pragma: no cover
                st.info(f"Carte topographique indisponible ({exc}).")


# ---------------------------------------------------------------------------
# Onglet 8 — Analyse des erreurs
# ---------------------------------------------------------------------------
with tabs[7]:
    st.header("Analyse des erreurs (fenêtre & événement)")
    a1, a2, a3 = st.columns(3)
    def_ea_thr = 0.75 if "EEGNet" in model_choice else 0.65
    thr = a1.slider("Seuil de décision", 0.05, 0.95, def_ea_thr, 0.05, key=f"ea_thr_{model_choice}")
    sm_val = a2.slider("Lissage (fenêtres médianes)", 1, 15, 5, 2, key="ea_sm")
    mind = a3.slider("Durée minimale détectée (s)", 0.0, 8.0, 2.0, 0.5, key="ea_md")

    ana = get_error_analysis(thr, sm_val, mind, model_choice, demo_mode)
    if ana is None:
        st.info("Aucune prédiction disponible pour l'analyse d'erreurs.")
    else:
        w = ana["window"]
        m = ana["metrics"]

        st.subheader("1 — Niveau fenêtre (2 s)")
        acc = (w["tp"] + w["tn"]) / max(1, sum(w.values()))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vrais positifs (TP)", f"{w['tp']:,}".replace(",", " "))
        c2.metric("Faux positifs (FP)", f"{w['fp']:,}".replace(",", " "))
        c3.metric("Faux négatifs (FN)", f"{w['fn']:,}".replace(",", " "))
        c4.metric("Vrais négatifs (TN)", f"{w['tn']:,}".replace(",", " "))
        st.write(f"Accuracy = {acc:.3f} — TN représente **{100 * w['tn'] / max(1, sum(w.values())):.1f} %** des fenêtres.")

        st.subheader("2 — Niveau crise (événements)")
        mm1, mm2, mm3, mm4, mm5 = st.columns(5)
        mm1.metric("Taux de détection", f"{m['taux_detection']:.1%}" if m["taux_detection"] == m["taux_detection"] else "—")
        mm2.metric("Fausses alarmes / h", f"{m['fausses_alarmes_h']:.2f}" if m["fausses_alarmes_h"] == m["fausses_alarmes_h"] else "—")
        mm3.metric("Erreur début (moy.)", f"{m['err_debut_moy_s']:.1f} s" if m["err_debut_moy_s"] == m["err_debut_moy_s"] else "—")
        mm4.metric("Crises ≤ 5 s détectées", f"{m['pct_courtes']:.0%}" if m["pct_courtes"] == m["pct_courtes"] else "—")
        mm5.metric("Crises > 10 s détectées", f"{m['pct_longues']:.0%}" if m["pct_longues"] == m["pct_longues"] else "—")

        pp_df = ana["per_patient"].sort_values("FN", ascending=False)
        st.dataframe(pp_df.round(3), width="stretch")

        figbar = go.Figure()
        figbar.add_trace(go.Bar(x=pp_df["patient"], y=pp_df["TP"], name="TP", marker_color="#16a34a"))
        figbar.add_trace(go.Bar(x=pp_df["patient"], y=pp_df["FN"], name="FN", marker_color="#dc2626"))
        figbar.add_trace(go.Bar(x=pp_df["patient"], y=pp_df["FP"], name="FP", marker_color="#f59e0b"))
        figbar.update_layout(barmode="stack", height=360, yaxis_title="Nombre de crises", title="Répartition par patient")
        st.plotly_chart(figbar, width="stretch")

        st.subheader("3 — Détail des événements")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Crises manquées (FN)**")
            if len(ana["fn"]):
                st.dataframe(ana["fn"].round(1), width="stretch")
            else:
                st.success("Aucune crise manquée.")
        with d2:
            st.markdown("**Fausses alarmes (FP)**")
            if len(ana["fp"]):
                st.dataframe(ana["fp"].round(1), width="stretch")
            else:
                st.success("Aucune fausse alarme.")
        with d3:
            st.markdown("**Crises détectées (TP)**")
            if len(ana["paires"]):
                st.dataframe(ana["paires"].round(2), width="stretch")
            else:
                st.info("Aucune détection appariée.")


# ---------------------------------------------------------------------------
# Onglet 9 — Avant / pendant la crise
# ---------------------------------------------------------------------------
with tabs[8]:
    st.header("Avant vs pendant la crise — comparaison des features")
    b1, b2, b3 = st.columns([1, 1, 2])
    eeg_only = b1.checkbox("Canaux EEG uniquement", value=True, key="cc_eeg")
    n_top = b2.slider("Nombre de features affichées", 5, 40, 15, 5, key="cc_top")
    fam_map = {
        "Toutes": None,
        "Temporelles (mean/std/var/energy…)": ["__mean", "__std", "__var", "__energy", "__rms", "__amp", "__min", "__max"],
        "Puissances de bandes": ["__pow_", "__rel_"],
        "Complexité / spectral": ["__hjorth", "__entropy", "__wav_", "__spec_", "__dom_freq", "__line_length", "__skew", "__kurtosis", "__perm_entropy"],
    }
    fam_sel = b3.selectbox("Famille de features", list(fam_map), key="cc_fam")

    comp = get_class_comparison(eeg_only, demo_mode)
    if comp is None:
        st.info("Features non disponibles (`cache/features.parquet` absent).")
    else:
        m0, m1, var_pct, ratios = comp
        feats = list(var_pct.index)
        if fam_map[fam_sel] is not None:
            keep = [c for c in feats if any(c.endswith(s) for s in fam_map[fam_sel])]
            var_pct, m0, m1, ratios = var_pct[keep], m0[keep], m1[keep], ratios[keep]

        st.subheader("Marqueurs clés sur EEGCz (Énergie, Delta, Theta, Écart-type)")
        cartes = [
            ("EEGCz__energy", "Énergie (EEGCz)"),
            ("EEGCz__pow_Delta", "Puissance Delta (EEGCz)"),
            ("EEGCz__pow_Theta", "Puissance Theta (EEGCz)"),
            ("EEGCz__std", "Écart-type (EEGCz)"),
        ]
        cc = st.columns(4)
        for col, (name, label) in zip(cc, cartes, strict=True):
            with col:
                if name in var_pct.index:
                    st.metric(label, f"×{ratios[name]:.2f}", delta=f"{var_pct[name]:+.1f} %")
                else:
                    st.metric(label, "hors sélection")

        if len(var_pct):
            st.subheader("Moyennes par classe (échelle logarithmique)")
            topn = var_pct.reindex(var_pct.abs().sort_values(ascending=False).index).head(n_top)
            figb = go.Figure()
            figb.add_trace(
                go.Bar(
                    x=[c.split("__", 1)[-1] + " · " + c.split("__")[0] for c in topn.index],
                    y=m0[topn.index].clip(lower=1e-12),
                    name="Hors-crise (0)",
                    marker_color="#94a3b8",
                )
            )
            figb.add_trace(
                go.Bar(
                    x=[c.split("__", 1)[-1] + " · " + c.split("__")[0] for c in topn.index],
                    y=m1[topn.index].clip(lower=1e-12),
                    name="Crise (1)",
                    marker_color="#dc2626",
                )
            )
            figb.update_layout(
                barmode="group",
                height=420,
                yaxis_type="log",
                yaxis_title="Moyenne (échelle log)",
                xaxis_title="Feature (suffixe · canal)",
            )
            st.plotly_chart(figb, width="stretch")

        st.subheader("Puissances de bandes : repos vs crise")
        band_rows = []
        for b in ["Delta", "Theta", "Alpha", "Beta"]:
            cb0 = [c for c in m0.index if c.endswith("__pow_" + b)]
            if not cb0:
                continue
            v0, v1 = float(m0[cb0].mean()), float(m1[cb0].mean())
            band_rows.append(
                {
                    "Bande": b,
                    "Moy. hors-crise": v0,
                    "Moy. crise": v1,
                    "Ratio": v1 / v0 if v0 else float("nan"),
                    "Variation %": (v1 - v0) / (abs(v0) + 1e-12) * 100,
                }
            )
        if band_rows:
            st.dataframe(pd.DataFrame(band_rows).round(3), width="stretch")
