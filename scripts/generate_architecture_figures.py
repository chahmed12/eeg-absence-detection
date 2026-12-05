"""Génère les schémas d'architecture du projet et d'EEGNet EXP-04 (FR et EN)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"

INK = "#0F172A"
MUTED = "#475569"
GRID = "#CBD5E1"
BG = "#F8FAFC"

PALETTE = {
    "data": ("#FEF3C7", "#D97706", "#92400E"),
    "prep": ("#E0F2FE", "#0284C7", "#075985"),
    "valid": ("#EDE9FE", "#7C3AED", "#5B21B6"),
    "lgb": ("#DCFCE7", "#16A34A", "#166534"),
    "dl": ("#FFE4E6", "#E11D48", "#9F1239"),
    "post": ("#F1F5F9", "#475569", "#1E293B"),
    "app": ("#DBEAFE", "#2563EB", "#1E40AF"),
    "head": ("#CCFBF1", "#0D9488", "#115E59"),
}


def setup(figsize: tuple[float, float] = (13.8, 8.6)) -> tuple[plt.Figure, plt.Axes]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            # Convert glyphs to paths so GitHub/browsers never fall back to mismatched fonts
            "svg.fonttype": "path",
        }
    )
    fig = plt.figure(figsize=figsize, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 100, 100, color=BG, zorder=0))
    return fig, ax


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    palette: tuple[str, str, str],
    *,
    title_size: float = 11.6,
    line_size: float = 9.8,
    spacing: float = 3.05,
) -> None:
    face, edge, title_color = palette
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.45, y - 0.45),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=1.4",
            facecolor=INK,
            edgecolor="none",
            alpha=0.07,
            zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=1.4",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.8,
            zorder=2,
        )
    )
    ax.text(
        x + 1.8,
        y + h - 2.55,
        title,
        ha="left",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    for i, line in enumerate(lines):
        ax.text(
            x + 1.8,
            y + h - 5.95 - i * spacing,
            line,
            ha="left",
            va="center",
            fontsize=line_size,
            color=INK,
            zorder=3,
        )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MUTED,
    rad: float = 0.0,
    lw: float = 1.9,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1,
            shrinkB=1,
            zorder=4,
        )
    )


def orthogonal_bus_arrows(
    ax: plt.Axes,
    start: tuple[float, float],
    bus_y: float,
    targets: list[tuple[float, float]],
    *,
    color: str = MUTED,
    lw: float = 1.9,
) -> None:
    """Draw a clean stem from `start` to `bus_y` and vertical branches to each target."""
    sx, sy = start
    xs = [sx, *(tx for tx, _ in targets)]
    ax.plot([sx, sx], [sy, bus_y], color=color, linewidth=lw, solid_capstyle="round", zorder=4)
    ax.plot([min(xs), max(xs)], [bus_y, bus_y], color=color, linewidth=lw, solid_capstyle="round", zorder=4)
    for tx, ty in targets:
        arrow(ax, (tx, bus_y), (tx, ty), color=color, lw=lw)


def title_block(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.text(3.5, 95.6, title, ha="left", va="center", fontsize=20, fontweight="bold", color=INK)
    ax.text(3.5, 91.5, subtitle, ha="left", va="center", fontsize=11.0, color=MUTED)
    ax.plot([3.5, 96.5], [88.9, 88.9], color=GRID, linewidth=1.1, zorder=1)


def global_schema(lang: str = "fr") -> None:
    fig, ax = setup((13.8, 8.8))
    en = lang == "en"

    title_block(
        ax,
        "Global P0 Pipeline Architecture" if en else "Architecture globale du projet",
        (
            "Causal preprocessing, strictly nested patient-wise validation, and dual detection engines"
            if en
            else "Pipeline P0 causal, validation strictement imbriquée et deux moteurs de détection"
        ),
    )

    # Row 1: Data -> Preprocessing -> Nested Validation
    box(
        ax,
        3.5,
        72.0,
        27.0,
        14.8,
        "1 · Clinical Cohort" if en else "1 · Données",
        [
            "22 EEG recordings (9.23 h)" if en else "22 enregistrements EEG (9,23 h)",
            "19 patients · 82 seizures" if en else "19 patients · 82 crises",
            "8 common EEG channels" if en else "8 canaux EEG communs",
        ],
        PALETTE["data"],
    )
    box(
        ax,
        34.0,
        72.0,
        30.5,
        14.8,
        "2 · Causal Preprocessing" if en else "2 · Prétraitement causal P0",
        [
            "MCOS .mat → .npy (v3_causal)" if en else "Conversion .mat → .npy (v3_causal)",
            "0.5–40 Hz sosfilt + 50 Hz notch" if en else "Passe-bande 0,5–40 Hz sosfilt + notch",
            "2 s windows · 50% overlap (33,206)" if en else "Fenêtres 2 s · 50 % overlap (33 206)",
        ],
        PALETTE["prep"],
    )
    box(
        ax,
        68.0,
        72.0,
        28.5,
        14.8,
        "3 · Nested Validation" if en else "3 · Validation imbriquée",
        [
            "5-fold patient-wise GroupKFold" if en else "GroupKFold 5 plis par patient",
            "Inner val: 25% of train patients" if en else "Val interne : 25 % des patients",
            "Threshold τ* & early stop (no test)" if en else "Seuil τ* & early stop sans pli test",
        ],
        PALETTE["valid"],
    )

    # Row 2: Dual Detection Engines
    box(
        ax,
        6.0,
        48.5,
        41.5,
        17.5,
        "LightGBM EXP-00 · Clinical Reference" if en else "LightGBM EXP-00 · Référence",
        [
            "260 engineered features · 100 trees" if en else "260 features manuelles · 100 arbres",
            "Window F1: 0.705 pooled · 93.9% recall" if en else "F1 fenêtre 0,705 · détection 93,9 %",
            "4.55 causal FP/h · 4.46 s latency" if en else "4,55 FA/h causal · latence 4,46 s",
            "Retained primary clinical model" if en else "Modèle retenu pour la détection",
        ],
        PALETTE["lgb"],
    )
    box(
        ax,
        52.5,
        48.5,
        41.5,
        17.5,
        "EEGNet EXP-04 · Compact DL" if en else "EEGNet EXP-04 · Embarqué",
        [
            "Raw 8 × 512 tensor · 1,489 parameters" if en else "Signal brut 8 × 512 · 1 489 paramètres",
            "Window F1: 0.643 · 93.9% recall" if en else "F1 fenêtre 0,643 · détection 93,9 %",
            "8.88 causal FP/h · 3.86 s latency" if en else "8,88 FA/h causal · latence 3,86 s",
            "Retained for embedded monitoring" if en else "Extension DL retenue (5,96 Ko)",
        ],
        PALETTE["dl"],
    )

    # Row 3: Causal Post-Processing
    box(
        ax,
        10.0,
        28.0,
        80.0,
        14.8,
        "4 · Causal Post-Processing & Event Reconstruction" if en else "4 · Décision et post-traitement causal",
        [
            (
                "Fold-wise τ*: LightGBM 0.63 ± 0.23  ·  EEGNet 0.77 ± 0.15"
                if en
                else "Seuil τ* par pli : LightGBM 0,63 ± 0,23  ·  EEGNet 0,77 ± 0,15"
            ),
            (
                "Sliding causal median filter → minimum duration filter → reconstructed intervals"
                if en
                else "Lissage médian causal → durée minimale → intervalles reconstruits"
            ),
            (
                "Strictly causal online mode (zero future-window lookahead or retroactive merge)"
                if en
                else "Mode temps réel strict (aucun accès au futur ni fusion rétroactive)"
            ),
        ],
        PALETTE["post"],
    )

    # Row 4: Evaluation & Delivery
    box(
        ax,
        6.0,
        7.5,
        41.5,
        14.8,
        "5 · Event-Level Evaluation" if en else "5 · Évaluation événementielle",
        [
            "Seizure sensitivity: 93.9% (77/82)" if en else "Détection : 93,9 % (77/82 crises)",
            "Window F1: 0.705 vs 0.643" if en else "F1 fenêtre : 0,705 vs 0,643",
            "FP/h: 4.55 vs 8.88 · Latency: 4.46 vs 3.86 s" if en else "FA/h : 4,55 vs 8,88 · Latence : 4,46 vs 3,86 s",
        ],
        PALETTE["valid"],
    )
    box(
        ax,
        52.5,
        7.5,
        41.5,
        14.8,
        "6 · Delivery & Quality" if en else "6 · Restitution & Qualité",
        [
            "9-tab Streamlit app (clinical + demo mode)" if en else "Application Streamlit 9 onglets (clinique + démo)",
            "Docker image · bilingual docs (EN / FR)" if en else "Conteneur Docker · doc bilingue (EN / FR)",
            "136 pytest tests · 88% coverage · Ruff CI" if en else "136 tests pytest · 88 % couverture · CI Ruff",
        ],
        PALETTE["app"],
    )

    # Clean orthogonal & vertical connectors
    arrow(ax, (30.5, 79.4), (34.0, 79.4))
    arrow(ax, (64.5, 79.4), (68.0, 79.4))
    orthogonal_bus_arrows(ax, (82.25, 72.0), 69.0, [(26.75, 66.0), (73.25, 66.0)])
    arrow(ax, (26.75, 48.5), (26.75, 42.8))
    arrow(ax, (73.25, 48.5), (73.25, 42.8))
    arrow(ax, (26.75, 28.0), (26.75, 22.3))
    arrow(ax, (73.25, 28.0), (73.25, 22.3))

    ax.text(
        50,
        2.8,
        (
            "P0 Protocol: causal filtering & post-processing · strictly nested selection · blind outer test (22 recordings / 9.23 h)"
            if en
            else "Protocole P0 : filtrage & post-traitement causaux · sélection imbriquée · test externe aveugle (22 enregistrements / 9,23 h)"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    suffix = "_en" if en else ""
    fig.savefig(FIG_DIR / f"07_architecture_globale{suffix}.png", dpi=220, facecolor=BG, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / f"07_architecture_globale{suffix}.svg", facecolor=BG, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def dl_schema(lang: str = "fr") -> None:
    fig, ax = setup((13.8, 9.2))
    en = lang == "en"

    title_block(
        ax,
        "Final Deep Learning Architecture — EEGNet (EXP-04)" if en else "Architecture DL finale — EEGNet EXP-04",
        (
            "Raw 8-channel × 512-sample input · temporal, depthwise spatial, and separable convolutions"
            if en
            else "Entrée brute 8 canaux × 512 échantillons · convolutions temporelle, spatiale et séparables"
        ),
    )

    main_x, main_w = 3.5, 58.0
    blocks = [
        (
            79.2,
            7.4,
            "Input Window" if en else "Entrée",
            "8 common EEG channels · 2 s · 256 Hz" if en else "8 canaux EEG · 2 s · 256 Hz",
            "B × 1 × 8 × 512",
            PALETTE["data"],
        ),
        (
            68.8,
            7.4,
            "Block 1 · Temporal Conv" if en else "Bloc 1 · Temporel",
            "Conv2D 1→8 · kernel 1×64 · pad 32 · BatchNorm" if en else "Conv2D 1→8 · noyau 1×64 · pad 32 · BatchNorm",
            "B × 8 × 8 × 512",
            PALETTE["prep"],
        ),
        (
            58.1,
            7.7,
            "Block 2 · Depthwise Spatial" if en else "Bloc 2 · Spatial Depthwise",
            (
                "Conv2D 8→16 · kernel 8×1 · groups=8 · BN · ELU · AvgPool 1×4 · Drop 0.25"
                if en
                else "Conv2D 8→16 · noyau 8×1 · groups=8 · BN · ELU · AvgPool 1×4 · Drop 0,25"
            ),
            "B × 16 × 1 × 128",
            PALETTE["valid"],
        ),
        (
            47.7,
            7.4,
            "Block 3a · Depthwise Separable" if en else "Bloc 3a · Séparable Depthwise",
            "Conv2D 16→16 · kernel 1×16 · pad 8 · groups=16" if en else "Conv2D 16→16 · noyau 1×16 · pad 8 · groups=16",
            "B × 16 × 1 × 128",
            PALETTE["head"],
        ),
        (
            37.0,
            7.7,
            "Block 3b · Pointwise Conv" if en else "Bloc 3b · Pointwise",
            (
                "Conv2D 16→16 · kernel 1×1 · BN · ELU · AvgPool 1×8 · Drop 0.25"
                if en
                else "Conv2D 16→16 · noyau 1×1 · BN · ELU · AvgPool 1×8 · Drop 0,25"
            ),
            "B × 16 × 1 × 16",
            PALETTE["head"],
        ),
        (
            27.2,
            6.8,
            "Flatten",
            "Flatten spatio-temporal feature maps" if en else "Mise à plat des cartes spatio-temporelles",
            "B × 256",
            PALETTE["post"],
        ),
        (
            17.4,
            6.8,
            "Classification Head" if en else "Tête de classification",
            "Linear 256→1 · raw logit" if en else "Linear 256→1 · logit brut",
            "B × 1",
            PALETTE["lgb"],
        ),
        (
            7.5,
            6.9,
            "Score & Causal Decision" if en else "Score & Décision causale",
            "Sigmoid → fold threshold τ* → causal post-processing" if en else "Sigmoïde → seuil τ* par pli → post-traitement causal",
            "B",
            PALETTE["dl"],
        ),
    ]

    for y, h, title, detail, shape, palette in blocks:
        face, edge, title_color = palette
        ax.add_patch(
            FancyBboxPatch(
                (main_x + 0.45, y - 0.45),
                main_w,
                h,
                boxstyle="round,pad=0.02,rounding_size=1.2",
                facecolor=INK,
                edgecolor="none",
                alpha=0.07,
                zorder=1,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (main_x, y),
                main_w,
                h,
                boxstyle="round,pad=0.02,rounding_size=1.2",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.7,
                zorder=2,
            )
        )
        ax.text(
            main_x + 1.6,
            y + h - 2.15,
            title,
            ha="left",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            main_x + 1.6,
            y + 2.0,
            detail,
            ha="left",
            va="center",
            fontsize=8.9,
            color=INK,
            zorder=3,
        )
        ax.text(
            main_x + main_w - 1.6,
            y + h - 2.15,
            shape,
            ha="right",
            va="center",
            fontsize=9.0,
            family="DejaVu Sans Mono",
            color=edge,
            zorder=3,
        )

    for (y1, _, _, _, _, _), (y2, h2, _, _, _, _) in zip(blocks[:-1], blocks[1:], strict=True):
        arrow(ax, (main_x + main_w / 2, y1), (main_x + main_w / 2, y2 + h2), lw=1.8)

    panel_x, panel_w = 65.0, 31.5
    ax.add_patch(
        FancyBboxPatch(
            (panel_x, 45.2),
            panel_w,
            41.4,
            boxstyle="round,pad=0.02,rounding_size=1.4",
            facecolor="#FFFFFF",
            edgecolor=GRID,
            linewidth=1.4,
            zorder=2,
        )
    )
    ax.text(
        panel_x + 1.8,
        83.1,
        "P0 Nested Training" if en else "Entraînement P0",
        ha="left",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=INK,
        zorder=3,
    )
    training = (
        [
            "FoldScaler fitted on train fold only",
            "Inner validation: 25% of patients",
            "Weighted BCEWithLogitsLoss (pos_w ≈ 27)",
            "Adam · lr 1e-3 · weight_decay 1e-4",
            "Batch size 64 · max 10 epochs",
            "Early stopping on inner validation",
            "Retrained on full outer train split",
            "Outer test fold evaluated once",
        ]
        if en
        else [
            "FoldScaler ajusté sur le train uniquement",
            "Validation interne : 25 % des patients",
            "BCEWithLogitsLoss pondérée (pos_w ≈ 27)",
            "Adam · lr 1e-3 · weight_decay 1e-4",
            "Batch 64 · 10 époques maximum",
            "Early stopping sur validation interne",
            "Réentraînement sur le train externe",
            "Test externe évalué une seule fois",
        ]
    )
    for i, line in enumerate(training):
        y = 78.4 - i * 4.15
        ax.plot([panel_x + 2.0], [y], marker="o", markersize=4.5, color="#7C3AED", zorder=3)
        ax.text(panel_x + 3.6, y, line, ha="left", va="center", fontsize=9.1, color=INK, zorder=3)

    ax.add_patch(
        FancyBboxPatch(
            (panel_x, 7.5),
            panel_w,
            34.2,
            boxstyle="round,pad=0.02,rounding_size=1.4",
            facecolor="#FFF1F2",
            edgecolor="#E11D48",
            linewidth=1.5,
            zorder=2,
        )
    )
    ax.text(
        panel_x + 1.8,
        38.0,
        "Operating Point" if en else "Point de fonctionnement",
        ha="left",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#881337",
        zorder=3,
    )
    results = (
        [
            ("Parameters", "1,489 (5.96 KB)"),
            ("Threshold τ*", "0.77 ± 0.15"),
            ("Window F1", "0.643 ± 0.077"),
            ("Sensitivity", "93.9% (77/82)"),
            ("False alarms", "8.88 FP/h causal"),
            ("Causal latency", "3.86 s"),
        ]
        if en
        else [
            ("Paramètres", "1 489 (5,96 Ko)"),
            ("Seuil τ*", "0,77 ± 0,15"),
            ("F1 fenêtre", "0,643 ± 0,077"),
            ("Détection", "93,9 % (77/82)"),
            ("Fausses alarmes", "8,88 FA/h causal"),
            ("Latence causale", "3,86 s"),
        ]
    )
    for i, (label, value) in enumerate(results):
        y = 32.5 - i * 4.35
        ax.text(panel_x + 1.8, y, label, ha="left", va="center", fontsize=9.2, color=MUTED, zorder=3)
        ax.text(panel_x + panel_w - 1.8, y, value, ha="right", va="center", fontsize=9.6, fontweight="bold", color="#881337", zorder=3)

    ax.text(
        50,
        2.7,
        (
            "Output: per-window seizure probability → causal post-processing → event-level evaluation (±2 s tolerance)"
            if en
            else "Sortie : probabilité par fenêtre → post-traitement causal → évaluation événementielle (tolérance ±2 s)"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    suffix = "_en" if en else ""
    fig.savefig(FIG_DIR / f"07_architecture_dl_eegnet{suffix}.png", dpi=220, facecolor=BG, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(FIG_DIR / f"07_architecture_dl_eegnet{suffix}.svg", facecolor=BG, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("fr", "en"):
        global_schema(lang)
        dl_schema(lang)
    print(f"Figures écrites (FR + EN) dans {FIG_DIR}")


if __name__ == "__main__":
    main()
