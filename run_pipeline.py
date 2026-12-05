"""Orchestrateur du pipeline EEG (classique, protocole P0 et vérifications).

Usage :
    python run_pipeline.py --stage p0
    python run_pipeline.py --stage classic --from detection
    python run_pipeline.py --stage verify
    python run_pipeline.py --stage all --dry-run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent

CLASSIC_STEPS: list[tuple[str, list[str]]] = [
    ("explore",        ["scripts/scripts_step1.py"]),
    ("lopo",           ["scripts/scripts_step3_lopo.py"]),
    ("models_explain", ["scripts/scripts_step5_models_explain.py"]),
    ("detection",      ["scripts/scripts_step4_detection.py", "--force"]),
    ("improvements",   ["scripts/scripts_step5_improvements.py"]),
    ("window",         ["scripts/scripts_step5_window_sensitivity.py"]),
    ("band",           ["scripts/scripts_step5_band_analysis.py"]),
]

P0_STEPS: list[tuple[str, list[str]]] = [
    ("exp00_lgbm",     ["scripts/scripts_step6_exp00_lightgbm_nested.py"]),
    ("exp01_cnn1d",    ["scripts/scripts_step6_exp01_temporal_cnn.py"]),
    ("exp02_spatio",   ["scripts/scripts_step6_exp02_spatiotemporal.py"]),
    ("exp03_eegnet",   ["scripts/scripts_step6_exp03_eegnet.py"]),
    ("exp04_calib",    ["scripts/scripts_step6_exp04_threshold.py"]),
    ("export_app",     ["scripts/export_app_predictions.py"]),
]

VERIFY_STEPS: list[tuple[str, list[str]]] = [
    ("verify_p1",      ["scripts/verify_three_checks.py"]),
    ("compare_causal", ["scripts/compare_causal_pooled.py"]),
    ("benchmark",      ["scripts/benchmark_end_to_end.py"]),
]

STAGE_MAP: dict[str, list[tuple[str, list[str]]]] = {
    "classic": CLASSIC_STEPS,
    "p0": P0_STEPS,
    "verify": VERIFY_STEPS,
    "all": CLASSIC_STEPS + P0_STEPS + VERIFY_STEPS,
}


def run_steps(
    stage: str = "p0",
    start_from: str | None = None,
    dry_run: bool = False,
) -> int:
    """Exécute la séquence d'étapes sélectionnée et renvoie 0 si tout réussit."""
    steps = list(STAGE_MAP[stage])
    if start_from:
        names = [s[0] for s in steps]
        if start_from not in names:
            raise ValueError(f"Étape '{start_from}' introuvable dans stage='{stage}' : {names}")
        steps = steps[names.index(start_from) :]

    for name, args in steps:
        cmd = [sys.executable, *args]
        print(f"\n===== [{time.strftime('%H:%M:%S')}] ÉTAPE {name} : {' '.join(args)} =====", flush=True)
        if dry_run:
            print(f"[dry-run] {' '.join(cmd)}", flush=True)
            continue
        t0 = time.time()
        res = subprocess.run(cmd, cwd=str(PROJ))
        print(
            f"===== [{time.strftime('%H:%M:%S')}] {name} terminé en "
            f"{time.time() - t0:.1f}s (code {res.returncode}) =====",
            flush=True,
        )
        if res.returncode != 0:
            print(f"!! Échec de l'étape {name} (code {res.returncode})", flush=True)
            return res.returncode
    print("\nPIPELINE TERMINÉ.", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrateur du pipeline EEG.")
    parser.add_argument(
        "--stage",
        choices=sorted(STAGE_MAP),
        default="p0",
        help="Groupe d'étapes à exécuter (défaut: p0).",
    )
    parser.add_argument(
        "--from",
        dest="start_from",
        default=None,
        help="Nom de l'étape de reprise dans le stage choisi.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Affiche les commandes sans les exécuter.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    raise SystemExit(run_steps(stage=ns.stage, start_from=ns.start_from, dry_run=ns.dry_run))
