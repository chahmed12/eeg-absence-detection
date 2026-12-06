<div align="center">

<img src="assets/eeg-banner.svg" alt="Détection automatique des crises d'absence à partir de signaux EEG" width="100%"/>

<br/>

**[English](README.md) · [Français](README.fr.md)**

<br/>

[![CI Pipeline](https://github.com/chahmed12/eeg-absence-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/chahmed12/eeg-absence-detection/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-02A676?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EEGNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-D%C3%A9mo%20en%20ligne-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://eeg-absence-detection.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

![ENIT](https://img.shields.io/badge/ENIT-Data%20Mining-8B5CF6?style=flat-square)
![Patients](https://img.shields.io/badge/Cohorte-19%20Patients%20%7C%2022%20Enregistrements-38BDF8?style=flat-square)
![Sampling](https://img.shields.io/badge/Fr%C3%A9quence-256%20Hz-34D399?style=flat-square)
![Validation](https://img.shields.io/badge/Validation-GroupKFold%20imbriqu%C3%A9-F43F5E?style=flat-square)

**[Aperçu](#aperçu) · [Résultats](#résultats-clés) · [Architecture](#pipeline) · [Démo & Déploiement](#démonstration-streamlit--déploiement) · [Installation](#installation--reproduction) · [Structure](#structure-du-dépôt)**

</div>

---

## Aperçu

Ce projet détecte automatiquement les **crises d'absence épileptiques** (décharges pointe-onde généralisées à ~3 Hz) à partir d'enregistrements **EEG multi-canaux**.

Il passe d'une classification **par fenêtre** à une **détection par événement** : les probabilités sont post-traitées de manière causale pour reconstruire des **intervalles temporels** cohérents avec les annotations cliniques.

> [!IMPORTANT]
> **Enjeu méthodologique central : éviter la fuite de données.**
> Avec des fenêtres de 2 s à recouvrement de 50 %, un split aléatoire fait fuiter l'information entre train et test (~0,87 de F1 optimiste). Les résultats retenus ici proviennent du protocole **P0** : filtrage amont causal (`sosfilt`), **GroupKFold par patient**, sélection du seuil et early stopping **strictement imbriqués**, et test externe évalué une seule fois.

<table>
<tr>
<td align="center" width="25%"><h3>93,9 %</h3>des crises détectées (77/82)</td>
<td align="center" width="25%"><h3>4,46 s</h3>latence causale</td>
<td align="center" width="25%"><h3>4,55 / h</h3>fausses alarmes causales</td>
<td align="center" width="25%"><h3>0,705</h3>F1 fenêtre poolé</td>
</tr>
</table>

---

## Données

| Élément | Détail |
|---|---|
| **Source** | Enregistrements EEG multi-canaux, format MATLAB MCOS (`*_0000d.mat`), lus sans MATLAB via [`src/io.py`](src/io.py) |
| **Annotations** | `Annotations MAJ.xlsx` (début / fin des crises par patient) |
| **Cohorte** | 19 patients annotés (82 crises) sur 22 enregistrements (9,23 h, dont 3 enregistrements sans crise) |
| **Montages** | 12 à 23 canaux (EEG + auxiliaires EMG / SLI / ECG) harmonisés sur **8 canaux EEG communs** |
| **Fréquence** | 256 Hz, aucune valeur manquante |
| **Déséquilibre** | **3,54 %** de fenêtres de crise vs **96,46 %** hors-crise |

> [!NOTE]
> Les données cliniques brutes ne sont **pas** incluses dans ce dépôt (voir [`data/README.md`](data/README.md)). L'application Streamlit intègre un **mode démo synthétique autonome** permettant de tester toute l'interface sans données privées.

---

## Pipeline

<p align="center">
  <img src="report/figures/07_architecture_globale.svg" alt="Architecture globale du projet P0" width="100%"/>
</p>

1. **Lecture MCOS & Cache versionné** ([`src/io.py`](src/io.py)) : extraction canal par canal des objets `timetable` MATLAB et cache `float32` versionné (`v3_causal`).
2. **Pré-traitement causal** ([`src/preprocess.py`](src/preprocess.py)) : passe-bande Butterworth 0,5–40 Hz + notch 50 Hz par `sosfilt` amorcé sur le premier échantillon (sans accès au futur).
3. **Extraction de 260 features** ([`src/features.py`](src/features.py)) : statistiques temporelles (*line length*, RMS, énergie, skewness, kurtosis), PSD / puissances de bandes (Delta, Theta, Alpha, Beta), paramètres de Hjorth, entropie de permutation, énergie en ondelettes et synchronie inter-canaux.
4. **Baseline ML vs Deep Learning** ([`src/models.py`](src/models.py), [`src/deep_learning.py`](src/deep_learning.py)) :
   - **Référence (EXP-00)** : LightGBM sur 260 features (8 canaux EEG communs).
   - **Extension DL (EXP-04)** : **EEGNet** compact (1 489 paramètres) sur signaux bruts `(8, 512)`, normalisation `FoldScaler` stricte par pli et calibration du seuil interne.
5. **Post-traitement causal & métriques événementielles** ([`src/postprocess.py`](src/postprocess.py), [`src/evaluation.py`](src/evaluation.py)) : lissage médian glissant causal, seuillage $\tau^*$, filtrage de durée minimale et appariement ±2 s.

<p align="center">
  <img src="report/figures/07_architecture_dl_eegnet.svg" alt="Architecture finale EEGNet EXP-04" width="100%"/>
</p>

---

## Résultats clés

### Validation P0 (GroupKFold 5 plis strictement imbriqué par patient)

| Expérience | Modèle | F1 fenêtre | Détection | FA/h causal | Latence causale |
|---|---|---|:---:|:---:|:---:|
| **EXP-00** | **LightGBM (260 features)** | **0,700 ± 0,121** *(0,705 poolé)* | **93,9 % (77/82)** | **4,55** | **4,46 s** |
| EXP-01 | CNN 1D temporel | 0,488 ± 0,119 | 96,3 % | 19,50 | 3,33 s |
| EXP-02 | CNN spatio-temporel | 0,527 ± 0,140 | 93,9 % | 19,93 | 2,96 s |
| EXP-03 | EEGNet (seuil fixe 0,50) | 0,522 ± 0,100 | 93,9 % | 11,48 | 1,19 s |
| **EXP-04** | **EEGNet (seuil calibré τ\* = 0,77 ± 0,15)** | **0,643 ± 0,077** | **93,9 % (77/82)** | **8,88** | **3,86 s** |

- **Décision d'architecture** : **LightGBM EXP-00** est retenu comme référence clinique (2× moins de fausses alarmes et meilleur F1 fenêtre) ; **EEGNet EXP-04** est retenu pour le monitoring embarqué (poids de 5,96 Ko, latence `3,86 s`). Détails complets dans [`report/EXPERIMENTS_LOG.md`](report/EXPERIMENTS_LOG.md) et [`report/RESULTS_SUMMARY.md`](report/RESULTS_SUMMARY.md).

---

## Démonstration Streamlit & Déploiement

**Démo en ligne :** [eeg-absence-detection.streamlit.app](https://eeg-absence-detection.streamlit.app/) *(fonctionne en mode démo synthétique autonome sans données cliniques privées)*

L'application [`app/streamlit_app.py`](app/streamlit_app.py) couvre l'ensemble du projet sur **9 onglets complets** : **Cohorte & Frise**, **Explorateur Signal & Spectrogramme**, **Comparaison inter-patients & Moyenne événementielle**, **Dataset & Corrélations**, **Modèles & Benchmarks (Classique, P0 EEGNet, CPU, Sensibilité fenêtre)**, **Démo détection & Simulateur Live**, **Explicabilité (Features & Topomap)**, **Analyse des erreurs** et **Avant / pendant la crise**.

- **Mode Démo Autonome** : en l'absence des fichiers cliniques privés, l'application génère automatiquement une cohorte synthétique (6 patients à 256 Hz avec crises ~3 Hz simulées) via [`src/demo.py`](src/demo.py).

```powershell
pip install -r requirements-demo.txt
streamlit run app/streamlit_app.py
```

### Déploiement sur Streamlit Community Cloud
1. Connecter le dépôt `chahmed12/eeg-absence-detection` sur [share.streamlit.io](https://share.streamlit.io/).
2. Définir le fichier principal sur `app/streamlit_app.py` (Python `3.11`).
3. Streamlit Cloud lit `requirements.txt` à la racine de la branche déployée : pour un déploiement léger et rapide, utiliser une branche `deploy` où `requirements-demo.txt` remplace `requirements.txt` (aucune donnée privée ni secret requis).

<p align="center">
  <img src="assets/streamlit-overview.png" width="48%" alt="Streamlit : vue d'ensemble"/>
  <img src="assets/streamlit-detection.png" width="48%" alt="Streamlit : détection annotations vs prédictions"/>
</p>

---

## Installation & reproduction

### 1. Environnement complet
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Conteneur Docker (démo Streamlit)
```bash
docker build -t eeg-absence-demo .
docker run --rm -p 8501:8501 eeg-absence-demo
```

### 3. Pipeline reproductible (`run_pipeline.py`)
Avec les données cliniques locales (`$env:EEG_DATA_DIR = "C:\chemin\vers\vos\donnees"`) :
```powershell
python run_pipeline.py --stage p0        # EXP-00..04 + export des prédictions Streamlit
python run_pipeline.py --stage verify    # Audits P1 + benchmark bout-en-bout CPU
python run_pipeline.py --stage classic   # Scripts LOPO / ablation / sensibilité fenêtre
```

### 4. Tests & Couverture
```powershell
python -m pytest tests -v --cov=src --cov-report=term-missing
```

---

## Structure du dépôt

```text
eeg-absence-detection/
├── .github/workflows/ci.yml   # CI multi-OS (Ubuntu/Windows) : Ruff, compileall, pytest + coverage
├── .streamlit/config.toml     # Thème et configuration serveur Streamlit
├── app/streamlit_app.py       # Application interactive 9 onglets (mode clinique + démo + simulateur live)
├── src/                       # Package réutilisable (io, preprocess, features, models, deep_learning, postprocess, evaluation, viz, demo)
├── scripts/                   # Scripts reproductibles du pipeline (step1 -> step6 P0)
├── tests/                     # Suite de tests unitaires, d'intégration et AppTest Streamlit
├── notebooks/                 # Notebooks pédagogiques 01–06
├── report/                    # Journaux d'expériences (EXPERIMENTS_LOG.md, RESULTS_SUMMARY.md) & figures
├── Dockerfile                 # Conteneurisation de la démo Streamlit
├── pyproject.toml             # Configuration projet, pytest, coverage & Ruff
├── requirements.txt           # Dépendances complètes
├── requirements-demo.txt      # Dépendances légères pour Streamlit Cloud / Docker
└── run_pipeline.py            # Orchestrateur CLI (stages classic, p0, verify, all)
```

---

## Limites & perspectives

- **Effectif réduit** : 19 patients annotés (22 enregistrements / 9,23 h) ; une validation externe sur cohorte publique (ex. CHB-MIT / TUH EEG) reste à mener.
- **Fausses alarmes** : `4,55 FA/h` (LightGBM) offre une détection élevée (`93,9 %`) mais reste adapté à l'aide à la relecture clinique plutôt qu'à une alarme autonome.
- **Calibration interne** : le seuil $\tau^*$ est choisi sans fuite du pli de test, mais sur métriques événementielles rétrospectives de validation interne.
- **Perspectives** : décodage temporel par CRF/HMM, évaluation multicentrique externe et export ONNX/TFLite pour EEGNet.

---

## Auteurs

**Cheikh Ahmed** · Élève ingénieur en informatique, ENIT  
[![GitHub](https://img.shields.io/badge/GitHub-chahmed12-181717?style=flat-square&logo=github)](https://github.com/chahmed12)

**Yessine Adil** · Élève ingénieur en informatique, ENIT  
[![GitHub](https://img.shields.io/badge/GitHub-YessineADIL-181717?style=flat-square&logo=github)](https://github.com/YessineADIL)

Sous licence [MIT](LICENSE)
