# Predicting Victory in High-Elo League of Legends

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Modeling-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-189AB4)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

End-to-end data cleaning, exploratory data analysis (EDA), and machine learning win prediction across **125,927 validated High-Elo League of Legends ranked matches** (Master, GrandMaster, and Challenger).

## Project Links
- **Kaggle Notebook:** [League of Legends Dataset Cleaning Project](https://www.kaggle.com/code/quangtunnguynhu/league-of-legends-dataset-cleaning-project)
- **Presentation Video:** [Watch Project Walkthrough on YouTube](https://youtu.be/HwoxOV8eONA)
- **Dataset Source:** [League of Legends Challenger Ranked Games (2020) – Kaggle](https://www.kaggle.com/datasets/gyejr95/league-of-legends-challenger-ranked-games2020)

---

## Problem Statement
In elite League of Legends solo queue, teams constantly balance fighting for kills against securing macro map objectives. This project answers two core questions:
1. **Esports Strategy:** Which tactical factors and early map objectives truly drive victory in top-tier ranked play?
2. **Live Win Analytics:** How accurately can early-game objective milestones predict match outcomes without end-game data leakage?

---

## Dataset Overview & Cleaning Pipeline

Starting from **199,925 raw Riot API match records** merged across three rank files (`Challenger`, `GrandMaster`, and `Master`, 51 columns), we identified and resolved four major data quality flaws—including cross-tier duplicates, non-ranked game modes, remakes, and logical anomalies—producing **125,927 clean ranked matches**.

| Cleaning Stage | Records Removed | Remaining Matches | Details |
| :--- | :---: | :---: | :--- |
| **Raw Merged Dataset** | — | **199,925** | Challenger (26,904), GrandMaster (65,896), Master (107,125); fixed schema typos (`gameDuraton`, `Wardkills`) |
| **Deduplication** | 54,185 | 145,740 | Removed 27.1% overlapping `gameId`s across rank files (retained highest tier: Challenger > GrandMaster > Master) |
| **Missing Value Check** | 0 | 145,740 | Verified 0 columns with null values |
| **Remake Filter** | 1,644 | 144,096 | Removed remake games (`gameDuration < 300` seconds / 5 min) |
| **Baron Logic Anomaly** | 1,218 | 142,878 | Removed impossible matches with Baron kills before 20 minutes (`gameDuration < 1200` seconds) |
| **URF / Level Anomaly** | 919 | 141,959 | Removed matches with `avgLevel > 18` or `totalLevel <= 0` |
| **Non-Ranked Filter** | 16,031 | 125,928 | Removed ARAM/Custom/Bot matches (0 wards placed or 0 jungle minions for both teams) |
| **Corrupted Match Logs** | 1 | **125,927** | Checked invalid gold/damage (`<= 0`), kill/death mismatches, win/loss sum, and first-objective conflicts |

### Final Clean Dataset Breakdown
- **Master:** 61,183 matches
- **GrandMaster:** 40,304 matches
- **Challenger:** 24,440 matches
- **Target Balance:** Blue Team Win Rate = **49.42%** (well-balanced binary classification target)

### Feature Engineering & Leakage Control
- Engineered `gameDuration_min`, `duration_group` (`< 20 min`, `20–30 min`, `30–40 min`, `> 40 min`), `totalWardsPlaced`, and 11 Blue-minus-Red team difference features.
- **Strict Leakage Prevention:** Excluded `First Inhibitor` (92.73% win rate) and end-game totals from the early-objective models to ensure realistic early-game prediction.

---

## Key Exploratory Insights

1. **First Tower Marks the Turning Point:** Compared to the 49.42% baseline, securing **First Tower** boosts win rate to **72.84%** (+23.4% lift), while **First Baron** acts as a mid-game closer at **82.70%**. By contrast, **First Blood** (60.07%) and **First Dragon** (66.12%) offer smaller standalone advantages.
2. **Vision Control Separates Challenger Play:** Match pace remains nearly identical across tiers (**24.5–24.9 min** average duration), but Challenger players place **+15.9% more wards per match** than Master players (**128.1 vs. 110.5 wards**).
3. **Map Objectives Outweigh Raw Kills:** Winning teams hold massive relative advantages in **Tower Kills (+273.4%)**, **Dragon Kills (+141.3%)**, and **Objective Damage (+129.5%)**, far outpacing raw **Champion Kills (+67.7%)**.
4. **Gold & Level Leads Correlate Most Strongly with Victory:** The highest Pearson correlations with Blue Team victory are **Gold Diff ($r = 0.91$)**, **Avg Level Diff ($r = 0.90$)**, **Tower Diff ($r = 0.87$)**, and **Kill Diff ($r = 0.85$)**.

---

## Machine Learning Results

We evaluated three classifiers (**Logistic Regression**, **Random Forest**, and **XGBoost**) using an **80/20 stratified train/test split** across two strictly separated feature scenarios:
- **Early Objectives (5 features):** `First Blood`, `First Tower`, `First Dragon`, `First Baron`, `Rank Tier`
- **Full-Match Gameplay Stats (11 team-diff features):** Gold, Avg Level, Towers, Kills, Objective Damage, Champion Damage, Dragons, Barons, Minions (CS), Wards Cleared, and Wards Placed

| Scenario | Model | Accuracy (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Early Objectives (5 features)** | Logistic Regression | 82.97% | 82.85% | 88.60% |
| **Early Objectives (5 features)** | Random Forest | 85.08% | 84.96% | 90.08% |
| **Early Objectives (5 features)** | **XGBoost** | **85.08%** | **84.95%** | **90.09%** |
| **Full-Match Stats (11 features)** | Logistic Regression | 99.18% | 99.17% | 99.94% |
| **Full-Match Stats (11 features)** | Random Forest | 99.15% | 99.14% | 99.94% |
| **Full-Match Stats (11 features)** | **XGBoost** | **99.23%** | **99.22%** | **99.94%** |

### Model & Feature Importance Takeaways
- Tree ensembles (**XGBoost** and **Random Forest**) outperform Logistic Regression by **+2.1% accuracy** on early objectives (**85.08% accuracy**, **90.09% ROC-AUC**), capturing non-linear interactions between map milestones.
- In XGBoost feature importance, **First Tower (57.3%)** and **First Baron (38.5%)** drive **95.8%** of early-game predictive weight (while **Rank Tier** contributes **0.0%**).
- Across full-match stats, **Gold Diff** captures **95.1%** of total feature importance, followed by Avg Level Diff (2.0%) and Tower Diff (1.3%).

---

## Visual Highlights

### 1. Win Rate by First Major Objectives
![Win Rate When Securing First Major Objectives](Pictures%20for%20presentation/chart1_first_objectives.png)

### 2. Tactical Comparison Across High-Elo Ranks
![Rank Tier Comparison](Pictures%20for%20presentation/chart2_rank_comparison.png)

### 3. Winning vs. Losing Team Stats & Feature Correlations
![Winner Advantage](Pictures%20for%20presentation/chart3_winner_advantage.png)
![Feature Correlations](Pictures%20for%20presentation/chart4_feature_correlation.png)

### 4. Win Prediction Model Comparison
![Model Accuracy Comparison](Pictures%20for%20presentation/chart5_model_comparison.png)

---

## Limitations & Future Roadmap

### Limitations
- **End-Game Totals:** The dataset lacks 10-minute or minute-by-minute gold/XP snapshots.
- **No Draft Data:** Champion picks, bans, team compositions, and lane matchups are not included.
- **2020 Patch Meta:** Match records pre-date newer map objectives and season changes.

### Next Steps
- **Riot Timeline API:** Collect minute-by-minute live match snapshots for true real-time win probability forecasting.
- **Draft Features:** Incorporate champion synergies, counter-matchups, and role scaling.
- **SHAP Explainability:** Build explainable post-game and live coaching dashboards.

---

## Repository Structure
```text
├── league-of-legends-dataset-cleaning-project.ipynb     # Full cleaning, EDA & ML notebook
├── lol_high_elo_sample.csv                              # 200-row sample for instant preview on GitHub
├── lol_high_elo_cleaned.csv                             # Full cleaned dataset (125,927 matches; click "View raw" to download)
├── Predicting_Victory_in_High_Elo_LoL (Tuan & Tri).pptx # Presentation slides
└── Pictures for presentation/                           # Exported charts and visuals
```

## How to Run
1. Open and run the notebook directly on [Kaggle](https://www.kaggle.com/code/quangtunnguynhu/league-of-legends-dataset-cleaning-project), or clone this repository locally:
   ```bash
git clone https://github.com/QTuanLovesCode/LoL-High-Elo-Data-Cleaning-Project.git[https://(https://github.com/QTuanLovesCode/LoL-High-Elo-Data-Cleaning-Project.git)
   cd LoL-High-Elo-Data-Cleaning-Project
   ```
2. Install the required Python libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
3. Launch `league-of-legends-dataset-cleaning-project.ipynb` in Jupyter Notebook or VS Code.

---

## Authors & Contributions
**School of Computing – University of Eastern Finland (UEF)**
- **Nguyen Huu Quang Tuan** ([@QTuanLovesCode](https://github.com/QTuanLovesCode)) — Data cleaning & exploratory analytics
- **Dang Dinh Tri** ([@dangdinhtri030508-oss](https://github.com/dangdinhtri030508-oss)) — ML modeling & strategic evaluation
