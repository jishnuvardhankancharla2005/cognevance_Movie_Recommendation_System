<div align="center">

![CineMatch Animated Banner](assets/banner.svg)

<p>
  <strong>Hybrid Collaborative-Filtering Movie Recommender &amp; Offline Glass Analytics Dashboard on MovieLens 1M</strong>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-animated-architecture">Architecture</a> •
  <a href="#-animated-data-visualisations--benchmarks">Visualisations &amp; Benchmarks</a> •
  <a href="#-dashboard-views">Dashboard</a> •
  <a href="#-project-structure">Structure</a>
</p>

</div>

---

## ✨ Overview

**CineMatch** cleans and models **1,000,209 ratings** across **6,040 viewers** and **3,706 movies** from the MovieLens 1M dataset (`95.53%` matrix sparsity), combines **Item-Based Collaborative Filtering (kNN)** with **Alternating Least Squares (ALS)** matrix factorisation, and serves an interactive, zero-dependency offline glassmorphism dashboard (`22` charts across `7` views).

- **Offline-first & self-contained:** Pre-bundled `dashboard/chart.umd.js` and `dashboard/data.js` work directly via `start.bat` (or by opening `dashboard/index.html`).
- **Transparent recommendations:** Inspect any of the **6,040 viewers**, filter top-20 picks by genre, and click any poster to see *why* it was recommended (linked liked titles, favourite genres, or latent taste discovery).
- **Rigorous validation:** 80/10/10 split (`800,167` train / `100,021` validation / `100,021` test) with hyperparameters and serving rank weights tuned strictly on validation data before untouched test evaluation.

---

## 🚀 Quick Start

### Windows (Recommended)

Double-click **`start.bat`** or run from a terminal:

```bat
:: Start the local dashboard server (default http://localhost:8000) and open your browser
start.bat

:: Optional flags: custom port, headless mode, or full ML pipeline rebuild
start.bat 8080
start.bat --no-browser
start.bat --rebuild

:: Stop the background server cleanly
stop.bat
```

- `start.bat` locates Python 3, tracks the detached server via `.cinematch.pid`, automatically runs the training/export pipeline if `dashboard/data.js` is missing, verifies `http://127.0.0.1:<port>/` is serving, and opens the dashboard.
- `stop.bat` terminates the tracked server process (with a port-listener fallback) and removes `.cinematch.pid` and `.cinematch.port`.

### Manual Pipeline Re-Run

```bash
pip install -r requirements.txt

python src/train_eval.py   # Stage 1: clean, 80/10/10 split, tune kNN/ALS/hybrid, evaluate test set -> outputs/stage1.json
python src/rank_tune.py    # Tune serving bias weight (alpha) on validation split -> outputs/rank_tuning.json
python src/export.py       # Stage 2: EDA + refit on all 1,000,209 ratings -> outputs/* & dashboard/data.js
```

---

## 🏗 Animated Architecture

![CineMatch Animated System Architecture](assets/architecture.svg)

| Stage / Component | File | Responsibility |
|---|---|---|
| **Core Library** | `src/cf.py` | `load_clean()` parses `.dat` files, validates `1–5` ratings, normalises `"Godfather, The"` titles, extracts release years; implements `fit_baseline`, `fit_itemknn`, `pred_itemknn`, `fit_als`, `rmse_mae`, `rank_metrics`. |
| **Stage 1: Train & Eval** | `src/train_eval.py` | 80/10/10 split; tunes Item-kNN (`k=150, shrink=100`) and ALS (`k=100, λ=25`); learns hybrid blend (`40% ALS + 60% kNN`); evaluates all candidates on the held-out test set → `outputs/stage1.json`. |
| **Rank Tuning** | `src/rank_tune.py` | Sweeps serving score `personal_residual + α · item_bias` across `α ∈ {0, 0.25, 0.5, 1.0, 1.5}` on validation; selects `α = 0.25` to maximise top-10 Hit-Rate & NDCG while preserving catalogue coverage. |
| **Stage 2: EDA & Export** | `src/export.py` | Computes genre, demographic, temporal, and Bayesian-weighted statistics; refits models on all `1,000,209` ratings; builds top-20 recs per user (`≥30` rating support) and top-8 similar movies; exports CSVs, JSON, and `dashboard/data.js`. |
| **Glass Dashboard** | `dashboard/index.html` | Single-page glassmorphic UI with bundled `chart.umd.js` (`v4.4.1`) and `data.js` rendering 7 interactive views and 22 charts. |
| **Lifecycle Scripts** | `start.bat`, `stop.bat` | Detached local HTTP server launcher (`http.server` bound to `127.0.0.1`), PID/port lifecycle tracking, and log capture (`outputs/server.log`). |

---

## 📊 Animated Data Visualisations & Benchmarks

### 1. Model Benchmarks, Rating Distribution & Rank Tuning

![CineMatch Animated Model Benchmarks](assets/metrics_viz.svg)

### 2. Genres & Release Decades Explorer

![CineMatch Animated Genres and Decades Visualisation](assets/genres_trends_viz.svg)

### 3. Audience Demographics & Accuracy-vs-Coverage Trade-Off

![CineMatch Animated Audience and Coverage Visualisation](assets/audience_viz.svg)

### Test-Set Results (`100,021` Held-Out Ratings)

> Relevance definition for Top-10 ranking: a held-out unseen movie rated **4–5★**, restricted to eligible movies with **≥ 30 ratings**.

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | Hit-rate@10 ↑ | NDCG@10 ↑ | Coverage ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global mean | 1.116 | 0.933 | 0.004 | 0.004 | 4.2% | 0.005 | 12.7% |
| Baseline (`user + item bias`) | 0.908 | 0.718 | 0.027 | 0.031 | 21.1% | 0.033 | 1.3% |
| Item-based CF (`kNN`, k=150, shrink=100) | 0.854 | 0.666 | 0.025 | 0.019 | 17.4% | 0.029 | **50.6%** |
| Matrix Factorisation (`ALS`, k=100, λ=25) | 0.860 | 0.675 | 0.051 | 0.051 | 32.5% | 0.071 | 9.5% |
| Hybrid (`40% ALS + 60% kNN`) | **0.849** | **0.664** | 0.039 | 0.034 | 25.5% | 0.048 | 30.2% |
| **Final Recommender** *(ALS-ranked `α=0.25`, hybrid-scored)* | **0.849** | **0.664** | **0.069** | **0.077** | **42.6%** | **0.094** | 19.1% |
| Popularity *(non-personalised)* | – | – | 0.077 | 0.086 | 44.8% | 0.101 | 1.9% |

**Why the hybrid serving strategy works:**
- **Rating accuracy:** Blending `40% ALS + 60% Item-kNN` achieves the lowest prediction error (**0.849 RMSE**, **0.664 MAE**).
- **Ranking quality vs. diversity:** Adding a calibrated item-bias nudge (`α = 0.25`) to ALS latent scores lifts validation Hit-rate@10 from `35.1%` to `41.9%` (`42.6%` on test) while covering **19.1%** of the catalogue — **10×** more than non-personalised popularity (`1.9%`).

---

## 🖥 Dashboard Views

| View | Highlights |
|---|---|
| **Overview** | KPI counters (`1,000,209` ratings, `6,040` viewers, `3,706` movies, `3.58★` mean, `95.53%` sparsity), 1–5★ distribution, most-rated & Bayesian top-rated lists, user activity buckets. |
| **Recommender** | Select any viewer (`1–6040`) or randomise by gender/age; view favourite genres, top-rated history, genre mix doughnut, filterable top-12 posters, and an explainability drawer. |
| **Movie Explorer** | Live title search across movies with `≥30` ratings; displays raw mean vs. Bayesian weighted score and top-8 adjusted-cosine look-alikes. |
| **Genres** | Ratings volume & mean score by genre, age × genre heatmap, catalogue share vs. rating attention, and gender viewing splits. |
| **Trends** | Monthly activity & average rating (`2000–2003`), release decade breakdown, UTC hourly activity, day-of-week patterns, and popularity-vs-quality scatter. |
| **Audience** | Viewer gender split, age-group distribution vs. mean score, and occupation volume/rating breakdown across 21 categories. |
| **Model Performance** | Full held-out test metrics table, RMSE & Top-10 Hit-rate/NDCG comparison charts, and a 7-step methodology walkthrough. |

---

## 📁 Project Structure

```text
CineMatch_Movie_Recommender/
├── assets/
│   ├── banner.svg                 # Animated hero banner
│   ├── architecture.svg           # Animated 2-stage pipeline & serving architecture
│   ├── metrics_viz.svg            # Animated test benchmark, rating dist & alpha tuning
│   ├── genres_trends_viz.svg      # Animated genre volume/quality & decade trend charts
│   └── audience_viz.svg           # Animated demographics & coverage trade-off scatter
├── dashboard/
│   ├── index.html                 # Offline glassmorphic dashboard (7 views, 22 charts)
│   ├── chart.umd.js               # Bundled Chart.js v4.4.1
│   └── data.js                    # Pre-generated window.DATA payload
├── data/
│   └── ml-1m/                     # MovieLens 1M source files (movies.dat, ratings.dat, users.dat)
├── outputs/
│   ├── clean_ratings.csv          # Cleaned interactions (1,000,209 rows)
│   ├── model_comparison.csv       # Held-out test metrics summary
│   ├── recommendations_top10.csv  # Top-10 personalised picks for all 6,040 viewers
│   ├── dashboard_data.json        # Full dashboard JSON payload
│   ├── stage1.json                # Hyperparameters, split counts, and test metrics
│   ├── rank_tuning.json           # Validation alpha-sweep results
│   └── train_log.txt              # Training run log
├── src/
│   ├── cf.py                      # Data cleaning + Baseline, Item-kNN, ALS & evaluation metrics
│   ├── train_eval.py              # Stage 1: hyperparameter tuning & test evaluation
│   ├── rank_tune.py               # Serving ranker alpha tuning on validation split
│   └── export.py                  # Stage 2: EDA, full refit & dashboard/CSV export
├── start.bat                      # Windows launcher (starts detached server + opens dashboard)
├── stop.bat                       # Windows shutdown script (stops server + cleans PID files)
├── requirements.txt               # numpy, pandas, scipy
├── LICENSE                        # MIT License
└── README.md
```

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for full details.

