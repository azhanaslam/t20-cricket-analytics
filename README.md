# T20 Cricket Analytics Platform

MSc Data Science dissertation project at Heriot-Watt University, Edinburgh (2026), supervised by Dr. Pierre Le Bras.

An end-to-end analytics pipeline built on **1,220 IPL matches (289,914 deliveries)**. It predicts match outcomes, models individual player performance, selects an optimal playing XI and groups players into role-based clusters. It also tests whether weather and dew conditions measurably improve prediction.

## Key results

### Win probability (match level)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **79.35%** | **0.785** | **0.882** |
| Random Forest | 76.72% | 0.760 | 0.857 |
| XGBoost | 74.70% | 0.749 | 0.849 |

- 5-fold cross-validation mean accuracy (Logistic Regression): **75.99% (±1.1%)**
- Benchmark: Chakraborty et al. (2024) report 84.06%

### Does weather matter?

Weather and dew features (temperature, humidity, dew point, a custom **dew probability score**) were engineered and tested formally:

- **Win probability:** adding weather features gave +0.81% accuracy on a single split. A paired t-test across 5-fold CV scores found this was **not statistically significant (p = 0.837)**.
- **Player performance:** OLS regression showed career average, team form, venue average, strike-rate form and opposition strength were significant (p < 0.05). Dew probability (p = 0.98), temperature and humidity were not.

The conclusion: weather and dew add no reliable predictive value at either level in this dataset. This negative result is reported rather than hidden behind the single-split gain.

### Player performance (runs per innings)

Random Forest: MAE 14.44, RMSE 19.27, R² 0.176. XGBoost performed similarly (R² 0.162). The low R² reflects how hard individual T20 innings are to predict.

### Team selection and player clustering

- **Team selection:** linear programming (PuLP) picks the best XI from a squad under role constraints, using MinMax-normalised batting and bowling scores. The player pool has 449 players: 157 batters, 107 bowlers and 185 all-rounders.
- **Clustering:** K-Means with k = 4, chosen using the Elbow method and Silhouette scores (silhouette 0.415). It was cross-checked against hierarchical clustering (0.406) and visualised with PCA.

![Player clusters](data/processed/cluster_plot.png)

## Pipeline

| Notebook | Stage |
|---|---|
| `01_data_exploration` | Parse Cricsheet JSON into a delivery-level dataset |
| `02_preprocessing` | Clean the data and build batter, bowler and match summaries |
| `03_weather_integration` | Pull historical weather per match from the Open-Meteo Archive API |
| `04_feature_engineering` | Build 38 features: form, venue, head-to-head (player and team), phase metrics, opposition strength and dew |
| `05_player_performance` | Train RF and XGBoost regressors, then run OLS significance testing |
| `06_win_probability` | Compare LR, RF and XGBoost, run CV and a paired t-test on the weather impact |
| `07_team_selection` | Pick the optimal XI with PuLP linear programming |
| `08_player_clustering` | Run K-Means and hierarchical clustering with PCA |

Trained models are saved in `models/`, and plots and test results in `data/processed/`.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, SciPy, PuLP, Matplotlib, seaborn, Jupyter

## Running it

```bash
git clone https://github.com/azhanaslam/t20-cricket-analytics.git
cd t20-cricket-analytics
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Run the notebooks in order, from `01` to `08`. Intermediate CSVs are generated into `data/processed/` and are not tracked in git. Notebook `03` calls the Open-Meteo API, which needs no API key.

## Data

Ball-by-ball IPL data comes from [Cricsheet](https://cricsheet.org/), and weather data from [Open-Meteo](https://open-meteo.com/). Many thanks to both projects for making their data freely available.

## Author

**Azhan Aslam**, MSc Data Science, Heriot-Watt University
[LinkedIn](https://www.linkedin.com/in/azhan-aslam-b3908225a)
