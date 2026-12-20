# Air Quality Index (AQI) & Pollution Trend Analysis

An end-to-end environmental data science and time series forecasting platform analyzing **72,275 daily ambient air quality observations** across **26 Indian cities** spanning **10 years (2015–2024)**, built on Central Pollution Control Board (CPCB) monitoring data and presented through a light-themed interactive Streamlit dashboard.

---

## Key Features

- **Automated ELT Pipeline & SQLite Warehouse (`src/etl_pipeline.py`):**
  - Extracts 2015–2024 CPCB daily pollutant observations from `data/city_day.csv`.
  - Applies city-grouped linear interpolation with backward/forward fill, enforces CPCB breakpoint sub-index calibration (resolving historical CO sensor scaling anomalies in Ahmedabad), and materializes `Year`, `Month`, `DayOfWeek`, and `Season` dimensions.
  - Loads clean records into `data/aqi_warehouse.db` with composite B-tree indexes on `(City, Date)`, `(City, Year)`, `(City, Season)`, and `(Date)`.
- **Inferential Statistics & Hypothesis Testing (`src/statistical_tests.py`):**
  - Computes central tendency, dispersion (IQR, variance, standard deviation, skewness), and 95% Student's *t* confidence intervals.
  - Runs two-sample Welch's *t*-tests comparing Winter vs. Summer AQI, Chi-square tests of independence across cities and AQI severity buckets, and Normal/Exponential/Log-Normal distribution fits.
- **Linear Algebra & Dimensionality Reduction (`src/linear_algebra_ops.py`):**
  - Computes pollutant covariance and correlation matrices, eigen-decomposition, Singular Value Decomposition ($X = U \Sigma V^T$) for 2D PCA sensor projections, Frobenius norms, LU/QR block decompositions, and closed-form Ordinary Least Squares (OLS).
- **Custom Gradient Descent from Scratch (`src/optimizer.py`):**
  - Pure-NumPy implementations of Batch Gradient Descent (BGD), Mini-Batch Gradient Descent ($B=32$), and Stochastic Gradient Descent (SGD) minimizing Mean Squared Error (MSE) with per-epoch loss tracking.
- **Time Series Diagnostics & Forecasting (`src/time_series_models.py`):**
  - Runs Augmented Dickey-Fuller (ADF) stationarity tests and ACF/PACF analysis.
  - Benchmarks **ARIMA(1,1,1)**, **SARIMA(1,1,1)×(1,1,1,7)**, and **Holt-Winters** exponential smoothing on 30-day out-of-sample forecast horizons using MAE, RMSE, and AIC.
- **Dual-Portal Streamlit Dashboard (`app/dashboard.py`):**
  - **City-Level Analysis & Forecasting:** Historical trajectories (7-day moving average or raw daily views), seasonal SQLite OLAP slicing, hypothesis testing, SVD/PCA & optimization plots, 30-day forecasts, and a **Methodology & Math** reference lab with live significance-level testing.
  - **National & Cross-City Comparison:** National KPI summary, Top 5 Most Polluted & Cleanest cities, $\text{PM}_{2.5}$ vs. $\text{PM}_{10}$ comparison, interactive head-to-head city duel, and full 26-city leaderboard.

---

## Project Structure

```text
├── .streamlit/
│   └── config.toml                              # Light theme & server configuration
├── app/
│   └── dashboard.py                             # Dual-portal Streamlit analytics app
├── data/
│   └── city_day.csv                             # Calibrated CPCB daily dataset (2015–2024, 26 cities)
├── docs/
│   └── Project_Report.md                        # Full technical report & empirical findings
├── src/
│   ├── data_generator.py                        # Synthetic CPCB-style fallback generator
│   ├── download_kaggle_dataset.py               # Base CPCB CSV downloader (2015–2020)
│   ├── etl_pipeline.py                          # ELT pipeline & SQLite warehouse builder
│   ├── linear_algebra_ops.py                    # Covariance, SVD/PCA, LU/QR, closed-form OLS
│   ├── optimizer.py                             # Batch, Mini-Batch & Stochastic GD from scratch
│   ├── preprocessing.py                         # Min-Max, Z-score, L2 norm, encoding & integrity checks
│   ├── statistical_tests.py                     # Summary stats, 95% CI, Welch t-test, Chi-square
│   ├── time_series_models.py                    # ADF test, ACF/PACF, ARIMA, SARIMA, Holt-Winters
│   └── update_dataset_2024.py                   # Ahmedabad CO calibration & 2020–2024 extension
├── AQI_Pollution_Trend_Analysis_Presentation.pptx
├── requirements.txt
├── run_dashboard.bat                            # Windows launcher (auto-triggers setup if needed)
├── setup_and_run.ps1                            # Automated setup, verification & launch script
└── README.md
```

> **Note:** `data/aqi_warehouse.db` is intentionally excluded from version control via `.gitignore` and is automatically generated from `data/city_day.csv` the first time you run the dashboard or `src/etl_pipeline.py`.

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/mnthn04/AQI-Pollution-Trend-Analysis.git
cd AQI-Pollution-Trend-Analysis
```

### 2. Option A — Automated Setup, Verification & Launch (Windows, Recommended)

Run [`setup_and_run.ps1`](setup_and_run.ps1) right after cloning (or double-click [`run_dashboard.bat`](run_dashboard.bat)):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1
```

What it does automatically (and safely re-checks on every run):
1. Verifies Python 3.9+ is installed on your system.
2. Creates `.\venv` if missing (or verifies the existing virtual environment).
3. Verifies every dependency in `requirements.txt` and installs any missing or outdated packages.
4. Verifies `data\city_day.csv` is present (downloading and calibrating it if missing).
5. Verifies `data\aqi_warehouse.db` exists and contains populated records (running `src\etl_pipeline.py` automatically if missing or incomplete).
6. Checks `app\dashboard.py` syntax and launches the Streamlit dashboard via [`run_dashboard.bat`](run_dashboard.bat).

> **Tip:** To run all environment and database checks without starting the server, pass `-VerifyOnly`:
> ```powershell
> powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1 -VerifyOnly
> ```

---

### 3. Option B — Manual Setup (Windows / macOS / Linux)

#### Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### Build the SQLite Data Warehouse (Optional)

`app/dashboard.py` builds `data/aqi_warehouse.db` automatically if missing, or you can run the ELT pipeline explicitly:

```bash
python src/etl_pipeline.py
```

#### Launch the Dashboard

```bash
streamlit run app/dashboard.py
```

On Windows, you can also run `run_dashboard.bat` directly.

---

## Dataset & Calibration Summary

- **Records:** `72,275` daily observations (`2015-01-01` to `2024-12-31`)
- **Cities:** `26` Indian urban centers (Delhi, Patna, Gurugram, Lucknow, Ahmedabad, Kolkata, Mumbai, Hyderabad, Bengaluru, Chennai, Jaipur, Chandigarh, Thiruvananthapuram, Aizawl, Shillong, and more)
- **Attributes (16):** `City`, `Date`, `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`, `AQI`, `AQI_Bucket`
- **CPCB AQI Scale:** Good (`0–50`), Satisfactory (`51–100`), Moderate (`101–200`), Poor (`201–300`), Very Poor (`301–400`), Severe (`401–500`)

### Selected Pan-India Benchmarks (2015–2024)

| City | 10-Year Mean AQI | Winter Mean AQI | Summer Mean AQI | National Rank |
| :--- | :---: | :---: | :---: | :---: |
| **Delhi** | 254.3 | 408.7 | 185.3 | #1 (Most Polluted) |
| **Patna** | 230.6 | 384.7 | 155.2 | #2 |
| **Gurugram** | 230.5 | 351.9 | 179.1 | #3 |
| **Lucknow** | 219.1 | 363.4 | 160.5 | #4 |
| **Ahmedabad** | 156.6 | 199.5 | 146.3 | #5 |
| **Kolkata** | 124.5 | 207.9 | 86.2 | #10 |
| **Mumbai** | 88.3 | 113.5 | 79.1 | #21 |
| **Bengaluru** | 85.8 | 99.4 | 84.5 | #22 |
| **Aizawl** | 40.3 | 48.3 | 40.7 | #26 (Cleanest Overall) |

---

## Documentation

- **Technical Report:** [`docs/Project_Report.md`](docs/Project_Report.md)
- **Presentation Deck:** [`AQI_Pollution_Trend_Analysis_Presentation.pptx`](AQI_Pollution_Trend_Analysis_Presentation.pptx)

---

## Tech Stack

- **Frontend & Visualization:** Streamlit, Plotly
- **Data Engineering:** Pandas, NumPy, SQLite
- **Statistics & Linear Algebra:** SciPy, NumPy
- **Machine Learning & Time Series:** Scikit-learn, Statsmodels

