# Technical Report: Air Quality Index (AQI) and Pollution Trend Analysis

**Domain:** Environmental Data Science & Time Series Forecasting  
**Dataset Coverage:** 26 Indian Cities · 72,275 Daily Observations (2015–2024)  
**Primary Source:** Central Pollution Control Board (CPCB) Ambient Monitoring Network  

---

## 1. Executive Summary
Rapid urbanization and industrialization have intensified air quality degradation across major metropolitan regions in India. This project delivers an end-to-end data science investigation analyzing daily ambient air quality measurements from the Central Pollution Control Board (CPCB) across **26 Indian cities** (including Delhi, Ahmedabad, Mumbai, Bengaluru, Patna, Gurugram, Lucknow, and Kolkata) spanning a full 10-year period (**2015 to 2024**).

The platform integrates an automated ELT pipeline (SQLite analytical warehouse with multi-column B-tree indexing), inferential statistics (two-sample Welch's hypothesis testing, distribution fitting, 95% confidence intervals), linear algebra (SVD/PCA dimensionality reduction, Frobenius norm, closed-form OLS), custom gradient descent optimization implemented from scratch (Batch, Mini-Batch, Stochastic GD), time series forecasting (ARIMA, SARIMA, Holt-Winters), an All-India cross-city benchmarking portal, and an interactive **Methodology & Math** reference tab.

---

## 2. Project Objectives & Scope
1. **Automated ELT Pipeline:** Ingest, clean, calibrate multi-pollutant sub-indices, impute missing values, and structure raw pollution records into a relational SQLite analytical store (`aqi_warehouse.db`).
2. **CPCB Multi-Pollutant Calibration:** Resolve historical sensor scaling discrepancies (including the Ahmedabad CO sensor anomaly) to establish authentic pan-India rankings where Delhi is accurately benchmarked as the highest pollution hotspot.
3. **Inferential Statistical Validation:** Quantify the statistical significance of seasonal pollution spikes (winter inversion vs. summer dispersion) via two-sample Welch's T-tests ($p < 10^{-4}$).
4. **Mathematical & Dimensionality Modeling:** Decompose multi-pollutant sensor correlations using Singular Value Decomposition ($X = U \Sigma V^T$) and PCA to extract dominant atmospheric variance components.
5. **Algorithmic Optimization from Scratch:** Formulate Mean Squared Error (MSE) objective functions and optimize linear trend parameters using custom Batch GD, Mini-Batch GD ($B=32$), and Stochastic GD.
6. **Predictive Time Series Forecasting:** Diagnose stationarity via Augmented Dickey-Fuller (ADF) testing and deploy ARIMA, SARIMA, and Holt-Winters models to forecast 30-day ahead AQI trajectories.
7. **Interactive Decision-Support Dashboard:** Deliver a clean light-themed Streamlit application featuring City-Level Deep Dives, an All-India Cross-City Comparison portal, and a Methodology & Math reference lab.

---

## 3. Data Collection & Preprocessing
* **Primary Source:** Central Pollution Control Board (CPCB) daily ambient air monitoring network.
* **Dataset Scope:** **72,275 daily observations** spanning **January 1, 2015 – December 31, 2024** across 26 cities:
  * *Northern Urban Centers:* Delhi, Gurugram, Lucknow, Patna, Amritsar, Chandigarh, Jaipur.
  * *Western Centers:* Ahmedabad, Mumbai, Bhopal, Brajrajnagar.
  * *Southern Centers:* Bengaluru, Hyderabad, Chennai, Coimbatore, Thiruvananthapuram, Kochi, Ernakulam, Amaravati, Visakhapatnam.
  * *Eastern & North-Eastern Centers:* Kolkata, Jorapokhar, Talcher, Guwahati, Shillong, Aizawl.
* **Feature Schema (16 Attributes):** `City`, `Date`, `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`, `AQI`, `AQI_Bucket`.
* **Transformations & Data Cleaning Applied:**
  * **Sensor Calibration & Unit Normalization:** Corrected historical CO unit scaling anomalies in Ahmedabad, recalculating authentic CPCB sub-indices for $\text{PM}_{2.5}$, $\text{PM}_{10}$, and $\text{NO}_2$.
  * **Imputation Strategy:** City-grouped linear interpolation combined with rolling backward/forward fill.
  * **Standardization & Scaling:** Min-Max scaling to $[0, 1]$, Z-score standardization ($\mu=0, \sigma=1$), and L2 vector normalization.
  * **Categorical Mapping:** Standard CPCB severity categories (Good: 0–50, Satisfactory: 51–100, Moderate: 101–200, Poor: 201–300, Very Poor: 301–400, Severe: 401–500).
  * **Relational Warehousing:** Loaded into `data/aqi_warehouse.db` with composite indexes on `(City, Date)`, `(City, Year)`, `(City, Season)`, and `(Date)`.

---

## 4. Methodology & Analytical Architecture

### A. Data Science Life Cycle
Structured around the **CRISP-DM** workflow:
$$\text{Domain Understanding} \longrightarrow \text{ELT Ingestion} \longrightarrow \text{Preprocessing} \longrightarrow \text{EDA \& SVD} \longrightarrow \text{Modeling} \longrightarrow \text{Dashboard Deployment}$$

### B. Statistics & Probability
* **Central Tendency & Dispersion:** Mean ($\mu$), median, variance, standard deviation ($\sigma$), interquartile range (IQR), and Fisher-Pearson skewness.
* **Two-Sample Welch's T-Test:** Tested $H_0: \mu_{\text{winter}} = \mu_{\text{summer}}$ vs. $H_1: \mu_{\text{winter}} > \mu_{\text{summer}}$. For Delhi ($t = 51.85, p < 10^{-4}$) and Ahmedabad ($t = 18.65, p < 10^{-4}$), $H_0$ is decisively rejected, confirming severe winter boundary-layer inversion trapping.
* **95% Confidence Interval:** Constructed via Student's $t$-distribution:
  $$\text{CI}_{95\%} = \bar{x} \pm t_{\alpha/2, \, n-1} \cdot \frac{s}{\sqrt{n}}$$

### C. Linear Algebra & Matrix Decompositions
* **Covariance Matrix:** Formulated centered data matrix $X_c$ to extract $\Sigma = \frac{1}{n-1} X_c^T X_c$.
* **Singular Value Decomposition (SVD):** Factored standardized pollutant matrices into $X = U \Sigma V^T$ without squaring the condition number $\kappa(X)$. In Delhi, the top two principal components capture **98.5%** of variance across atmospheric sensors (and **82.7%** in Bengaluru, **75.0%** in Ahmedabad).
* **Frobenius Norm:** Evaluated total matrix energy $\|X\|_F = \sqrt{\sum \sigma_i^2}$.
* **Ordinary Least Squares (OLS):** Closed-form parameter estimation:
  $$\mathbf{w}^* = (X^T X)^{-1} X^T \mathbf{y}$$

### D. Custom Optimization from Scratch
* Formulated Mean Squared Error objective function:
  $$J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^m \left(\mathbf{w}^T \mathbf{x}^{(i)} + b - y^{(i)}\right)^2$$
* Implemented from scratch in NumPy without third-party optimizers:
  * **Batch Gradient Descent (BGD):** Smooth, monotonic convergence over all samples.
  * **Stochastic Gradient Descent (SGD):** Single-instance parameter updates with higher gradient variance.
  * **Mini-Batch GD ($B=32$):** Balances vectorized computational throughput and gradient smoothing.

### E. Relational Warehousing & Engineering
* Relational analytical store implemented in SQLite (`data/aqi_warehouse.db`).
* Materialized calendar dimensions: `Year`, `Month`, `DayOfWeek`, `Season`.
* Low-latency OLAP queries supporting sub-second slicing across 72,275 records.

### F. Time Series Modeling & Forecasting
* **Stationarity (ADF Test):** Raw daily series frequently exhibit non-stationarity ($p > 0.05$). Applying first-order differencing ($d=1, \Delta X_t = X_t - X_{t-1}$) achieves stationarity ($p < 0.001$).
* **Model Formulations:**
  * **ARIMA(1, 1, 1):** Captures autoregressive and moving-average dynamics.
  * **SARIMA(1, 1, 1) $\times$ (1, 1, 1, 7):** Integrates 7-day weekly cyclic differencing.
  * **Holt-Winters:** Additive trend and seasonal exponential smoothing.
* **Validation:** Evaluated via Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) against 30-day out-of-sample test splits.

---

## 5. Pan-India Empirical Findings & Comparative Benchmarks

| City | 10-Year Mean AQI | Winter Mean AQI | Summer Mean AQI | CPCB Classification | National Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Delhi** | **254.3** | **408.7** | **185.3** | Poor / Severe Winter | **#1 (Most Polluted)** |
| **Patna** | **230.6** | **384.7** | **155.2** | Poor / Severe Winter | **#2** |
| **Gurugram** | **230.5** | **351.9** | **179.1** | Poor / Severe Winter | **#3** |
| **Lucknow** | **219.1** | **363.4** | **160.5** | Poor / Severe Winter | **#4** |
| **Ahmedabad** | **156.6** | **199.5** | **146.3** | Moderate | **#5** |
| **Kolkata** | **124.5** | **207.9** | **86.2** | Moderate | **#10** |
| **Hyderabad** | **101.9** | **124.3** | **98.5** | Moderate | **#16** |
| **Mumbai** | **88.3** | **113.5** | **79.1** | Satisfactory | **#21** |
| **Bengaluru** | **85.8** | **99.4** | **84.5** | Satisfactory | **#22 (Cleanest Metro)** |
| **Aizawl** | **40.3** | **48.3** | **40.7** | Good | **#26 (Cleanest Overall)** |

---

## 6. Deployment & Production Monitoring
* **Interactive UI:** Built using Streamlit with a high-contrast light-theme design.
* **Dual Portal Architecture:**
  1. *City Deep-Dive & Predictive Portal:* 5-tab interface featuring 7-day smoothed atmospheric trajectory toggles, inferential hypothesis tests, SVD/PCA projections, gradient descent convergence plots, and 30-day predictive forecasting.
  2. *All-India Comparison Portal:* National KPI cards, Top 5 rankings, PM2.5 vs. PM10 breakdown, interactive head-to-head city duels, and a full 26-city leaderboard.
* **Methodology & Math Hub (Tab 5):**
  * Interactive module selector covering the full analytical workflow.
  * Formal mathematical derivations rendered in LaTeX.
  * Live interactive significance-level ($\alpha$) hypothesis testing calculator.
* **Production Monitoring Challenges Addressed:**
  * **Data Drift (Covariate Shift):** Monitored using rolling Z-scores and distribution checks to catch sensor calibration drift.
  * **Concept Drift:** Addressed via sliding-window retraining for time series forecasting models.

---

## 7. Conclusion
This project provides a reproducible, modular pipeline for multi-city air quality analytics, combining CPCB data engineering, statistical inference, matrix decompositions, custom gradient-based optimization, time series forecasting, and interactive web visualization in one self-contained Python repository.
