"""
Time Series Analysis & Forecasting
- Augmented Dickey-Fuller (ADF) Test for Stationarity
- Autocorrelation (ACF) & Partial Autocorrelation (PACF) computation
- ARIMA (AutoRegressive Integrated Moving Average)
- SARIMA (Seasonal ARIMA)
- Exponential Smoothing (Simple & Holt-Winters Additive Trend + Seasonality)
- Evaluation Metrics: MAE, RMSE, MAPE
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings('ignore', category=FutureWarning)

def test_stationarity_adf(time_series):
    """Performs Augmented Dickey-Fuller test for stationarity."""
    ts = time_series.dropna()
    res = adfuller(ts, autolag='AIC')
    
    adf_stat = float(res[0])
    p_value = float(res[1])
    critical_values = {k: float(v) for k, v in res[4].items()}
    is_stationary = bool(p_value < 0.05)
    
    return {
        "adf_statistic": round(adf_stat, 4),
        "p_value": float(f"{p_value:.4e}"),
        "critical_values": critical_values,
        "is_stationary": is_stationary,
        "interpretation": "Series is Stationary (Reject H0)" if is_stationary else "Series is Non-Stationary (Fail to Reject H0 - Differencing Required)"
    }

def compute_acf_pacf(time_series, nlags=30):
    """Computes ACF and PACF values up to specified lags."""
    ts = time_series.dropna()
    acf_vals = acf(ts, nlags=nlags)
    pacf_vals = pacf(ts, nlags=nlags)
    return {
        "lags": list(range(len(acf_vals))),
        "acf": [round(float(v), 4) for v in acf_vals],
        "pacf": [round(float(v), 4) for v in pacf_vals]
    }

def fit_arima_forecast(train_series, test_series=None, order=(1, 1, 1), forecast_steps=30):
    """Fits ARIMA model and returns in-sample predictions and future forecast."""
    model = ARIMA(train_series, order=order)
    fitted_model = model.fit()
    
    forecast_res = fitted_model.forecast(steps=forecast_steps)
    
    metrics = {}
    if test_series is not None and len(test_series) >= forecast_steps:
        actuals = test_series[:forecast_steps].values
        preds = forecast_res.values
        mae = float(np.mean(np.abs(actuals - preds)))
        rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
        metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "AIC": round(fitted_model.aic, 2)}
        
    return {
        "model_name": f"ARIMA{order}",
        "forecast": forecast_res.tolist(),
        "aic": round(fitted_model.aic, 2),
        "bic": round(fitted_model.bic, 2),
        "metrics": metrics
    }

def fit_sarima_forecast(train_series, test_series=None, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7), forecast_steps=30):
    """Fits SARIMA model for seasonal weekly/monthly cycles."""
    model = SARIMAX(train_series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    fitted_model = model.fit(disp=False)
    
    forecast_res = fitted_model.forecast(steps=forecast_steps)
    
    metrics = {}
    if test_series is not None and len(test_series) >= forecast_steps:
        actuals = test_series[:forecast_steps].values
        preds = forecast_res.values
        mae = float(np.mean(np.abs(actuals - preds)))
        rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
        metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "AIC": round(fitted_model.aic, 2)}
        
    return {
        "model_name": f"SARIMA{order}x{seasonal_order}",
        "forecast": forecast_res.tolist(),
        "aic": round(fitted_model.aic, 2),
        "metrics": metrics
    }

def fit_holt_winters_forecast(train_series, test_series=None, seasonal_periods=7, forecast_steps=30):
    """Fits Holt-Winters Exponential Smoothing with additive trend and seasonality."""
    model = ExponentialSmoothing(train_series, trend="add", seasonal="add", seasonal_periods=seasonal_periods)
    fitted_model = model.fit()
    
    forecast_res = fitted_model.forecast(steps=forecast_steps)
    
    metrics = {}
    if test_series is not None and len(test_series) >= forecast_steps:
        actuals = test_series[:forecast_steps].values
        preds = forecast_res.values
        mae = float(np.mean(np.abs(actuals - preds)))
        rmse = float(np.sqrt(np.mean((actuals - preds) ** 2)))
        metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2)}
        
    return {
        "model_name": f"Holt-Winters (Seasonal={seasonal_periods})",
        "forecast": forecast_res.tolist(),
        "metrics": metrics
    }

if __name__ == "__main__":
    from etl_pipeline import query_warehouse
    df = query_warehouse("SELECT Date, AQI FROM city_air_quality WHERE City='Ahmedabad' ORDER BY Date")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    series = df['AQI'].dropna().asfreq('D').ffill().bfill()
    
    adf_res = test_stationarity_adf(series)
    print("ADF Test Stationarity:", adf_res['interpretation'])
    
    train = series.iloc[:-30]
    test = series.iloc[-30:]
    arima_res = fit_arima_forecast(train, test, order=(1,1,1), forecast_steps=30)
    print("ARIMA Test Metrics:", arima_res['metrics'])
