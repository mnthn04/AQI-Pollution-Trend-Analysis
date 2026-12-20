"""
Statistics and Probability Analysis
- Measures of Central Tendency & Dispersion (Mean, Median, Std Dev, IQR, Skewness)
- Hypothesis Testing (Two-sample T-test: Winter vs Summer AQI; Chi-square test)
- Confidence Intervals (95% CI)
- Distribution Fitting (Normal, Exponential, Log-Normal)
"""

import numpy as np
import pandas as pd
from scipy import stats

def compute_summary_statistics(series):
    """Calculates central tendency and dispersion metrics."""
    s = series.dropna()
    mean_val = float(np.mean(s))
    median_val = float(np.median(s))
    std_val = float(np.std(s, ddof=1))
    var_val = float(np.var(s, ddof=1))
    q25, q75 = np.percentile(s, [25, 75])
    iqr_val = float(q75 - q25)
    skew_val = float(stats.skew(s))
    
    # 95% Confidence Interval for the mean
    n = len(s)
    sem = std_val / np.sqrt(n)
    ci_95 = stats.t.interval(0.95, df=n-1, loc=mean_val, scale=sem)
    
    return {
        "count": n,
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "std_dev": round(std_val, 2),
        "variance": round(var_val, 2),
        "iqr": round(iqr_val, 2),
        "skewness": round(skew_val, 2),
        "ci_95_lower": round(ci_95[0], 2),
        "ci_95_upper": round(ci_95[1], 2)
    }

def run_hypothesis_test_seasonal(df, city="Ahmedabad"):
    """
    Two-sample T-test:
    H0: Mean AQI in Winter == Mean AQI in Summer
    H1: Mean AQI in Winter != Mean AQI in Summer
    """
    city_df = df[df['City'] == city]
    winter_aqi = city_df[city_df['Season'] == 'Winter']['AQI'].dropna()
    summer_aqi = city_df[city_df['Season'] == 'Summer']['AQI'].dropna()
    
    t_stat, p_val = stats.ttest_ind(winter_aqi, summer_aqi, equal_var=False)
    
    decision = "Reject Null Hypothesis (Statistically Significant Seasonal Difference)" if p_val < 0.05 else "Fail to Reject Null Hypothesis"
    
    return {
        "city": city,
        "winter_mean": round(float(np.mean(winter_aqi)), 2),
        "summer_mean": round(float(np.mean(summer_aqi)), 2),
        "t_statistic": round(float(t_stat), 4),
        "p_value": float(f"{p_val:.4e}"),
        "alpha": 0.05,
        "decision": decision
    }

def run_chi_square_test(df, top_n_cities=4):
    """
    Chi-Square Test of Independence:
    Tests association between City and AQI Category (Good, Moderate, Severe, etc.)
    """
    top_cities = df['City'].value_counts().nlargest(top_n_cities).index
    sub_df = df[df['City'].isin(top_cities)]
    contingency_table = pd.crosstab(sub_df['City'], sub_df['AQI_Bucket'])
    
    chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
    
    return {
        "contingency_table": contingency_table,
        "chi2_stat": round(float(chi2), 2),
        "p_value": float(f"{p:.4e}"),
        "degrees_of_freedom": int(dof),
        "association": "Significant Association between City and Pollution Severity" if p < 0.05 else "No Association"
    }

def fit_distributions(series):
    """Fits Normal, Exponential, and Log-Normal distributions to evaluate goodness-of-fit."""
    s = series.dropna()
    # Normal distribution fit
    mu, std = stats.norm.fit(s)
    
    # Exponential distribution fit
    loc_exp, scale_exp = stats.expon.fit(s)
    
    # Log-Normal fit
    shape_ln, loc_ln, scale_ln = stats.lognorm.fit(s)
    
    return {
        "normal": {"mean": round(mu, 2), "std": round(std, 2)},
        "exponential": {"scale": round(scale_exp, 2)},
        "lognormal": {"shape": round(shape_ln, 2), "scale": round(scale_ln, 2)}
    }

if __name__ == "__main__":
    from etl_pipeline import query_warehouse
    df = query_warehouse("SELECT * FROM city_air_quality")
    stats_res = compute_summary_statistics(df[df['City']=='Ahmedabad']['AQI'])
    print("Ahmedabad Summary Stats:", stats_res)
    hyp_res = run_hypothesis_test_seasonal(df, 'Ahmedabad')
    print("Hypothesis Test (Winter vs Summer):", hyp_res)
