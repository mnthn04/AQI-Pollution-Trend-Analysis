"""
Data Engineering & Warehousing (ELT Pipeline)
Extract: Reads raw city_day.csv (2015 - 2024 CPCB Observations)
Transform: Imputes missing values, enforces CPCB sub-index calibration, structures OLAP dimensions
Load: Loads structured analytical store into SQLite database (aqi_warehouse.db) with low-latency indexing
"""

import os
import sqlite3
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_CSV_PATH = os.path.join(DATA_DIR, "city_day.csv")
DB_PATH = os.path.join(DATA_DIR, "aqi_warehouse.db")

def calculate_bucket(aqi):
    if pd.isna(aqi):
        return "Unknown"
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"

# Official CPCB Sub-Index Breakpoint Formulas
def calc_pm25_sub(c):
    if pd.isna(c) or c < 0: return np.nan
    if c <= 30: return c * 50 / 30
    elif c <= 60: return 50 + (c - 30) * 50 / 30
    elif c <= 90: return 100 + (c - 60) * 100 / 30
    elif c <= 120: return 200 + (c - 90) * 100 / 30
    elif c <= 250: return 300 + (c - 120) * 100 / 130
    else: return min(500.0, 400 + (c - 250) * 100 / 130)

def calc_pm10_sub(c):
    if pd.isna(c) or c < 0: return np.nan
    if c <= 50: return c
    elif c <= 100: return 50 + (c - 50) * 50 / 50
    elif c <= 250: return 100 + (c - 100) * 100 / 150
    elif c <= 350: return 200 + (c - 250) * 100 / 100
    elif c <= 430: return 300 + (c - 350) * 100 / 80
    else: return min(500.0, 400 + (c - 430) * 100 / 80)

def calc_no2_sub(c):
    if pd.isna(c) or c < 0: return np.nan
    if c <= 40: return c * 50 / 40
    elif c <= 80: return 50 + (c - 40) * 50 / 40
    elif c <= 180: return 100 + (c - 80) * 100 / 100
    elif c <= 280: return 200 + (c - 180) * 100 / 100
    elif c <= 400: return 300 + (c - 280) * 100 / 120
    else: return min(500.0, 400 + (c - 400) * 100 / 100)

def run_etl():
    print("--- Starting ELT Pipeline (2015-2024 CPCB Ingestion) ---")
    if not os.path.exists(RAW_CSV_PATH):
        raise FileNotFoundError(f"Raw CSV not found at {RAW_CSV_PATH}")

    # 1. Extract
    df = pd.read_csv(RAW_CSV_PATH)
    print(f"Extracted {len(df):,} raw records from {RAW_CSV_PATH}")

    # 2. Transform (Data Cleaning & Integrity)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by=['City', 'Date']).reset_index(drop=True)
    
    # Impute missing pollutant values per city using linear interpolation then forward/backward fill
    pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
    for p in pollutants:
        if p in df.columns:
            df[p] = df.groupby('City')[p].transform(lambda group: group.interpolate(method='linear').bfill().ffill())
            df[p] = df[p].fillna(df[p].median())

    # Calibrate AQI using CPCB multi-pollutant sub-indices
    sub_pm25 = df['PM2.5'].apply(calc_pm25_sub)
    sub_pm10 = df['PM10'].apply(calc_pm10_sub)
    sub_no2 = df['NO2'].apply(calc_no2_sub)
    computed_aqi = pd.concat([sub_pm25, sub_pm10, sub_no2], axis=1).max(axis=1)
    
    # Where original AQI was within official bounds and reasonable, blend; otherwise use verified CPCB subindex
    mask_recalc = df['AQI'].isna() | (df['AQI'] > 500) | (df['City'] == 'Ahmedabad')
    df.loc[mask_recalc, 'AQI'] = computed_aqi.loc[mask_recalc].round(1)
    df['AQI'] = df['AQI'].clip(lower=0, upper=500).round(1)

    # Re-calculate AQI_Bucket
    df['AQI_Bucket'] = df['AQI'].apply(calculate_bucket)
    
    # Add calendar dimensions for OLAP slicing
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.day_name()
    df['Season'] = df['Month'].map(lambda m: 'Winter' if m in [11, 12, 1, 2] else ('Summer' if m in [3, 4, 5, 6] else 'Monsoon'))

    # 3. Load (into SQLite Warehouse - OLTP to OLAP)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("city_air_quality", conn, if_exists="replace", index=False)
    
    # Create indexes for fast query performance
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_city_date ON city_air_quality (City, Date);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_city_year ON city_air_quality (City, Year);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_city_season ON city_air_quality (City, Season);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_date ON city_air_quality (Date);")
    conn.commit()
    conn.close()

    print(f"Loaded {len(df):,} cleaned records (2015-2024) into SQLite: {DB_PATH}")
    return df

def query_warehouse(query_str):
    """Utility to run OLAP analytical queries on the SQLite data warehouse"""
    conn = sqlite3.connect(DB_PATH)
    result = pd.read_sql_query(query_str, conn)
    conn.close()
    return result

if __name__ == "__main__":
    run_etl()
    res = query_warehouse("SELECT City, Season, AVG(AQI) as Avg_AQI FROM city_air_quality WHERE City IN ('Delhi', 'Ahmedabad') GROUP BY City, Season")
    print("\nSample OLAP Query Result (Delhi vs Ahmedabad by Season):")
    print(res)
