"""
Download real Kaggle Indian Air Quality dataset (Rohan Rao / CPCB)
"""
import os
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/obulygin/content/refs/heads/main/india_air_pollution/city_day.csv"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "city_day.csv")

def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(OUTPUT_FILE) and os.path.getsize(OUTPUT_FILE) > 100000:
        print(f"Dataset already exists at: {OUTPUT_FILE}")
        return OUTPUT_FILE
        
    print(f"Downloading real Kaggle dataset from {DATA_URL}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    req = urllib.request.Request(DATA_URL, headers=headers)
    with urllib.request.urlopen(req) as response, open(OUTPUT_FILE, 'wb') as out_file:
        data = response.read()
        out_file.write(data)
    print(f"Successfully downloaded real dataset to: {OUTPUT_FILE} ({os.path.getsize(OUTPUT_FILE):,} bytes)")
    return OUTPUT_FILE

if __name__ == "__main__":
    download_data()
