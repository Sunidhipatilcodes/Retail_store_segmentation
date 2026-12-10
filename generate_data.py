"""
generate_data.py
Creates a realistic synthetic dataset of retail stores and saves it to data/stores.csv.

Why synthetic? Public datasets rarely contain footfall and basket size together,
so we simulate 200 stores of a fictional Indian retail chain.

Run:  python generate_data.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)  # same "random" numbers every time -> reproducible results

N_STORES = 200

# Each store "type" has typical values. The model does NOT see these types;
# K-Means has to discover the groups on its own.
archetypes = {
    # name: (share of stores, location choices, footfall mean, basket mean in INR)
    "flagship":  (0.20, ["Urban", "Mall"],         55000, 1100),
    "family":    (0.30, ["Suburban"],              28000, 1600),
    "express":   (0.25, ["Urban", "Mall"],         45000,  450),
    "small":     (0.25, ["Rural"],                 12000,  650),
}

rows = []
store_no = 1
for name, (share, locations, footfall_mean, basket_mean) in archetypes.items():
    count = int(N_STORES * share)
    for _ in range(count):
        footfall = max(3000, np.random.normal(footfall_mean, footfall_mean * 0.15))
        basket = max(150, np.random.normal(basket_mean, basket_mean * 0.12))
        conversion = np.random.uniform(0.45, 0.70)        # share of visitors who buy
        sales = footfall * conversion * basket            # monthly sales in INR
        rows.append({
            "store_id": f"S{store_no:03d}",
            "location_type": np.random.choice(locations),
            "monthly_footfall": int(footfall),
            "avg_basket_size": round(basket, 2),
            "monthly_sales": round(sales, 2),
        })
        store_no += 1

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/stores.csv", index=False)
print(f"Saved {len(df)} stores to data/stores.csv")
print(df.head())
