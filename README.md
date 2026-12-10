# 🏬 Retail Store Segmentation

Group the stores of a retail chain by **sales, footfall, basket size and location type**, so the business can plan **stock and promotions** for each group.

**Live app:**[ _paste your Streamlit link here_](https://themachinelearning-retail-store-segmentation.streamlit.app/)

## Method
1. **Data:** 200 synthetic stores of a fictional Indian retail chain (`generate_data.py`). Public data rarely has footfall and basket size together, so the data is simulated with realistic ranges.
2. **Preprocessing:** numeric columns scaled with `StandardScaler`; `location_type` one-hot encoded.
3. **Elbow Method:** K-Means run for k = 1 to 10. The inertia curve bends at **k = 4**; the silhouette score (0.62) confirms the groups are well separated.
4. **K-Means:** stores grouped into 4 clusters.
5. **PCA:** features reduced to 2 components (89% of variance kept) only to visualise the clusters.
6. **Business plan:** each cluster profiled and given a stock and promotion strategy.

## Results
| Cluster | Typical stores | Stock plan | Promotion plan |
|---|---|---|---|
| Flagship stores | High sales, high footfall, Mall/Urban | Deep stock of best-sellers and premium ranges | New launches, brand events, premium loyalty |
| Quick-trip stores | High footfall, small baskets, Urban | Fast-moving essentials, small packs | Combo deals, add-on offers at billing |
| Big-basket family stores | Medium footfall, large baskets, Suburban | Bulk and family-size packs | Weekend family offers, referrals |
| Small local stores | Low sales and footfall, Rural | Lean essentials stock | Festival offers, value packs |

![Elbow](results/elbow_silhouette.png)
![PCA](results/pca_clusters.png)

## Project files
| File | What it does |
|---|---|
| `generate_data.py` | Creates `data/stores.csv` |
| `model.py` | All ML steps (preprocessing, elbow, K-Means, PCA, profiles) |
| `train.py` | Runs the pipeline and saves charts/tables to `results/` |
| `app.py` | Streamlit web app |
| `requirements.txt` | Python libraries needed |

## Run on your computer
```bash
pip install -r requirements.txt
python generate_data.py   # only if data/stores.csv is missing
python train.py           # makes charts in results/
streamlit run app.py      # opens the app in your browser
```

## Tech stack
Python · pandas · scikit-learn · Plotly · Matplotlib · Streamlit · GitHub · Streamlit Community Cloud

## Limitations and future scope
- Synthetic data; real POS and footfall-counter data would make results more reliable.
- K-Means assumes round, similar-sized clusters; DBSCAN or hierarchical clustering could be compared.
- Could add seasonality (monthly trends) and product-category sales.

## Team
| Name | Role |
|---|---|
| Member 1 | ML pipeline (`model.py`, `train.py`) |
| Member 2 | Data and EDA |
| Member 3 | Streamlit app |
| Member 4 | GitHub, deployment, README |
| Member 5 | Business strategy, report and slides |
