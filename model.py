"""
model.py
All machine learning logic lives here, so train.py and app.py use the exact same steps.

Pipeline:
  1. Preprocess  -> scale numbers (StandardScaler) + one-hot encode location_type
  2. Elbow       -> try k = 1..10, record inertia (and silhouette score for k >= 2)
  3. K-Means     -> group stores into k clusters
  4. PCA         -> squeeze features into 2 dimensions, only to draw the clusters
  5. Profile     -> average values per cluster + stock & promotion advice
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["monthly_sales", "monthly_footfall", "avg_basket_size"]
CATEGORY_COLS = ["location_type"]
REQUIRED_COLS = NUMERIC_COLS + CATEGORY_COLS
RANDOM_STATE = 42


def build_preprocessor():
    """Scaling matters: sales are in lakhs, basket size in hundreds.
    Without scaling, sales would dominate the distance K-Means calculates."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLS),
    ])


def preprocess(df):
    """Returns the fitted preprocessor and the transformed feature matrix X."""
    pre = build_preprocessor()
    X = pre.fit_transform(df[REQUIRED_COLS])
    return pre, X


def elbow_scores(X, k_max=10):
    """Inertia = total squared distance of stores to their cluster centre.
    It always drops as k grows; the 'elbow' is where the drop flattens out.
    Silhouette (-1 to 1) measures how well separated clusters are: higher is better."""
    results = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X, km.labels_) if k >= 2 else None
        results.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(results)


def find_elbow(scores):
    """Picks the elbow automatically: the point on the inertia curve that is farthest
    from the straight line joining the first and last points (where the curve bends most)."""
    k, y = scores.k.values.astype(float), scores.inertia.values
    k_n = (k - k.min()) / (k.max() - k.min())
    y_n = (y - y.min()) / (y.max() - y.min())
    distance = (1 - k_n) - y_n  # distance below the line from (0,1) to (1,0)
    return int(k[distance.argmax()])


def fit_kmeans(X, k):
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)


def fit_pca(X):
    """PCA is ONLY for visualisation: clusters are made on all features first."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    return pca, coords


def cluster_profiles(df, labels):
    """Average sales, footfall and basket size per cluster, plus the most common location."""
    d = df.copy()
    d["cluster"] = labels
    prof = d.groupby("cluster").agg(
        stores=("monthly_sales", "size"),
        avg_sales=("monthly_sales", "mean"),
        avg_footfall=("monthly_footfall", "mean"),
        avg_basket=("avg_basket_size", "mean"),
        main_location=("location_type", lambda s: s.mode()[0]),
    ).round(0)
    return prof


def _level(value, overall):
    if value > overall * 1.15:
        return "High"
    if value < overall * 0.85:
        return "Low"
    return "Medium"


def name_and_strategy(prof, df):
    """Gives each cluster a readable name and rule-based stock / promotion advice."""
    out = []
    for cid, row in prof.iterrows():
        s = _level(row.avg_sales, df.monthly_sales.mean())
        f = _level(row.avg_footfall, df.monthly_footfall.mean())
        b = _level(row.avg_basket, df.avg_basket_size.mean())

        if s == "High" and f == "High":
            name = "Flagship stores"
            stock = "Deep stock of best-sellers and premium ranges; replenish frequently."
            promo = "Launch new products here; brand events and premium loyalty perks."
        elif f == "High" and b == "Low":
            name = "Quick-trip stores"
            stock = "Fast-moving essentials, snacks and grab-and-go items; small pack sizes."
            promo = "Combo deals and 'add one more' offers at billing to raise basket size."
        elif b == "High":
            name = "Big-basket family stores"
            stock = "Bulk packs, household and family-size products; wide variety."
            promo = "Weekend family offers, bulk discounts and referral schemes to raise footfall."
        elif s == "Low" and f == "Low":
            name = "Small local stores"
            stock = "Lean, essentials-focused stock to avoid wastage; local preferences."
            promo = "Low-cost local promotions, festival offers and value packs."
        else:
            name = "Steady mid-size stores"
            stock = "Balanced assortment based on regional sales history."
            promo = "Seasonal campaigns and loyalty points to grow both visits and basket."

        out.append({
            "cluster": cid,
            "name": f"{name} ({row.main_location})",
            "sales": s, "footfall": f, "basket": b,
            "stock_plan": stock, "promotion_plan": promo,
        })
    return pd.DataFrame(out).set_index("cluster")
