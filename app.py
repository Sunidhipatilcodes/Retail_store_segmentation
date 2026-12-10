"""
app.py - Streamlit web app for Retail Store Segmentation.
Run locally:  streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from model import (REQUIRED_COLS, cluster_profiles, elbow_scores, find_elbow,
                   fit_kmeans, fit_pca, name_and_strategy, preprocess)

st.set_page_config(page_title="Retail Store Segmentation", page_icon="🏬", layout="wide")
st.title("🏬 Retail Store Segmentation")
st.write("Group stores by sales, footfall, basket size and location type using "
         "K-Means, then plan stock and promotions for each group.")

# ---------- Sidebar: data and settings ----------
st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload your own stores CSV (optional)", type="csv")
st.sidebar.caption("Needed columns: " + ", ".join(REQUIRED_COLS))


@st.cache_data
def load_data(file):
    return pd.read_csv(file) if file is not None else pd.read_csv("data/stores.csv")


df = load_data(uploaded)
missing = [c for c in REQUIRED_COLS if c not in df.columns]
if missing:
    st.error(f"Your file is missing these columns: {', '.join(missing)}. "
             "Add them and upload again, or remove the file to use the sample data.")
    st.stop()
df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)

pre, X = preprocess(df)


@st.cache_data
def get_scores(_X, n):  # n makes the cache refresh when a new file is uploaded
    return elbow_scores(_X)


scores = get_scores(X, len(df))
suggested_k = find_elbow(scores)
k = st.sidebar.slider("Number of clusters (k)", 2, 10, suggested_k)
st.sidebar.caption(f"Suggested k (elbow point): {suggested_k}")

km = fit_kmeans(X, k)
pca, coords = fit_pca(X)
prof = cluster_profiles(df, km.labels_)
strategy = name_and_strategy(prof, df)
df["cluster"] = km.labels_
df["cluster_name"] = df.cluster.map(strategy["name"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Data", "Elbow method", "Clusters (PCA)", "Stock & promotions", "Predict a store"])

# ---------- Tab 1: data overview ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Stores", len(df))
    c2.metric("Avg monthly sales", f"₹{df.monthly_sales.mean():,.0f}")
    c3.metric("Avg basket size", f"₹{df.avg_basket_size.mean():,.0f}")
    st.dataframe(df[["store_id"] + REQUIRED_COLS] if "store_id" in df else df[REQUIRED_COLS],
                 width="stretch")
    col = st.selectbox("See the distribution of", ["monthly_sales", "monthly_footfall",
                                                   "avg_basket_size"])
    st.plotly_chart(px.histogram(df, x=col, color="location_type", nbins=30),
                    width="stretch")

# ---------- Tab 2: elbow ----------
with tab2:
    st.write("Inertia always falls as k grows. Pick the k where the curve bends (the "
             "elbow). The silhouette score confirms it: higher means better-separated groups.")
    a, b = st.columns(2)
    fig = px.line(scores, x="k", y="inertia", markers=True, title="Elbow Method")
    fig.add_vline(x=k, line_dash="dash")
    a.plotly_chart(fig, width="stretch")
    b.plotly_chart(px.line(scores.dropna(), x="k", y="silhouette", markers=True,
                           title="Silhouette Score"), width="stretch")

# ---------- Tab 3: PCA ----------
with tab3:
    var = pca.explained_variance_ratio_
    st.write(f"PCA compresses the features into 2 axes so we can see the clusters. "
             f"These two axes keep **{var.sum():.0%}** of the information "
             f"(PC1 {var[0]:.0%}, PC2 {var[1]:.0%}).")
    plot_df = df.assign(PC1=coords[:, 0], PC2=coords[:, 1])
    st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="cluster_name",
                               hover_data=REQUIRED_COLS, height=550),
                    width="stretch")

# ---------- Tab 4: strategy ----------
with tab4:
    st.dataframe(prof.join(strategy[["name"]]).set_index("name"), width="stretch")
    for cid, row in strategy.iterrows():
        with st.expander(f"Cluster {cid}: {row['name']} ({prof.loc[cid, 'stores']:.0f} stores)"):
            st.write(f"Sales: **{row.sales}** · Footfall: **{row.footfall}** · "
                     f"Basket: **{row.basket}**")
            st.write(f"📦 **Stock plan:** {row.stock_plan}")
            st.write(f"🏷️ **Promotion plan:** {row.promotion_plan}")
    st.download_button("Download stores with clusters (CSV)",
                       df.to_csv(index=False), "stores_with_clusters.csv")

# ---------- Tab 5: predict ----------
with tab5:
    st.write("Enter a new store's numbers to see which group it belongs to.")
    c1, c2 = st.columns(2)
    sales = c1.number_input("Monthly sales (₹)", min_value=0.0, value=16000000.0, step=100000.0)
    footfall = c1.number_input("Monthly footfall", min_value=0, value=30000, step=1000)
    basket = c2.number_input("Average basket size (₹)", min_value=0.0, value=900.0, step=50.0)
    loc = c2.selectbox("Location type", sorted(df.location_type.unique()))
    if st.button("Find store group"):
        new = pd.DataFrame([{"monthly_sales": sales, "monthly_footfall": footfall,
                             "avg_basket_size": basket, "location_type": loc}])
        cid = int(km.predict(pre.transform(new))[0])
        row = strategy.loc[cid]
        st.success(f"This store belongs to **Cluster {cid}: {row['name']}**")
        st.write(f"📦 {row.stock_plan}")
        st.write(f"🏷️ {row.promotion_plan}")
