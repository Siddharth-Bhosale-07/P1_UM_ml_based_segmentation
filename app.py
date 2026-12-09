"""
Parcl Buyer Intelligence Dashboard
Run with:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import pipeline as P

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Parcl Buyer Intelligence", page_icon="🏢", layout="wide")


# ------------------------------------------------------------------ data + model (cached)
@st.cache_data(show_spinner="Cleaning data and fitting the clustering models...")
def load_and_cluster(k: int):
    clients = pd.read_csv(DATA_DIR / "clients.csv")
    props = pd.read_csv(DATA_DIR / "properties.csv")
    df, X, Z, km, hc, names = P.run_full_pipeline(clients, props, k=k)
    ev = P.evaluate_k(Z)
    ari = P.agreement(df["cluster"], df["hier_cluster"])
    return df, ev, ari


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
k = st.sidebar.slider("Number of segments (k)", min_value=2, max_value=6, value=4,
                      help="4 is the recommended, validated value (see the Methodology tab). Segment names are generated automatically from each cluster's profile, so they are most reliable at k = 4.")
df_all, ev, ari = load_and_cluster(k)

st.sidebar.subheader("Filters")
countries = sorted(df_all["country"].unique())
sel_country = st.sidebar.multiselect("Country", countries, default=countries)

region_pool = sorted(df_all.loc[df_all["country"].isin(sel_country), "region"].unique())
sel_region = st.sidebar.multiselect("Region", region_pool, default=region_pool)

purposes = sorted(df_all["acquisition_purpose"].unique())
sel_purpose = st.sidebar.multiselect("Acquisition purpose", purposes, default=purposes)

ctypes = sorted(df_all["client_type"].unique())
sel_type = st.sidebar.multiselect("Client type", ctypes, default=ctypes)

df = df_all[
    df_all["country"].isin(sel_country)
    & df_all["region"].isin(sel_region)
    & df_all["acquisition_purpose"].isin(sel_purpose)
    & df_all["client_type"].isin(sel_type)
]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing {len(df):,} of {len(df_all):,} clients. "
                   "Segments are always fitted on the full client base, so filters never change the cluster definitions.")

# ------------------------------------------------------------------ header
st.title("🏢 Buyer Segmentation and Investment Profiling")
st.caption("Parcl real-estate market intelligence | K-Means segmentation validated with hierarchical clustering")

if df.empty:
    st.warning("No clients match the current filters. Widen the selection in the sidebar.")
    st.stop()

seg_order = df["segment"].value_counts().index.tolist()
color_map = {s: c for s, c in zip(sorted(df_all["segment"].unique()), px.colors.qualitative.Safe)}

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Clients", f"{len(df):,}")
m2.metric("Investors", f"{(df['acquisition_purpose'] == 'Investment').mean() * 100:.1f}%")
m3.metric("Used a loan", f"{(df['loan_applied'] == 'Yes').mean() * 100:.1f}%")
m4.metric("Avg. satisfaction", f"{df['satisfaction_score'].mean():.2f} / 5")
m5.metric("Avg. spend per client", f"${df['total_spend'].mean():,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Segmentation Overview", "Investor Behaviour", "Geographic Analysis", "Segment Insights", "Methodology"])

# ------------------------------------------------------------------ tab 1
with tab1:
    c1, c2 = st.columns(2)
    counts = df["segment"].value_counts().reset_index()
    counts.columns = ["segment", "clients"]
    with c1:
        fig = px.pie(counts, names="segment", values="clients", hole=0.45,
                     color="segment", color_discrete_map=color_map, title="Cluster distribution")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(counts, x="segment", y="clients", text="clients", color="segment",
                     color_discrete_map=color_map, title="Clients per segment")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Clients")
        st.plotly_chart(fig, use_container_width=True)

    age_bins = pd.cut(df["age"], bins=[0, 34, 44, 54, 64, 120],
                      labels=["Under 35", "35-44", "45-54", "55-64", "65+"])
    age_mix = (pd.crosstab(age_bins, df["segment"]).reset_index()
               .melt(id_vars="age", var_name="segment", value_name="clients"))
    fig = px.bar(age_mix, x="age", y="clients", color="segment", color_discrete_map=color_map,
                 title="Age profile by segment", labels={"age": "Age band"})
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ tab 2
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        purpose = (df.groupby(["segment", "acquisition_purpose"]).size().reset_index(name="clients"))
        fig = px.bar(purpose, x="segment", y="clients", color="acquisition_purpose", barmode="stack",
                     title="Acquisition purpose by segment", labels={"acquisition_purpose": "Purpose"})
        fig.update_layout(xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        loan = (df.groupby("segment")["loan_applied"].apply(lambda s: (s == "Yes").mean() * 100)
                .reset_index(name="loan_pct"))
        fig = px.bar(loan, x="segment", y="loan_pct", color="segment", color_discrete_map=color_map,
                     title="Share of clients using a loan (%)", text=loan["loan_pct"].round(1))
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="% with loan")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(df, x="segment", y="avg_unit_price", color="segment", color_discrete_map=color_map,
                     title="Average unit price paid ($)")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Average unit price")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        units = df.groupby(["segment", "units_bought"]).size().reset_index(name="clients")
        fig = px.bar(units, x="units_bought", y="clients", color="segment", color_discrete_map=color_map,
                     barmode="group", title="Units bought per client", labels={"units_bought": "Units bought"})
        st.plotly_chart(fig, use_container_width=True)

    ref = df.groupby(["segment", "referral_channel"]).size().reset_index(name="clients")
    fig = px.bar(ref, x="segment", y="clients", color="referral_channel", barmode="group",
                 title="Referral channel by segment", labels={"referral_channel": "Channel"})
    fig.update_layout(xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Where are the buyers?")
    by_country = df.groupby(["country", "country_iso3"]).size().reset_index(name="clients")
    fig = px.choropleth(by_country, locations="country_iso3", color="clients", hover_name="country",
                        color_continuous_scale="Blues", title="Clients by country of residence")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)

    us = df[df["country"] == "USA"].copy()
    us["state_code"] = us["region"].map(P.US_STATE_CODES)
    us = us.dropna(subset=["state_code"])
    c1, c2 = st.columns(2)
    with c1:
        if us.empty:
            st.info("No US clients in the current selection.")
        else:
            by_state = us.groupby(["state_code", "region"]).size().reset_index(name="clients")
            fig = px.choropleth(by_state, locations="state_code", locationmode="USA-states", scope="usa",
                                color="clients", hover_name="region", color_continuous_scale="Oranges",
                                title="US clients by state")
            fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        dom = (df.groupby(["country", "segment"]).size().reset_index(name="clients"))
        fig = px.bar(dom, x="country", y="clients", color="segment", color_discrete_map=color_map,
                     title="Segment mix by country", barmode="relative")
        fig.update_layout(xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segments by region")
    top_n = st.slider("Number of regions to show", 5, 30, 15)
    top_regions = df["region"].value_counts().head(top_n).index
    reg = (df[df["region"].isin(top_regions)].groupby(["region", "segment"]).size().reset_index(name="clients"))
    fig = px.bar(reg, y="region", x="clients", color="segment", color_discrete_map=color_map,
                 orientation="h", title=f"Top {top_n} regions by client count")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    inv = (df.groupby("region").agg(clients=("client_id", "count"),
                                    investor_pct=("acquisition_purpose", lambda s: (s == "Investment").mean() * 100))
           .reset_index())
    inv = inv[inv["clients"] >= 20].sort_values("investor_pct", ascending=False)
    st.markdown("**Investor share by region** (regions with at least 20 clients)")
    st.dataframe(inv.round(1), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ tab 4
with tab4:
    prof = P.profile_clusters(df, "segment")
    st.subheader("Descriptive statistics per segment")
    nice = prof.rename(columns={
        "clients": "Clients", "share_pct": "Share %", "avg_age": "Avg age", "avg_satisfaction": "Avg satisfaction",
        "avg_units": "Avg units", "avg_unit_price": "Avg unit price", "avg_total_spend": "Avg total spend",
        "investor_pct": "Investor %", "loan_pct": "Loan %", "company_pct": "Corporate %", "usa_pct": "USA %",
        "agency_pct": "Agency referral %", "client_ref_pct": "Client referral %"}).round(1)
    st.dataframe(nice, use_container_width=True)

    st.subheader("Segment cards")
    cols = st.columns(min(len(prof), 4))
    for i, (seg, row) in enumerate(prof.sort_values("clients", ascending=False).iterrows()):
        with cols[i % len(cols)]:
            st.markdown(f"**{seg}**")
            st.write(f"{int(row['clients']):,} clients ({row['share_pct']:.1f}%)")
            st.write(f"Investors: {row['investor_pct']:.0f}% | Loans: {row['loan_pct']:.0f}% | Corporate: {row['company_pct']:.0f}%")
            st.write(f"Avg age {row['avg_age']:.1f} | Satisfaction {row['avg_satisfaction']:.2f}")
            st.write(f"Avg spend ${row['avg_total_spend']:,.0f}")

    st.info("Reading guide: segments are separated by acquisition purpose, financing and client type. "
            "Spend, satisfaction, price level and geography are very similar across segments, "
            "so marketing differentiation should lean on purpose and financing, not on price tier or country.")
    st.download_button("Download filtered clients with segment labels (CSV)",
                       df.drop(columns=["country_iso3"]).to_csv(index=False).encode("utf-8"),
                       file_name="clients_with_segments.csv", mime="text/csv")

# ------------------------------------------------------------------ tab 5
with tab5:
    st.subheader("Choosing the number of clusters")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(ev, x="k", y="inertia", markers=True, title="Elbow method (inertia)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(ev, x="k", y="silhouette", markers=True, title="Silhouette score")
        st.plotly_chart(fig, use_container_width=True)
    st.write(f"Agreement between K-Means and Ward hierarchical clustering at k = {k}: "
             f"**Adjusted Rand Index = {ari:.3f}** (1.0 means identical groupings).")
    st.markdown(
        "**Pipeline:** clean and normalise labels, parse two date formats, join each client to their sold units, "
        "encode categoricals (label and one-hot), standardise numeric variables, then cluster on age, satisfaction, "
        "units bought, average unit price, investor flag, loan flag and corporate flag. "
        "Country, region and referral channel are encoded but used to profile segments rather than to form them.")
