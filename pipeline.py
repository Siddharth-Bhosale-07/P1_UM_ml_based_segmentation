"""
Buyer segmentation pipeline for the Parcl real-estate project.

Steps (mirrors the PRD):
  1. Data cleaning
  2. Feature engineering (join client table with sold-unit transactions)
  3. Feature encoding
  4. Feature scaling
  5. K-Means + Hierarchical (Ward) clustering
  6. Cluster profiling / naming
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

REFERENCE_DATE = pd.Timestamp("2025-12-31")  # last transaction month in the data
RANDOM_STATE = 42

ISO3 = {
    "USA": "USA", "UK": "GBR", "Canada": "CAN", "Germany": "DEU", "France": "FRA",
    "Belgium": "BEL", "Mexico": "MEX", "Australia": "AUS", "Russia": "RUS", "Denmark": "DNK",
}

US_STATE_CODES = {
    "Arizona": "AZ", "California": "CA", "Colorado": "CO", "Florida": "FL", "Georgia": "GA",
    "Kansas": "KS", "Nevada": "NV", "New York": "NY", "Ohio": "OH", "Oregon": "OR",
    "Texas": "TX", "Utah": "UT", "Virginia": "VA", "Washington": "WA", "Wyoming": "WY",
}

# Features that go into the clustering model
# Columns of the encoded matrix that drive the clustering. Referral channel and country are
# encoded too (see encode_features) but are used to PROFILE segments, not to form them: in
# testing, adding them made K-Means split clients purely by referral channel, which is a
# labelling artefact of how the data was captured rather than buyer behaviour.
CLUSTER_FEATURES = ["age", "satisfaction_score", "units_bought", "avg_unit_price",
                    "is_investor", "loan_applied_flag", "is_company"]


# ---------------------------------------------------------------- Step 1: cleaning
def _parse_dob(value: str) -> pd.Timestamp:
    """Two formats exist: M/D/YYYY (slashes) and MM-DD-YYYY (dashes).
    Dash dates never have a first or second part above 12, so they are ambiguous;
    we read them month-first, consistent with the transaction_date column.
    The worst case error is under one year of age."""
    sep = "/" if "/" in value else "-"
    month, day, year = (int(x) for x in value.strip().split(sep))
    return pd.Timestamp(year=year, month=month, day=day)


def clean_clients(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    # normalise text labels
    for col in ["client_type", "gender", "country", "region", "acquisition_purpose",
                "loan_applied", "referral_channel", "first_name", "last_name"]:
        df[col] = df[col].astype(str).str.strip()
    df["client_type"] = df["client_type"].str.title().replace({"Company": "Corporate"})
    df["acquisition_purpose"] = df["acquisition_purpose"].str.title().replace({"Home": "Personal Use"})
    df["loan_applied"] = df["loan_applied"].str.title()
    df["gender"] = df["gender"].str.upper().replace({"M": "Male", "F": "Female"})
    df["referral_channel"] = df["referral_channel"].str.title()
    # duplicates
    df = df.drop_duplicates(subset="client_id")
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "client_id"])
    # missing values: categorical -> "Unknown", score -> median
    for col in ["client_type", "gender", "country", "region", "acquisition_purpose",
                "loan_applied", "referral_channel"]:
        df[col] = df[col].replace({"": "Unknown", "Nan": "Unknown", "nan": "Unknown"}).fillna("Unknown")
    df["satisfaction_score"] = pd.to_numeric(df["satisfaction_score"], errors="coerce")
    df["satisfaction_score"] = df["satisfaction_score"].fillna(df["satisfaction_score"].median())
    # age
    dob = df["date_of_birth"].map(_parse_dob)
    df["age"] = ((REFERENCE_DATE - dob).dt.days / 365.25).round(1)
    df["age"] = df["age"].fillna(df["age"].median())
    df["country_iso3"] = df["country"].map(ISO3)
    return df.reset_index(drop=True)


def clean_properties(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["sale_price"] = (
        df["sale_price"].astype(str).str.replace(r"[$,]", "", regex=True).replace("", np.nan).astype(float)
    )
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], format="%m-%d-%Y")
    df = df.drop_duplicates(subset="listing_id")
    df["price_per_sqft"] = df["sale_price"] / df["floor_area_sqft"]
    return df


# ---------------------------------------------------------------- Step 2: features
def build_client_table(clients_raw: pd.DataFrame, props_raw: pd.DataFrame) -> pd.DataFrame:
    clients = clean_clients(clients_raw)
    props = clean_properties(props_raw)
    sold = props[(props["listing_status"] == "Sold") & props["client_ref"].notna()]
    agg = sold.groupby("client_ref").agg(
        units_bought=("listing_id", "count"),
        total_spend=("sale_price", "sum"),
        avg_unit_price=("sale_price", "mean"),
        avg_area_sqft=("floor_area_sqft", "mean"),
        avg_price_per_sqft=("price_per_sqft", "mean"),
        office_share=("unit_category", lambda s: (s == "Office").mean()),
    )
    df = clients.merge(agg, left_on="client_id", right_index=True, how="left")
    # a client with no sold units gets zeros, not NaN
    for col in ["units_bought", "total_spend", "avg_unit_price", "avg_area_sqft",
                "avg_price_per_sqft", "office_share"]:
        df[col] = df[col].fillna(0)
    return df


# ---------------------------------------------------------------- Step 3 and 4: encoding + scaling
def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"]
    X["satisfaction_score"] = df["satisfaction_score"]
    X["units_bought"] = df["units_bought"]
    X["avg_unit_price"] = df["avg_unit_price"]
    # binary (label) encoding
    X["is_company"] = (df["client_type"] == "Corporate").astype(int)
    X["is_investor"] = (df["acquisition_purpose"] == "Investment").astype(int)
    X["loan_applied_flag"] = (df["loan_applied"] == "Yes").astype(int)
    X["is_usa"] = (df["country"] == "USA").astype(int)
    # one-hot encoding for the 3-level referral channel
    for ch in ["Agency", "Client", "Website"]:
        X[f"referral_{ch}"] = (df["referral_channel"] == ch).astype(int)
    return X


def scale_features(X: pd.DataFrame, columns=None):
    scaler = StandardScaler()
    Z = scaler.fit_transform(X[columns or CLUSTER_FEATURES])
    return Z, scaler


# ---------------------------------------------------------------- Step 5: clustering
def evaluate_k(Z: np.ndarray, k_range=range(2, 9)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def fit_models(Z: np.ndarray, k: int):
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    return km, hc


def agreement(km_labels, hc_labels) -> float:
    return adjusted_rand_score(km_labels, hc_labels)


# ---------------------------------------------------------------- Step 6: naming
def profile_clusters(df: pd.DataFrame, label_col: str = "cluster") -> pd.DataFrame:
    g = df.groupby(label_col)
    prof = pd.DataFrame({
        "clients": g.size(),
        "share_pct": g.size() / len(df) * 100,
        "avg_age": g["age"].mean(),
        "avg_satisfaction": g["satisfaction_score"].mean(),
        "avg_units": g["units_bought"].mean(),
        "avg_unit_price": g["avg_unit_price"].mean(),
        "avg_total_spend": g["total_spend"].mean(),
        "investor_pct": g["acquisition_purpose"].apply(lambda s: (s == "Investment").mean() * 100),
        "loan_pct": g["loan_applied"].apply(lambda s: (s == "Yes").mean() * 100),
        "company_pct": g["client_type"].apply(lambda s: (s == "Corporate").mean() * 100),
        "usa_pct": g["country"].apply(lambda s: (s == "USA").mean() * 100),
        "agency_pct": g["referral_channel"].apply(lambda s: (s == "Agency").mean() * 100),
        "client_ref_pct": g["referral_channel"].apply(lambda s: (s == "Client").mean() * 100),
    })
    return prof


def name_segments(prof: pd.DataFrame) -> dict:
    """Give every cluster a descriptive name from its own numbers (no fixed mapping),
    so the names stay correct if the data is refreshed."""
    names, used = {}, set()
    overall = {c: prof[c].mean() for c in prof.columns}

    def pick(cid, row):
        if row["company_pct"] > 50:
            base = "Corporate Buyers"
        elif row["investor_pct"] > 75:
            base = "Property Investors"
        elif row["investor_pct"] < 10 and row["loan_pct"] > 50:
            base = "Mortgage-Backed Home Buyers"
        elif row["investor_pct"] < 10 and row["loan_pct"] <= 50:
            base = "Cash Home Buyers"
        elif row["usa_pct"] < 40:
            base = "International Buyers"
        elif row["avg_age"] < prof["avg_age"].mean() - 3:
            base = "Younger Buyers"
        elif row["avg_age"] > prof["avg_age"].mean() + 3:
            base = "Mature Buyers"
        elif row["agency_pct"] > 50:
            base = "Agency-Led Buyers"
        else:
            base = "Mainstream Buyers"
        return base

    for cid, row in prof.iterrows():
        base = pick(cid, row)
        name = base
        n = 2
        while name in used:
            name = f"{base} ({n})"
            n += 1
        used.add(name)
        names[cid] = name
    return names


def run_full_pipeline(clients_raw: pd.DataFrame, props_raw: pd.DataFrame, k: int = 4):
    df = build_client_table(clients_raw, props_raw)
    X = encode_features(df)
    Z, scaler = scale_features(X)
    km, hc = fit_models(Z, k)
    df["cluster"] = km.labels_
    df["hier_cluster"] = hc.labels_
    prof = profile_clusters(df)
    names = name_segments(prof)
    df["segment"] = df["cluster"].map(names)
    return df, X, Z, km, hc, names
