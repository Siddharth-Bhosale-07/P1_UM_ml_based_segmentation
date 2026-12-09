"""Run the full analysis and save figures + tables used in the research paper."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
import pipeline as P

sns.set_theme(style="whitegrid", font_scale=0.95)
PAL = ["#1f4e79", "#c55a11", "#2e7d32", "#7b3f98", "#b8860b"]
clients = pd.read_csv("data/clients.csv"); props = pd.read_csv("data/properties.csv")
df, X, Z, km, hc, names = P.run_full_pipeline(clients, props, k=4)
ev = P.evaluate_k(Z)
prof = P.profile_clusters(df, "segment")
prof.to_csv("outputs/segment_profile.csv")
df.to_csv("outputs/clients_with_segments.csv", index=False)
ev.to_csv("outputs/k_evaluation.csv", index=False)

# ---- EDA figures
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
df["acquisition_purpose"].value_counts().plot.bar(ax=ax[0,0], color=PAL[0], rot=0); ax[0,0].set_title("Acquisition purpose")
df["client_type"].value_counts().plot.bar(ax=ax[0,1], color=PAL[1], rot=0); ax[0,1].set_title("Client type")
df["referral_channel"].value_counts().plot.bar(ax=ax[0,2], color=PAL[2], rot=0); ax[0,2].set_title("Referral channel")
sns.histplot(df["age"], bins=20, ax=ax[1,0], color=PAL[0]); ax[1,0].set_title("Age distribution")
df["satisfaction_score"].value_counts().sort_index().plot.bar(ax=ax[1,1], color=PAL[3], rot=0); ax[1,1].set_title("Satisfaction score")
df["country"].value_counts().plot.bar(ax=ax[1,2], color=PAL[4], rot=45); ax[1,2].set_title("Country")
for a in ax.flat: a.set_xlabel(""); a.set_ylabel("")
plt.tight_layout(); plt.savefig("figures/eda_overview.png", dpi=160); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
sns.histplot(df["units_bought"], discrete=True, ax=ax[0], color=PAL[0]); ax[0].set_title("Units bought per client")
sns.histplot(df["avg_unit_price"]/1000, bins=30, ax=ax[1], color=PAL[1]); ax[1].set_title("Average unit price per client ($ thousand)")
sns.histplot(df["total_spend"]/1e6, bins=30, ax=ax[2], color=PAL[2]); ax[2].set_title("Total spend per client ($ million)")
for a in ax: a.set_xlabel(""); a.set_ylabel("")
plt.tight_layout(); plt.savefig("figures/eda_purchases.png", dpi=160); plt.close()

# ---- elbow + silhouette
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ev.k, ev.inertia, "o-", color=PAL[0]); ax[0].axvline(4, ls="--", color="grey"); ax[0].set_title("Elbow method (inertia)"); ax[0].set_xlabel("k")
ax[1].plot(ev.k, ev.silhouette, "o-", color=PAL[1]); ax[1].axvline(4, ls="--", color="grey"); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig("figures/k_selection.png", dpi=160); plt.close()

# ---- dendrogram
sample = np.random.RandomState(42).choice(len(Z), 300, replace=False)
fig, ax = plt.subplots(figsize=(11, 4.5))
dendrogram(linkage(Z[sample], "ward"), no_labels=True, color_threshold=0, above_threshold_color=PAL[0], ax=ax)
ax.set_title("Ward dendrogram (random sample of 300 clients)"); ax.set_ylabel("Merge distance")
plt.tight_layout(); plt.savefig("figures/dendrogram.png", dpi=160); plt.close()

# ---- PCA scatter
pcs = PCA(2, random_state=42).fit(Z); XY = pcs.transform(Z)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for i, seg in enumerate(sorted(df.segment.unique())):
    m = (df.segment == seg).values
    ax.scatter(XY[m,0], XY[m,1], s=10, alpha=.55, color=PAL[i], label=seg)
ax.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]*100:.0f}% variance)"); ax.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]*100:.0f}% variance)")
ax.set_title("Segments projected onto two principal components"); ax.legend(markerscale=2.5, fontsize=8)
plt.tight_layout(); plt.savefig("figures/pca_segments.png", dpi=160); plt.close()

# ---- segment size + profile
order = list(prof.sort_values("clients", ascending=False).index)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
prof.loc[order, "clients"].plot.bar(ax=ax[0], color=PAL[:4], rot=15); ax[0].set_title("Clients per segment"); ax[0].set_xlabel("")
for i, v in enumerate(prof.loc[order, "clients"]): ax[0].text(i, v+10, f"{v} ({v/len(df)*100:.0f}%)", ha="center", fontsize=9)
prof.loc[order, ["investor_pct","loan_pct","company_pct"]].rename(columns={"investor_pct":"Investor %","loan_pct":"Loan %","company_pct":"Corporate %"}).plot.bar(ax=ax[1], rot=15, color=PAL[:3])
ax[1].set_title("Behaviour mix by segment (%)"); ax[1].set_xlabel("")
plt.tight_layout(); plt.savefig("figures/segment_profile.png", dpi=160); plt.close()

# ---- geography: share of each segment in country
geo = pd.crosstab(df.country, df.segment, normalize="columns")*100
geo = geo.loc[df.country.value_counts().index]
ax = geo.plot.bar(figsize=(11, 4.5), color=PAL[:4], rot=0); ax.set_title("Country mix within each segment (% of segment)"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig("figures/geo_segments.png", dpi=160); plt.close()

# ---- referral heatmap
ref = pd.crosstab(df.segment, df.referral_channel, normalize="index")*100
fig, ax = plt.subplots(figsize=(6.5, 3.5)); sns.heatmap(ref, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax)
ax.set_title("Referral channel mix per segment (%)"); ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout(); plt.savefig("figures/referral_heatmap.png", dpi=160); plt.close()

# ---- stats used in text
from scipy import stats
facts = {
 "n_clients": len(df), "n_listings": len(props), "n_sold": int((props.listing_status=="Sold").sum()),
 "pct_investment": float((df.acquisition_purpose=="Investment").mean()*100),
 "pct_loan": float((df.loan_applied=="Yes").mean()*100), "pct_corp": float((df.client_type=="Corporate").mean()*100),
 "pct_usa": float((df.country=="USA").mean()*100), "pct_ca": float((df.region=="California").mean()*100),
 "mean_age": float(df.age.mean()), "mean_sat": float(df.satisfaction_score.mean()),
 "mean_units": float(df.units_bought.mean()), "mean_price": float(df.avg_unit_price.mean()), "mean_spend": float(df.total_spend.mean()),
 "ari": float(P.agreement(df.cluster, df.hier_cluster)),
 "sil4": float(ev.loc[ev.k==4,"silhouette"].iloc[0]), "sil2": float(ev.loc[ev.k==2,"silhouette"].iloc[0]), "sil5": float(ev.loc[ev.k==5,"silhouette"].iloc[0]),
 "pct_sat_corr_spend": float(df[["satisfaction_score","total_spend"]].corr().iloc[0,1]),
 "anova_spend_p": float(stats.f_oneway(*[g.total_spend for _,g in df.groupby("segment")]).pvalue),
 "anova_sat_p": float(stats.f_oneway(*[g.satisfaction_score for _,g in df.groupby("segment")]).pvalue),
 "anova_age_p": float(stats.f_oneway(*[g.age for _,g in df.groupby("segment")]).pvalue),
 "anova_price_p": float(stats.f_oneway(*[g.avg_unit_price for _,g in df.groupby("segment")]).pvalue),
 "chi_country_p": float(stats.chi2_contingency(pd.crosstab(df.segment, df.country))[1]),
 "chi_referral_p": float(stats.chi2_contingency(pd.crosstab(df.segment, df.referral_channel))[1]),
 "pca_var": [float(v) for v in pcs.explained_variance_ratio_],
 "top_regions": df.region.value_counts().head(5).to_dict(),
 "office_share": float((props[props.listing_status=="Sold"].unit_category=="Office").mean()*100),
 "avail": int((props.listing_status=="Available").sum()),
}
json.dump(facts, open("outputs/facts.json","w"), indent=1)
print(json.dumps(facts, indent=1)); print(prof.round(1).T.to_string())
