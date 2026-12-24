"""Customer segmentation with K-Means.
Usage: python customer_segmentation.py [customers.csv]
Without a CSV, made-up sample data is generated."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Age", "AnnualIncome", "Orders", "TotalSpend", "RecencyDays"]

def sample_data(n=600, seed=42):
    r = np.random.default_rng(seed)
    # age, income, orders, spend, recency for four loose customer types
    types = [(24, 350000, 6, 8000, 30), (38, 1200000, 22, 90000, 15),
             (52, 900000, 5, 30000, 60), (33, 600000, 2, 4000, 200)]
    g = r.integers(0, 4, n)
    base = np.array(types, float)[g]
    df = pd.DataFrame(base * r.normal(1, 0.2, base.shape), columns=FEATURES)
    df = df.clip(lower=1).round().astype(int)
    df["Gender"] = r.choice(["Female", "Male"], n)
    df["Category"] = r.choice(["Electronics", "Fashion", "Home", "Books"], n)
    return df

df = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else sample_data()

# 1. Clean
df = df.dropna(subset=FEATURES).drop_duplicates().reset_index(drop=True)
# 2. Scale (log first for skewed money and count columns)
X = df[FEATURES].astype(float).copy()
for c in ["AnnualIncome", "Orders", "TotalSpend", "RecencyDays"]:
    X[c] = np.log1p(X[c])
X = StandardScaler().fit_transform(X)

# 3. Try each k
rows = []
for k in range(2, 9):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append((k, m.inertia_, silhouette_score(X, m.labels_)))
scores = pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])
print(scores.round(3).to_string(index=False))
k = int(scores.loc[scores.silhouette.idxmax(), "k"])
print(f"\nChosen k = {k} (highest silhouette)\n")

# 4. Final model and profiles
df["Segment"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
profile = df.groupby("Segment")[FEATURES].median()
profile["Customers"] = df.Segment.value_counts()
for c in ["Category", "Gender"]:
    if c in df:
        profile["Top" + c] = df.groupby("Segment")[c].agg(lambda s: s.mode()[0])
print(profile.to_string())
df.to_csv("segmented_customers.csv", index=False)
profile.to_csv("segment_profiles.csv")

# 5. Visualize
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
ax[0, 0].plot(scores.k, scores.inertia, "o-"); ax[0, 0].set(title="Elbow", xlabel="k")
ax[0, 1].plot(scores.k, scores.silhouette, "o-"); ax[0, 1].set(title="Silhouette", xlabel="k")
p = PCA(2).fit_transform(X)
for s in range(k):
    ax[1, 0].scatter(*p[df.Segment == s].T, s=10, label=f"Segment {s}")
ax[1, 0].set(title="Segments (PCA view)"); ax[1, 0].legend()
ax[1, 1].scatter(df.AnnualIncome, df.TotalSpend, c=df.Segment, cmap="tab10", vmin=0, vmax=9, s=10)
ax[1, 1].set(title="Income vs spend", xlabel="Annual income", ylabel="Total spend")
plt.tight_layout(); plt.savefig("segments.png", dpi=130)
