"""Group stations by their yearly pollution pattern (K-Means).

Usage:  python -m ml.clusters

Each station is described by 12 numbers: its median AQI in each calendar
month (2015 onwards, where the network is large enough). Only stations with
at least 365 scored days and data in all 12 months are used.

Features: the station's overall level (log of its mean AQI) plus the
*shape* of its year (each month divided by the station's mean), so stations
group by both how polluted they are and when. Features are standardised and
clustered with K-Means for k = 3..7; the k with the best silhouette score is
kept. Each cluster is then named from
its own profile (how high it is, and when it peaks) so the names come from
the data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA, MODELS = ROOT / "data", ROOT / "models"
MONTHS = list(range(1, 13))
K_RANGE = range(3, 8)


def station_profiles(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily[(daily["year"] >= 2015) & daily["aqi"].notna()]
    n = d.groupby("station_code", observed=True)["aqi"].size()
    prof = d.groupby(["station_code", "month"], observed=True)["aqi"].median().unstack()
    prof = prof.reindex(columns=MONTHS)
    keep = prof.notna().all(axis=1) & (n.reindex(prof.index) >= 365)
    prof = prof[keep]
    prof.index = prof.index.astype(str)
    return prof


def features(prof: pd.DataFrame) -> np.ndarray:
    level = prof.mean(axis=1)
    shape = prof.div(level, axis=0)
    return StandardScaler().fit_transform(np.column_stack([np.log(level), shape.to_numpy()]))


def name_cluster(profile: pd.Series) -> str:
    level = profile.mean()
    winter = profile[[11, 12, 1]].mean()
    monsoon = profile[[7, 8, 9]].mean()
    summer_rel = profile[[4, 5, 6]].mean() / level
    if winter / monsoon < 1.6:
        return "Clean and steady" if level < 90 else "Steady, moderate"
    if level >= 130:
        return "High all year, worst in winter" if summer_rel >= 0.75 else "Sharp winter peak"
    return "Moderate, winter rise"


def main() -> None:
    daily = pd.read_parquet(DATA / "aqi_daily.parquet")
    prof = station_profiles(daily)
    X = features(prof)

    scores = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        scores[k] = {"silhouette": float(silhouette_score(X, km.labels_)),
                     "inertia": float(km.inertia_)}
    best_k = max(scores, key=lambda k: scores[k]["silhouette"])
    km = KMeans(n_clusters=best_k, n_init=20, random_state=42).fit(X)

    labels = pd.Series(km.labels_, index=prof.index, name="cluster")
    cprof = prof.groupby(labels).median()
    # order clusters from cleanest to most polluted, then name them
    order = cprof.mean(axis=1).sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    labels = labels.map(remap)
    cprof = prof.groupby(labels).median()
    names = {c: name_cluster(cprof.loc[c]) for c in cprof.index}
    seen: dict[str, int] = {}
    for c in sorted(names):  # keep names unique
        base = names[c]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            names[c] = f"{base} ({seen[base]})"

    stations = pd.read_csv(DATA / "stations_clean.csv")
    stations["station_code"] = stations["station_code"].astype(str)
    out = labels.reset_index().merge(stations[["station_code", "city", "state", "latitude",
                                               "longitude"]], on="station_code", how="left")
    out["cluster_name"] = out["cluster"].map(names)
    out["mean_aqi"] = out["station_code"].map(prof.mean(axis=1)).round(1)

    MODELS.mkdir(exist_ok=True)
    out.to_csv(MODELS / "station_clusters.csv", index=False)
    cp = cprof.copy()
    cp.columns = [str(m) for m in cp.columns]
    cp.insert(0, "cluster_name", cp.index.map(names))
    cp.to_csv(MODELS / "cluster_profiles.csv")
    meta = {"k_scores": scores, "chosen_k": best_k, "stations_clustered": int(len(prof)),
            "names": {str(k): v for k, v in names.items()},
            "sizes": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()}}
    (MODELS / "cluster_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(cp.round(0).to_string())
    print(out.groupby("cluster_name")["state"].agg(lambda s: s.value_counts().head(4).to_dict()))


if __name__ == "__main__":
    main()
