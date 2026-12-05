import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from explainability import shap_isolation_forest as sx
from models import isolation_forest as ifm
from preprocessing.feature_engineering import build_features, if_feature_names
from utils.config import DATA_PROC, FIGS, METRICS, SENSORS
from utils.helpers import load_df, save_json
df = load_df(DATA_PROC / "cfg42_clean.csv.gz"); sc = load_df(DATA_PROC / "scores.csv.gz")
b = ifm.load()
Xf = pd.concat([df[SENSORS], build_features(df)], axis=1)[if_feature_names()]
idx = sc.index[sc["if_score"].notna()]
rng = np.random.default_rng(0)
samp = Xf.loc[rng.choice(idx, 1500, replace=False)].sort_index().dropna()
C, method = sx.contributions(b, samp)
S = sx.by_sensor(C)
imp = C.abs().mean().sort_values(ascending=False)
ev = pd.read_csv(DATA_PROC / "anomaly_events.csv", parse_dates=["debut", "fin"])
tops = []
for r in ev.head(5).itertuples():
    rows = sc.loc[r.debut:r.fin]; peak = rows["if_score"].idxmax()
    c1, _ = sx.contributions(b, Xf.loc[[peak]].fillna(0))
    tops.append({"instant": str(peak), "score": float(rows["if_score"].max()), "texte": sx.explain_text(c1.iloc[0]), "contrib_capteurs": sx.by_sensor(c1).iloc[0].round(4).to_dict()})
save_json({"methode": method, "importance_variables": imp.round(5).to_dict(), "importance_capteurs": S.abs().mean().round(5).to_dict(), "explications_top_evenements": tops}, METRICS / "explainability.json")
fig, ax = plt.subplots(figsize=(7, 5)); imp.head(15)[::-1].plot(kind="barh", ax=ax); ax.set_title(f"Importance moyenne |contribution| — {method}")
fig.tight_layout(); fig.savefig(FIGS / "06_if_importance.png", dpi=110)
print(method); print(imp.head(8)); [print(t["texte"]) for t in tops]
