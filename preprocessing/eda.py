"""Analyse exploratoire : figures (matplotlib) + statistiques agrégées."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from utils.config import ALARMS, FIGS, SENSORS, UNITS, METRICS


def run_eda(df):
    FIGS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    h = df[SENSORS].resample("1h").mean()
    fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    for a, c in zip(ax, SENSORS):
        a.plot(h.index, h[c], lw=.5)
        a.axhline(ALARMS[c], color="r", ls="--", lw=.8)
        a.set_ylabel(f"{c}\n[{UNITS[c]}]", fontsize=8)
    fig.suptitle("Capteurs (moyenne horaire) — seuils d'alarme en pointillés rouges")
    fig.tight_layout(); fig.savefig(FIGS / "01_timeseries.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
    for a, c in zip(ax, SENSORS):
        a.hist(df[c].dropna(), bins=80); a.set_title(c); a.axvline(ALARMS[c], color="r", ls="--")
    fig.tight_layout(); fig.savefig(FIGS / "02_histograms.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
    for a, c in zip(ax, SENSORS):
        a.boxplot(df[c].dropna(), vert=True, showfliers=False); a.set_title(c)
    fig.tight_layout(); fig.savefig(FIGS / "03_boxplots.png", dpi=110); plt.close(fig)

    run = df[df["model_mask"]][SENSORS]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(run.corr(), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Corrélations (marche, régime 2)")
    fig.tight_layout(); fig.savefig(FIGS / "04_correlation.png", dpi=110); plt.close(fig)

    miss = df[SENSORS].isna().groupby(df.index.to_period("M")).mean() * 100
    ax = miss.plot(kind="bar", figsize=(11, 3.5)); ax.set_ylabel("% manquants")
    plt.tight_layout(); plt.savefig(FIGS / "05_missing_by_month.png", dpi=110); plt.close()

    for name, rule in (("daily", "D"), ("weekly", "W"), ("monthly", "MS")):
        g = df[SENSORS].resample(rule).agg(["mean", "std", "min", "max"])
        g.columns = ["_".join(c) for c in g.columns]
        g.to_csv(METRICS / f"stats_{name}.csv")
