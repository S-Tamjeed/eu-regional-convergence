"""Presentation versions of the key charts -> figures/*.png. Run: python src/make_slide_figures.py
Same calculations as the notebook, styled for slides (large text, deck colours)."""
import pathlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.formula.api as smf

ROOT = pathlib.Path(__file__).resolve().parents[1]; RAW = ROOT / "data" / "raw"; OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
EU27 = ['AT','BE','BG','CY','CZ','DE','DK','EE','EL','ES','FI','FR','HR','HU','IE','IT','LT','LU','LV','MT','NL','PL','PT','RO','SE','SI','SK']
NEW13 = ['BG','CY','CZ','EE','HR','HU','LT','LV','MT','PL','RO','SI','SK']
INK, MUTED, BG, BLUE, ORANGE, GREY = "#14213D", "#4A5568", "#F7F6F1", "#2B59C3", "#D9731A", "#9AA3B2"
plt.rcParams.update({"font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "legend.fontsize": 20, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "font.family": "DejaVu Sans"})

def wide(n):
    d = pd.read_csv(RAW / f"{n}.csv"); d = d[d.geo.str[:2].isin(EU27)]
    return d.pivot(index="geo", columns="time", values="value")
pps, eur = wide("gdp_pps_hab"), wide("gdp_eur_hab")
main = pps.loc[:, 2012:2024].dropna()
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / name, dpi=100); plt.close(fig)

# 1 region counts
fig, ax = plt.subplots(figsize=(14, 6.5))
c = pps.notna().sum(); ax.plot(c.index, c.values, marker="o", lw=3, color=BLUE)
ax.axvspan(2012, 2024, color=BLUE, alpha=.08); ax.text(2018, 226, "main window\n2012–2024", ha="center", color=BLUE, fontsize=20)
ax.set_ylabel("regions with GDP data"); ax.set_ylim(215, 250); ax.grid(axis="y", alpha=.3)
save(fig, "counts.png")

# 2 sigma
fig, ax = plt.subplots(figsize=(14, 7.5))
sp, se = np.log(main).std(), np.log(eur.loc[main.index, 2012:2024]).std()
ax.plot(sp.index, sp.values, marker="o", lw=3.5, color=BLUE, label="PPS (real living standards)")
ax.plot(se.index, se.values, marker="s", lw=3, color=GREY, label="Euro (not price-adjusted)")
ax.annotate("2020: COVID", xy=(2020, sp[2020]), xytext=(2018.3, .45), arrowprops=dict(arrowstyle="->", color=MUTED), color=MUTED, fontsize=20)
ax.set_ylabel("spread (std. dev. of log GDP/head)"); ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", alpha=.3)
save(fig, "sigma.png")

# 3 beta scatter
g = pd.DataFrame({"growth": (np.log(main[2024]) - np.log(main[2012])) / 12 * 100, "log_start": np.log(main[2012]),
                  "new": main.index.str[:2].isin(NEW13)})
m = smf.ols("growth ~ log_start", g).fit()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.scatter(g[~g.new].log_start, g[~g.new].growth, s=55, color=BLUE, alpha=.7, label="EU-14 (old members)")
ax.scatter(g[g.new].log_start, g[g.new].growth, s=55, color=ORANGE, alpha=.85, marker="D", label="EU-13 (joined 2004+)")
xs = np.linspace(g.log_start.min(), g.log_start.max(), 50); ax.plot(xs, m.params.Intercept + m.params.log_start * xs, color=INK, lw=3, label="all regions: β = −1.5")
ax.set_xlabel("GDP per head in 2012 (log PPS)  →  richer"); ax.set_ylabel("growth per year 2012–24 (%)"); ax.legend(frameon=False); ax.grid(alpha=.3)
save(fig, "beta.png")

# 4 between vs within
L = np.log(main); cty = L.index.str[:2]
bw, wi = L.groupby(cty).mean().std(), L.groupby(cty).std().mean()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.plot(bw.index, bw.values, marker="o", lw=3.5, color=BLUE, label="between countries")
ax.plot(wi.index, wi.values, marker="s", lw=3.5, color=ORANGE, label="within countries")
for ser, col, dy in [(bw, BLUE, 0), (wi, ORANGE, 0)]:
    ax.text(2024.25, ser[2024], f"{ser[2024]:.3f}", va="center", color=col)
    ax.text(2011.75, ser[2012], f"{ser[2012]:.3f}", va="center", ha="right", color=col)
ax.set_ylim(0.28, 0.40)
ax.set_xlim(2010.2, 2026.0); ax.set_ylabel("spread (std. dev. of log GDP/head)"); ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", alpha=.3)
save(fig, "between_within.png")

# 5 holdout
def gf(a, b): return pd.DataFrame({"growth": (np.log(main[b]) - np.log(main[a])) / (b - a) * 100, "log_start": np.log(main[a]), "c": main.index.str[:2]})
tr, te = gf(2012, 2018), gf(2018, 2024); mt = smf.ols("growth ~ log_start", tr).fit()
mae = {"β-convergence\nmodel": (te.growth - mt.predict(te)).abs().mean(),
       "Own-country\naverage": (te.growth - te.c.map(tr.groupby("c").growth.mean())).abs().mean(),
       "EU average\ngrowth": (te.growth - tr.growth.mean()).abs().mean()}
fig, ax = plt.subplots(figsize=(14, 6.5))
bars = ax.barh(list(mae), list(mae.values()), color=[ORANGE, GREY, GREY], height=.55)
for b_, v in zip(bars, mae.values()): ax.text(v + .03, b_.get_y() + b_.get_height() / 2, f"{v:.2f} pp", va="center", fontsize=22)
ax.set_xlabel("prediction error, 2018–24 (MAE, pp of yearly growth) — lower is better"); ax.set_xlim(0, 2.6); ax.invert_yaxis()
save(fig, "holdout.png")
print("figures written to", OUT)
