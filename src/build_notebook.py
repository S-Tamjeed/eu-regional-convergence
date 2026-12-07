"""Builds notebooks/eu_convergence.ipynb from the cells below. Run: python src/build_notebook.py
(then execute it with: jupyter nbconvert --to notebook --execute --inplace notebooks/eu_convergence.ipynb)"""
import pathlib
import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Are EU regions converging?
**Data Analytics (MDE-CO-02), Fall 2026 · Final project, Project C**

**Question (one sentence):** Between 2012 and 2024, did the gap in income and employment between the EU's NUTS2 regions narrow, and for which regions does the answer *not* hold?

**Short answer:** Yes, the EU as a whole is converging: poorer regions grew faster and the spread between regions narrowed. But almost all of that is **poorer countries catching up with richer countries**. *Inside* countries, gaps did not close, and in the old member states (EU-14) there is no convergence at all.

| Section | What it does |
|---|---|
| 1 | Load data, keep EU27 NUTS2 regions, count regions per year |
| 2 | Exploratory look: distributions, outliers (Luxembourg, Ireland) |
| 3 | **Test 1: σ-convergence**: is the spread shrinking? (PPS vs euro) |
| 4 | **Test 2: β-convergence**: do poorer regions grow faster? |
| 5 | Where the answer does not hold: between vs within countries, old vs new member states |
| 6 | Out-of-sample check against baselines |
| 7 | Employment convergence |
| 8 | Clustering: which regions behave alike? |
| 9 | Robustness, limitations, conclusion |

Data: Eurostat, downloaded with `src/fetch_data.py` (free API, no key). See `data/raw/download_log.csv` for table codes and download dates.
""")

code(r"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
import warnings; warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3); plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

RAW = "../data/raw/"
EU27 = ['AT','BE','BG','CY','CZ','DE','DK','EE','EL','ES','FI','FR','HR','HU','IE','IT','LT','LU','LV','MT','NL','PL','PT','RO','SE','SI','SK']
NEW13 = ['BG','CY','CZ','EE','HR','HU','LT','LV','MT','PL','RO','SI','SK']   # joined 2004 or later
# capital-city regions (NUTS 2024 codes)
CAPITALS = ['AT13','BE10','BG41','CZ01','DK01','DE30','EE00','IE06','EL30','ES30','FR10','HR05','ITI4','CY00','LV00',
            'LT01','LU00','HU11','MT00','NL32','PL91','PT1A','RO32','SI04','SK01','FI1B','SE11']

def load(name):
    d = pd.read_csv(RAW + f"{name}.csv")
    return d[d.geo.str[:2].isin(EU27)]          # drop non-EU (TR, NO, RS, AL, ME, MK)

def wide(name):
    return load(name).pivot(index="geo", columns="time", values="value")

pps = wide("gdp_pps_hab")    # GDP per inhabitant, purchasing power standards
eur = wide("gdp_eur_hab")    # GDP per inhabitant, euro
emp = wide("emp_rate")       # employment rate 20-64, %
names = load("gdp_pps_hab").drop_duplicates("geo").set_index("geo").geo_name.str.replace("\ufffd", "é")  # one broken character in Eurostat's Brussels label
""")

md(r"""
## 1. How many regions do we actually have?
The slides warn that the number of regions is not constant, because NUTS boundaries were redrawn in 2013, 2016, 2021 and 2024. Eurostat publishes this table in the **latest NUTS version (2024)** and back-calculates older years where it can. Where it cannot, the cells are empty. So we count first.
""")

code(r"""
counts = pps.notna().sum()
fig, ax = plt.subplots(figsize=(8, 2.8))
counts.plot(ax=ax, marker="o"); ax.set_title("EU27 NUTS2 regions with GDP data, by year"); ax.set_ylabel("regions")
plt.show()
missing = pps.isna().sum(axis=1); print("Regions with gaps:"); print(missing[missing > 0].sort_values().to_string())
""")

md(r"""
**Reading:** 244 regions exist in the current classification, but only 224 have a complete 2000–2024 series. The gaps are:
- **Belgium**: missing 2000–2002.
- **Romania**: all 8 regions missing 2002–2011. Romania is one of the poorest and fastest-growing countries, so dropping it would *bias the answer against convergence*.
- **Mayotte (FRY5)**: only from 2014 (it became an outermost EU region in 2014).

**Decision:** the main analysis uses **2012–2024 with 243 regions** (every EU region except Mayotte). As a robustness check, a long window 2003–2024 uses 235 regions (without Romania). If both windows agree, the boundary problem is not driving the result.
""")

code(r"""
Y0, Y1 = 2012, 2024
main = pps.loc[:, Y0:Y1].dropna()
long = pps.loc[:, 2003:2024].dropna()
print(f"Main sample {Y0}-{Y1}: {len(main)} regions | Long sample 2003-2024: {len(long)} regions")
""")

md("## 2. Exploratory analysis")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(main[Y0], bins=40, alpha=.6, label=str(Y0)); axes[0].hist(main[Y1], bins=40, alpha=.6, label=str(Y1))
axes[0].set_title("GDP per head (PPS), EU27 NUTS2"); axes[0].set_xlabel("PPS per inhabitant"); axes[0].legend()
axes[1].hist(np.log(main[Y0]), bins=40, alpha=.6, label=str(Y0)); axes[1].hist(np.log(main[Y1]), bins=40, alpha=.6, label=str(Y1))
axes[1].set_title("Same, in logs"); axes[1].set_xlabel("log PPS per inhabitant"); axes[1].legend()
plt.tight_layout(); plt.show()
top = main[Y1].sort_values(ascending=False)
print("Richest 6:"); print(pd.DataFrame({"name": names[top.index[:6]], "PPS/head": top[:6]}).to_string())
print("\nPoorest 6:"); print(pd.DataFrame({"name": names[top.index[-6:]], "PPS/head": top[-6:]}).to_string())
""")

md(r"""
**Reading:** the distribution is right-skewed, with a few extreme regions on top, so we work in **logs**. Then the spread measures *relative* (percentage) gaps, which is what convergence is about.

The top of the ranking is not where people are richest. It is where **output is booked**:
- **Ireland's two regions** (Eastern & Midland, which includes Dublin, and Southern): GDP is inflated by profits of multinational companies booked in Ireland.
- **Luxembourg**: GDP is inflated by cross-border commuters (counted where they work, not where they live).

Section 9 checks that the result does not depend on these outliers.
""")

md(r"""
## 3. Test 1: σ-convergence (is the spread shrinking?)
σ (sigma) = standard deviation of log GDP per head across regions, computed for each year. If it falls over time, regions are getting more equal.

We compute it in **PPS** (adjusted for price levels, which is the right measure of living standards) and in **euro** (not adjusted), because the slides warn the two can differ.
""")

code(r"""
sig_pps = np.log(main).std()
sig_eur = np.log(eur.loc[main.index, Y0:Y1]).std()
sig_long = np.log(long).std()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(sig_pps, marker="o", label=f"PPS, {len(main)} regions"); ax.plot(sig_eur, marker="s", label="Euro, same regions")
ax.plot(sig_long, ls="--", color="grey", label=f"PPS long window, {len(long)} regions (no Romania)")
ax.set_title("σ-convergence: spread of log GDP per head across EU regions"); ax.set_ylabel("std. dev. of log GDP/head"); ax.legend()
plt.show()
print(pd.DataFrame({"PPS": sig_pps[[2012, 2018, 2024]], "Euro": sig_eur[[2012, 2018, 2024]]}).round(3))
print(f"\nPPS spread fell by {100*(1-sig_pps[2024]/sig_pps[2012]):.0f}%, euro spread by {100*(1-sig_eur[2024]/sig_eur[2012]):.0f}%")
""")

md(r"""
**Reading:**
- The spread falls almost every year, so there **is σ-convergence**.
- The only uptick is **2020 (COVID)**: the shock hit tourism-dependent Southern regions harder.
- The long window (2003–2024) shows the same downward trend, so this is not an artefact of the window choice.

**Euro vs PPS:** in euro the gap looks bigger *and* closes much faster (−21% vs −12%). This is because prices are lower in poorer countries. As they catch up, their prices also rise, which makes the gap look smaller in euro on top of any real catch-up (economists call this the Balassa–Samuelson effect). So the euro figure overstates real convergence. **We use PPS** because the question is about living standards, and PPS compares what people can actually buy.
""")

md(r"""
## 4. Test 2: β-convergence (do poorer regions grow faster?)
We regress each region's average annual growth rate on its starting income level:

$$ \text{growth}_{i,2012\to2024} = \alpha + \beta \cdot \log(\text{GDP/head}_{i,2012}) + \varepsilon_i $$

A **negative β** means regions that started poorer grew faster. Standard errors are heteroskedasticity-robust (HC1).
""")

code(r"""
def growth_frame(w, a, b):
    return pd.DataFrame({"growth": (np.log(w[b]) - np.log(w[a])) / (b - a) * 100,   # % per year
                         "log_start": np.log(w[a]), "country": w.index.str[:2],
                         "new_ms": w.index.str[:2].isin(NEW13), "capital": w.index.isin(CAPITALS)})

g = growth_frame(main, Y0, Y1)
beta = smf.ols("growth ~ log_start", g).fit(cov_type="HC1")
print(beta.summary().tables[1])
b = -beta.params.log_start / 100
print(f"\nβ = {beta.params.log_start:.2f}  (R² = {beta.rsquared:.2f}, n = {len(g)})")
print(f"Speed of convergence ≈ {100*b:.1f}% of the gap per year → half-life ≈ {np.log(2)/b:.0f} years")

fig, ax = plt.subplots(figsize=(8, 4.5))
for flag, lab, c in [(False, "EU-14 (old members)", "tab:blue"), (True, "EU-13 (joined 2004+)", "tab:orange")]:
    s = g[g.new_ms == flag]; ax.scatter(s.log_start, s.growth, s=14, alpha=.7, label=lab, color=c)
xs = np.linspace(g.log_start.min(), g.log_start.max(), 50)
ax.plot(xs, beta.params.Intercept + beta.params.log_start * xs, color="k", label=f"all regions, β = {beta.params.log_start:.2f}")
ax.set_xlabel(f"log GDP per head (PPS), {Y0}"); ax.set_ylabel(f"avg. annual growth {Y0}–{Y1}, %"); ax.legend()
ax.set_title("β-convergence: poorer regions in 2012 grew faster"); plt.show()
""")

md(r"""
**Reading:**
- β is **negative and highly significant**: a region 10% poorer in 2012 grew about 0.15 percentage points faster per year.
- Starting income explains about a quarter of the differences in growth (R² ≈ 0.25).
- The speed is slow: about 1.5% of the gap closes per year, so it would take **roughly 46 years to halve it**.

The scatter plot already hints at the catch: the orange points (newer member states) sit together in the top left. They are poor and growing fast *as a group*. Within the blue cloud (old member states), the slope looks much flatter. Section 5 tests this properly.
""")

md(r"""
## 5. Where does the answer *not* hold?
Three checks:
1. **Between vs within countries:** split the spread into the gap *between* country averages and the average gap *within* each country.
2. **Conditional β:** add country fixed effects. This asks whether poorer regions grow faster *than other regions in the same country*.
3. **Old vs new member states** separately.
""")

code(r"""
L = np.log(main); cty = L.index.str[:2]
between = L.groupby(cty).mean().std()          # spread of country averages
within = L.groupby(cty).std().mean()           # average spread inside countries (countries with >1 region)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(between, marker="o", label="between countries (spread of country means)")
ax.plot(within, marker="s", label="within countries (average spread inside a country)")
ax.set_title("Who is converging? Countries yes, regions inside countries no"); ax.set_ylabel("std. dev. of log GDP/head"); ax.legend(); plt.show()
print(pd.DataFrame({"between": between[[2012, 2024]], "within": within[[2012, 2024]]}).round(3))

cond = smf.ols("growth ~ log_start + C(country)", g).fit(cov_type="HC1")
rows = [("All regions, no controls", beta.params.log_start, beta.pvalues.log_start, len(g)),
        ("All regions, country fixed effects", cond.params.log_start, cond.pvalues.log_start, len(g))]
for flag, lab in [(False, "EU-14 only"), (True, "EU-13 only")]:
    m = smf.ols("growth ~ log_start", g[g.new_ms == flag]).fit(cov_type="HC1")
    rows.append((lab, m.params.log_start, m.pvalues.log_start, (g.new_ms == flag).sum()))
res = pd.DataFrame(rows, columns=["sample", "β", "p-value", "n"]).set_index("sample"); print(res.round(3))

sd_c = L.groupby(cty).std()
chg = (sd_c[2024] - sd_c[2012]).dropna().sort_values()
print("\nChange in within-country spread 2012→2024 (positive = diverging):"); print(chg.round(3).to_string())
old14 = L[~L.index.str[:2].isin(NEW13)].std(); print(f"\nSpread among EU-14 regions: {old14[2012]:.3f} (2012) → {old14[2024]:.3f} (2024)")
""")

md(r"""
**Reading: this is the key finding of the project.**
- The gap **between country averages** fell by about 15% (0.38 → 0.33).
- The average gap **within countries** did not move (0.295 → 0.299).
- With country fixed effects, β shrinks from −1.5 to about −0.3 (p = 0.085, **not significant at 5%**). Inside the same country, poorer regions do *not* reliably grow faster.
- **EU-14 (old members):** β is small and not significant, and their spread slightly *increased* (0.315 → 0.320). No convergence.
- **EU-13 (newer members):** clear convergence.
- Within-country spread grew most in **Ireland, Lithuania and Denmark**: the capital region pulls ahead of the rest.

**So the subset for which "yes, converging" does not hold is:** regions *within* the same country, and the old member states as a group. EU convergence is a **national catch-up story** (Poland, Romania, Baltics and others catching up with the EU average), not a story of every lagging region catching up.
""")

code(r"""
print("Average annual growth 2012-2024 (%), by group:")
print(g.groupby(["new_ms", "capital"]).growth.mean().rename(index={False: "no", True: "yes"}).unstack().round(2)
      .rename_axis(index="joined 2004+", columns="capital region"))
m_cap = smf.ols("growth ~ log_start + capital", g).fit(cov_type="HC1")
print(f"\nCapital-region premium, holding starting income fixed: +{m_cap.params['capital[T.True]']:.2f} pp/year (p = {m_cap.pvalues['capital[T.True]']:.3f})")
""")

md(r"""
**Reading:** compared with a region of the *same starting income*, a capital region grows over 1 percentage point a year faster. This **capital-city effect** explains why gaps inside countries persist even while countries converge.
""")

md(r"""
## 6. Does the convergence model predict out of sample?
The rubric asks to "beat a baseline, on data you held out". We split the period:
- **Train:** estimate β on 2012–2018.
- **Test:** use that β to predict each region's growth in 2018–2024 from its 2018 income.

We compare against two simple baselines: (a) every region grows at the 2012–2018 EU average; (b) every region grows at its own country's 2012–2018 average. The metric is mean absolute error (MAE) in percentage points of annual growth.
""")

code(r"""
tr = growth_frame(main, 2012, 2018); te = growth_frame(main, 2018, 2024)
m_tr = smf.ols("growth ~ log_start", tr).fit()
preds = {"β-convergence model": m_tr.predict(te),
         "Baseline: EU average growth": pd.Series(tr.growth.mean(), te.index),
         "Baseline: own-country average": te.country.map(tr.groupby("country").growth.mean())}
mae = pd.Series({k: (te.growth - p).abs().mean() for k, p in preds.items()}).sort_values()
print(mae.round(3).to_string())
print(f"\nβ in train period: {m_tr.params.log_start:.2f}   β re-estimated in test period: {smf.ols('growth ~ log_start', te).fit().params.log_start:.2f}")
""")

md(r"""
**Reading (an honest negative result):** the β-model does **not** beat the simple baselines for predicting an individual region's growth.
- The *direction* is stable: β is negative in both halves (−1.3 then −1.6), so convergence is a robust pattern *on average*.
- But starting income alone is a weak predictor of any single region's growth. 2018–2024 contains COVID and the 2022 energy shock, which hit regions very differently.

**Interpretation:** β-convergence describes the **average tendency** of the distribution. It is not a forecasting tool for individual regions. This is exactly why the country baseline performs relatively well: national conditions matter a lot.
""")

md(r"""
## 7. Employment convergence
Same two tests for the employment rate (age 20–64). For a rate we measure change in **percentage points** and spread as a plain standard deviation.
""")

code(r"""
e = emp.loc[emp.index.isin(main.index), Y0:Y1].dropna()
ge = pd.DataFrame({"change": e[Y1] - e[Y0], "start": e[Y0]})
mb = smf.ols("change ~ start", ge).fit(cov_type="HC1")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(e.std(), marker="o"); axes[0].set_title("σ: spread of employment rates (pp)")
axes[1].scatter(ge.start, ge.change, s=12, alpha=.7); xs = np.linspace(ge.start.min(), ge.start.max(), 20)
axes[1].plot(xs, mb.params.Intercept + mb.params.start * xs, color="k")
axes[1].set_xlabel(f"employment rate {Y0}, %"); axes[1].set_ylabel(f"change {Y0}–{Y1}, pp"); axes[1].set_title("β: lower employment → bigger rise")
plt.tight_layout(); plt.show()
print(f"n = {len(e)} regions; mean {e[Y0].mean():.1f}% → {e[Y1].mean():.1f}%; spread {e[Y0].std():.1f} → {e[Y1].std():.1f} pp")
print(f"β = {mb.params.start:.2f} (p = {mb.pvalues.start:.1e}): each extra pp of low starting employment → {-mb.params.start:.2f} pp extra gain")
""")

md(r"""
**Reading:** employment converged **more clearly than income**. The average rate rose about 8 points and the spread fell by about 17%.
- A region with a 10 pp lower employment rate in 2012 gained about 3 pp more by 2024.
- This is partly a **recovery effect**: 2012 was the bottom of the euro crisis in Spain and Greece, so their rates had the most room to bounce back.

**Caveat:** this sample has 227 regions, because some regions have no Labour Force Survey value for 2012 or 2024.
""")

md(r"""
## 8. Which regions behave alike? (clustering)
**Features** (8, all standardised):
- Income level: log GDP/head 2024
- Income growth 2012–2024
- Employment rate 2024
- Employment shares (average of 2023–24) in: industry, construction, trade/transport/hospitality, public sector (administration, education, health), business services

Youth unemployment and agriculture were left out because too many regions have missing (suppressed) values.

**Method:** k-means with k chosen by silhouette score and interpretability, checked against Ward hierarchical clustering. We then ask: are the clusters just countries?
""")

code(r"""
s = load("emp_sector"); s = s[s.time.isin([2023, 2024])].groupby(["geo", "nace_r2"]).value.mean().unstack()
share = lambda c: 100 * s[c] / s["TOTAL"]
F = pd.DataFrame({"log_gdp_2024": np.log(main[Y1]), "gdp_growth": g.growth, "emp_rate_2024": emp[Y1],
                  "industry": share("B-E"), "construction": share("F"), "trade_transport": share("G-I"),
                  "public": share("O-Q"), "business_services": share("M_N")}).loc[main.index].dropna()
print(f"Regions with all features: {len(F)} of {len(main)}  (dropped: {sorted(set(main.index) - set(F.index))})")
X = StandardScaler().fit_transform(F)
sil = {k: silhouette_score(X, KMeans(k, n_init=50, random_state=0).fit_predict(X)) for k in range(2, 9)}
print("Silhouette by k:", {k: round(v, 3) for k, v in sil.items()})
""")

md(r"""
**Choosing k:**
- Silhouette scores are low everywhere (about 0.2–0.26). Regions form a **continuum, not sharply separated groups**, and we say so.
- k = 3 scores marginally highest, but k = 4 scores almost the same and adds a clearly interpretable group (metropolitan service hubs). We choose **k = 4** and check its stability with a second method.
""")

code(r"""
K = 4
km = KMeans(K, n_init=50, random_state=0).fit(X); lab = pd.Series(km.labels_, F.index)
ward = AgglomerativeClustering(K, linkage="ward").fit_predict(X)
prof = F.groupby(lab).mean(); prof["regions"] = lab.value_counts()
# name clusters by their profile
def cname(r):
    if r.business_services == prof.business_services.max(): return "Metropolitan service hubs"
    if r.emp_rate_2024 == prof.emp_rate_2024.min(): return "Southern low-employment"
    if r.gdp_growth == prof.gdp_growth.max(): return "Eastern catch-up (industrial)"
    return "Core continental"
prof.index = [cname(r) for _, r in prof.iterrows()]; lab = lab.map(dict(zip(range(K), prof.index)))
display(prof.round(1))
for c in prof.index:
    idx = lab[lab == c].index
    print(f"{c}: top countries {pd.Series(idx.str[:2]).value_counts().head(5).to_dict()}")
print(f"\nAgreement k-means vs Ward (adjusted Rand index): {adjusted_rand_score(km.labels_, ward):.2f}")
print(f"Agreement clusters vs country: {adjusted_rand_score(lab, F.index.str[:2]):.2f}   vs old/new member state: {adjusted_rand_score(lab, F.index.str[:2].isin(NEW13)):.2f}")
""")

code(r"""
Z = pd.DataFrame(X, index=F.index, columns=F.columns).groupby(lab).mean()
fig, ax = plt.subplots(figsize=(9, 3.2)); im = ax.imshow(Z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
ax.set_xticks(range(len(Z.columns)), Z.columns, rotation=30, ha="right"); ax.set_yticks(range(len(Z)), Z.index)
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]): ax.text(j, i, f"{Z.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="std. deviations from EU mean"); ax.set_title("Cluster profiles"); plt.tight_layout(); plt.show()
""")

md(r"""
**Reading:** four interpretable types.

| Cluster | Profile | Typical regions |
|---|---|---|
| **Eastern catch-up (industrial)** | Lowest income, **fastest growth**, highest industry share | Poland, Czechia, Hungary, Romania, Bulgaria |
| **Core continental** | High income, high employment, slow growth, large public sector | Most of Germany, France, Austria, Northern Italy |
| **Southern low-employment** | Middle-low income, **lowest employment**, slow growth | Greece, Southern Spain and Italy |
| **Metropolitan service hubs** | Highest income, largest business-services share | **22 of the 27 capital regions** (Vienna, Brussels, Prague, Paris, Madrid, Warsaw, Bucharest…), plus almost all of the Netherlands and a few rich regions such as Oberbayern (Munich) and Hamburg |

**Geography or industrial structure?** Both, but not simply countries:
- Agreement with country labels is low (ARI ≈ 0.16), so most countries are split across clusters. For example, Prague sits with the other capitals, not with the rest of Czechia.
- The East/South split is partly geographic. The metropolitan cluster, however, is defined by **economic structure**, and it cuts across borders.
- k-means and Ward agree reasonably well (ARI ≈ 0.64), so the grouping is fairly stable.

This also links back to Section 5: the capital hubs are what keeps within-country gaps open.
""")

md(r"""
## 9. Robustness checks
Does the main answer survive (a) dropping the GDP outliers Ireland and Luxembourg, (b) the euro measure, and (c) the long window without Romania?
""")

code(r"""
def beta_row(lab, w, a, b):
    d = growth_frame(w, a, b); m = smf.ols("growth ~ log_start", d).fit(cov_type="HC1")
    mc = smf.ols("growth ~ log_start + C(country)", d).fit(cov_type="HC1")
    s = np.log(w[[a, b]]).std()
    return (lab, len(d), m.params.log_start, m.pvalues.log_start, mc.params.log_start, mc.pvalues.log_start, s[a], s[b])
no_ie_lu = main[~main.index.str[:2].isin(["IE", "LU"])]
rob = pd.DataFrame([beta_row("Main: PPS 2012-24", main, 2012, 2024),
                    beta_row("Without Ireland & Luxembourg", no_ie_lu, 2012, 2024),
                    beta_row("Euro instead of PPS", eur.loc[main.index], 2012, 2024),
                    beta_row("Long window 2003-24 (no Romania)", long, 2003, 2024)],
                   columns=["check", "n", "β", "p", "β within country", "p (within)", "σ start", "σ end"]).set_index("check")
rob.round(3)
""")

md(r"""
**Reading:** in every check the overall β is negative and significant, and σ falls. The within-country β is always **4 to 11 times smaller**. It is not significant at 5% in three of the four checks (p = 0.09–0.32). Without Ireland and Luxembourg it becomes borderline significant (p = 0.04), but at −0.39 it is still small: about 0.4% of the gap closed per year, so it would take roughly 180 years to halve.

The main conclusion does not depend on outliers, currency unit or window. The fair wording is: within countries, convergence is **at best very slow**, and not robustly different from zero.

## 10. Limitations: what would change the conclusion
1. **GDP is counted where people work, not where they live.** Commuter belts (e.g. around Brussels, Prague, Hamburg) look poorer than their residents are, and core cities look richer. Disposable household income per head would be a better welfare measure.
2. **GDP in Ireland is inflated** by multinational profit booking, so it is not household income. The result survives dropping Ireland (Section 9).
3. **NUTS 2024 back-casting:** Eurostat estimates older years for redrawn regions. Romania's 2002–2011 gap forced a shorter main window. The long window agrees, but without Romania.
4. **Unweighted regions:** a region with 0.3 million people counts as much as one with 12 million. A population-weighted spread might differ.
5. **Association, not cause:** we cannot say that *cohesion funding* caused convergence. EU accession, foreign investment and capital flows all happened at the same time. A causal answer would need, for example, comparing regions just above and below the 75%-of-EU-average funding threshold.
6. **Shocks in the window:** COVID (2020) and the energy crisis (2022) hit regions unequally. This is one reason β predicts individual regions poorly (Section 6).
7. **Clustering:** low silhouette scores mean the groups are tendencies, not hard categories. 3 regions were dropped for missing sector data.

**What would overturn the conclusion?** If disposable income or population-weighted measures showed within-country convergence, or if the East's growth stalled. The national catch-up that drives the EU-level result is concentrated in a few large countries (Poland and Romania), so a stall there would matter most.

## 11. Conclusion (for a non-technical reader)
- **Yes, EU regions are converging**, both in income (spread down 12% in real terms, poorer regions growing faster) and even more clearly in employment.
- **The convergence is between countries, not within them.** Poorer member states, especially in Central and Eastern Europe, are catching up as a whole.
- Inside countries, the gap between the capital city and the rest is stable or growing. Old member states show no convergence at all.
- **Policy implication:** national catch-up is working. If the goal of cohesion policy is *every* lagging region (as opposed to every lagging country), then its biggest challenge is the pull of capital-city regions, and the left-behind regions inside richer countries such as Southern Italy and parts of France.
- At the current pace, the overall gap would take about 46 years to halve.

**AI use declaration:** see `README.md`.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "eu_convergence.ipynb"; out.parent.mkdir(exist_ok=True)
nbf.write(nb, out); print("wrote", out)
