# Are EU regions converging? (Data Analytics MDE-CO-02, Project C)

**Question:** Between 2012 and 2024, did the gap in income and employment between the EU's NUTS2 regions narrow, and for which regions does the answer not hold?

**Answer in one line:** Yes overall (σ and β convergence both hold), but it is driven by poorer *countries* catching up. Within countries, and among the old EU-14 member states, there is no robust convergence. Capital-city regions pull ahead.

## Folder structure
```
data/raw/                 Eurostat downloads (CSV) + download_log.csv (table codes, filters, dates)
src/fetch_data.py         downloads all data from the Eurostat API (free, no key)
src/build_notebook.py     generates the analysis notebook
notebooks/eu_convergence.ipynb        the analysis: code, figures and explanations (the report)
notebooks/eu_convergence.html         same, as a web page with code
notebooks/eu_convergence_report.html  same, without code (easier to read)
src/make_slide_figures.py charts used in the presentation -> figures/
deck/project/             source of the presentation slides (HTML)
requirements.txt
```

## Re-run everything from scratch
```
python -m venv .venv
.venv\Scripts\activate            (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/fetch_data.py          # downloads fresh data into data/raw/
python src/build_notebook.py      # writes notebooks/eu_convergence.ipynb
cd notebooks
jupyter nbconvert --to notebook --execute --inplace eu_convergence.ipynb
```
Or open `notebooks/eu_convergence.ipynb` in Jupyter / VS Code / Google Colab and run all cells. (In Colab, upload the `data/raw` folder and fix the `RAW` path in the first code cell.)

Note: if Eurostat revises its data, numbers may shift slightly from the ones written in the text cells.

## Data sources (Eurostat dissemination API)
| File | Eurostat table | What |
|---|---|---|
| gdp_pps_hab.csv | nama_10r_2gdp, unit PPS_EU27_2020_HAB | GDP per inhabitant, purchasing power standards |
| gdp_eur_hab.csv | nama_10r_2gdp, unit EUR_HAB | GDP per inhabitant, euro |
| emp_rate.csv | lfst_r_lfe2emprt | Employment rate, age 20-64 |
| youth_unemp.csv | yth_empl_110 | Youth unemployment rate 15-24 (downloaded; too many gaps to use) |
| emp_sector.csv | lfst_r_lfe2en2 | Employment by NACE sector, age 15-64 |
| population.csv | demo_r_d2jan | Population on 1 January (downloaded; not used in the final analysis) |

## Who did what
| Member | Role |
|---|---|
| Syed Tamjeed Ur Rahman (Tsyed@constructor.university) | Data collection & cleaning (`fetch_data.py`, region counts, NUTS issue); σ- and β-convergence; between/within decomposition; out-of-sample test |
| Syed Arshan Nehad (Asyed@constructor.university) | Robustness checks; employment convergence & clustering; interpretation, limitations, report and presentation |

## AI use declaration
*(required by the course: edit this to describe honestly how your team used AI)*
- **Tool / model:** Claude Code (Anthropic), model Claude Opus 5.5 (`claude-opus-5-5`), default settings, December 2026.
- **What it did:** helped choose between the four projects, wrote the data-download script and the analysis notebook, ran the analysis, and drafted the interpretation text and a Q&A preparation sheet.
- **Prompts:** we asked it to compare the four project options in the course briefing and recommend one for our team, then to set up and start the chosen project.
- **What we did / checked:** *(fill in: e.g. re-ran the pipeline, checked every number in the text against the outputs, checked the NUTS decision, rewrote sections in our own words)*
- **Compute/cost:** one interactive session; analysis runs in under a minute on a laptop.
