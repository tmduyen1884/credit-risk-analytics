# Retail Credit Risk Analytics (simulated data)

Tiếng Việt: [README_vi.md](README_vi.md)

A personal project that builds an end-to-end analysis workflow for a **simulated** retail loan portfolio of 32,000 loans: data reconciliation and cleaning, finding the strongest predictors of default, proposing an early-warning rule, assigning A–E credit ratings, routing loans into three review lanes, and a Power BI dashboard.

## Please read first

1. **The data is simulated.** `notebooks/00_tao_du_lieu_raw.py` generates it with Python (`numpy`, `seed = 42`). It is not real bank data, so the results illustrate the method and say nothing about a real portfolio.
2. **The project was built with the help of AI tools** (coding assistants).
3. **Language:** code comments, console messages and the Power BI dashboard labels are in **Vietnamese**. Column names and technical terms are in English. The table below translates the dashboard labels.
4. Default probability is built up by adding conditions in the generator, so some results (for example which rule wins) may reflect how the data was generated rather than a natural pattern.

## Repository layout

| Folder / file | Content |
|---|---|
| `notebooks/00` to `05` | Six scripts to run in order (generate data, SQL, cleaning, modelling, report export) |
| `sql/queries.sql` | Practice SQL queries on the `loans` table |
| `dashboard/` | Power BI file `credit_risk_dashboard.pbix`, screenshot, CSV data for the dashboard, DAX formulas |
| `data/` | Created when you run the scripts (not stored in the repo) |

## How to run

Environment used: Python 3.14 and the libraries in `requirements.txt`.

```
pip install -r requirements.txt
cd notebooks
python 00_tao_du_lieu_raw.py
python 01_sql_doi_soat_ngan_hang.py
python 02_sql_nang_cao_window_functions.py
python 03_kham_pha_va_lam_sach_data.py
python 04_mo_hinh_du_bao_rui_ro_ml.py
python 05_xuat_bao_cao_powerbi.py
```

Runs are reproducible (fixed random seed). Paths are resolved from the project folder, so the repo works wherever it is placed.

## Main results (on simulated data)

1. **Data reconciliation:** 800 loans with missing income were recovered from the existing debt-to-income (DTI) ratio, with a mean absolute error of 0.93% (versus 30.85% when estimated by regression).
2. **Strongest predictors of default:** credit score, debt-to-income ratio and number of past-due events. The 10% of borrowers with the highest DTI have a 47.55% default rate, against 19.69% for the whole portfolio.
3. **Early-warning rule:** "DTI above 0.46 **or** two or more past-due events". The rule flags 23.9% of loans (7,655). The flagged group has a 40.84% default rate and the rest 13.04%. The rule catches 49.62% of all defaults (3,126 of 6,300). It was chosen from 80 candidate rules and re-checked on data not used to choose it (F1 score 0.448 ± 0.011).
4. **A–E rating scale:** the default rate rises from 5.98% (grade A) to 62.59% (grade E), and every pair of adjacent grades is statistically separated.
5. **Three review lanes:** the green lane (automatic approval) holds 50.6% of loans with an 8.57% default rate, against 19.69% overall.

## Power BI dashboard

![Dashboard](dashboard/dashboard_screenshot.png)

- Four headline numbers: total loans outstanding, default rate by balance (21.69%), default rate by number of loans (19.69%), high-risk loan share (23.92%).
- Three charts: default rate by loan purpose, default rate by credit rating, review routing.
- DAX formulas are in `dashboard/DAX_DAN_MOT_LAN.txt` (Vietnamese descriptions).
- The `.pbix` file contains the loaded data. If you click Refresh, point the source to `dashboard/credit_risk_for_powerbi.csv` on your machine.

**Dashboard label translation**

| Vietnamese label | English |
|---|---|
| Tổng dư nợ (tỷ đồng) | Total loans outstanding (VND billion) |
| Nợ xấu theo dư nợ | Default rate by balance |
| Nợ xấu theo số hồ sơ | Default rate by number of loans |
| Tỷ lệ hồ sơ nguy cơ cao | High-risk loan share |
| Phân luồng thẩm định (số hồ sơ) | Review routing (number of loans): red = automatic block, yellow = in-depth review, green = automatic approval |
| Nợ xấu theo hạng tín dụng | Default rate by credit rating: A very good, B good, C fair, D substandard, E high risk |
| Nợ xấu theo mục đích vay | Default rate by loan purpose: Tieu dung = consumer, Mua nha = home purchase, Kinh doanh = business, Y te = medical, Mua xe = car purchase |

## Limitations

1. The data is simulated (see "Please read first").
2. With 32,000 loans all 80 of 80 rules pass the Bonferroni-adjusted significance test, so statistical significance no longer selects a rule; the rule was chosen by F1 score on held-out data.
3. A class-weighted decision tree (F1 0.457) is slightly ahead of the chosen rule (0.448). The rule was kept because it can be explained in one sentence.
4. The "net savings" metric (based on assumptions of 70% loss given default and 4% net interest margin) is **not used as an optimisation target**, because rejecting the entire portfolio scores higher than the chosen rule.
5. The test result on missing age (p = 0.0379) is a coincidence, because the missing cells were generated at random.
6. The rule flags almost a quarter of the portfolio, so the workload for manual review needs to be considered.
