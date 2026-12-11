# Predicting S&P 500 Sectors with Financial Ratios and Market Risk

STAT 226 Final Consulting Project. Sean Le, Kenyon College, Fall 2026

## Overview

This project asks three questions:

1. Can a company's financial and market-risk profile predict its S&P 500 sector? (kNN, Naive Bayes, Random Forest)
2. Do companies naturally group into sectors, or into something else? (k-means clustering)
3. Which sectors had the best risk-adjusted returns from 2013 to 2018? (bootstrap confidence intervals for Sharpe ratios)

The full write-up is in the project report (PDF).

## Files

| File | What it does |
|---|---|
| `Final_Project_CleanUp.R` | Loads and cleans both data sets, builds the 8 predictors, calculates volatility and beta, and creates the daily sector returns. Also has the exploratory summaries and plots. |
| `Final_Project_Modeling.R` | Fits kNN, Naive Bayes and Random Forest, runs k-means clustering, and bootstraps the Sharpe ratios. Needs the objects created by the clean-up file. |
| `Final_Project_Appendix.R` | All of the code from both files in one script that runs from start to finish. It matches the appendix of the report. |
| Project report (PDF) | The final report: introduction, data, methods, results, conclusions and references. |

## Data

Download both data sets from Kaggle:

- **S&P 500 Companies with Financial Information** (Payton Fisher): `financials.csv`
- **S&P 500 stock data** (Cam Nugent): `all_stocks_5yr.csv`

## How to run

**Option 1: one script (easiest).** Open `Final_Project_Appendix.R` and run the whole file. R will ask you to choose two files: first `financials.csv`, then `all_stocks_5yr.csv`.

**Option 2: two scripts.**

1. In RStudio, import `financials.csv` and `all_stocks_5yr.csv` (Import Dataset → From Text (base)), keeping the names `financials` and `all_stocks_5yr`.
2. Run `Final_Project_CleanUp.R`. It creates `stocks_full` (478 companies, 8 predictors) and `sector_wide` (1,258 days of sector returns).
3. Run `Final_Project_Modeling.R` in the same R session.

## Required packages

```r
install.packages(c("tidyverse", "tidymodels", "kknn", "discrim",
                   "klaR", "randomForest", "mdsr", "mosaic"))
```

## Reproducibility

Random steps use fixed seeds: `set.seed(226)` for the train/test split, cross-validation, random forests, k-means, and the bootstrap. Running the code as written reproduces the results in the report.

## Thank you Prof. Brian Jones for the results of this Project.
