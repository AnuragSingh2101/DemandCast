# DemandCast

End-to-end demand forecasting, statistical evaluation, and interactive analytics platform built on 180,519 historical supply-chain transactions.

## Overview

DemandCast provides a reproducible pipeline from raw transactional CSVs to validated forecasting benchmarks and an interactive dashboard:
- **Data Engineering**: Ingestion, PII removal (30 columns), 7 automated data quality checks, and DuckDB multi-level weekly aggregation (`overall`, `category`, `market`, `region`, `category × market`).
- **Temporal Validation**: Leakage-free rolling-origin backtesting (52-week minimum training window, 4-week forecast horizon, 4-week step).
- **Statistical Rigor**: Evaluation across MAE, RMSE, WAPE, sMAPE, Bias, and MASE, with Diebold-Mariano significance tests and Holm-Bonferroni / Benjamini-Hochberg multiple-comparison corrections.
- **Interactive Dashboard**: 3-page Streamlit + Plotly application for demand overview, forecasting, and model comparison.

## Key Results

| Model | Avg MAE | Notes |
|-------|---------|-------|
| **Moving Average (4-week)** | **40.1** | Best overall; significantly outperforms ETS on 2/5 tested categories (*p* < 0.05) |
| Naive (Last Value) | 45.4 | Benchmark |
| ETS (Auto) | 45.4 | Fell back to naive due to weak trend/seasonality |
| Seasonal Naive | 89.9 | Poor fit due to weak annual seasonality |

> **Key Takeaway**: Rigorous rolling-origin backtesting and statistical testing demonstrated that a simple 4-week moving average outperforms complex statistical models on this dataset, preventing unnecessary model complexity in production.

## Dataset

DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS
- **Source**: [Mendeley Data](https://data.mendeley.com/datasets/8gx2fvg2k6/5) (CC BY 4.0)
- **Citation**: Constante, Fabian; Silva, Fernando; Pereira, Antonio (2019)
- **Scale**: 180,519 transactions aggregated into 162 weekly periods (`W-MON`) across 51 categories and 5 global markets.

## Architecture

```text
Raw CSV -> Ingestion -> Cleaning & PII Removal -> 7 Quality Checks -> DuckDB Aggregation (Parquet)
    ├── EDA & Data Audit Reports (reports/, notebooks/)
    └── Rolling-Origin Backtesting -> Baselines & ETS -> Statistical Evaluation -> Streamlit Dashboard
```

## Tech Stack

- **Data & Storage**: Python 3.12+, Pandas, NumPy, DuckDB, PyArrow
- **Modeling & Statistics**: SciPy, Statsmodels, Scikit-learn, XGBoost, LightGBM
- **Visualization & App**: Streamlit, Plotly
- **Quality & Tooling**: Pytest, Ruff, uv, GitHub Actions CI

## Installation & Usage

```powershell
# Clone and enter directory
git clone https://github.com/AnuragSingh2101/DemandCast.git
cd DemandCast

# Create virtual environment and install dependencies
uv sync

# Activate environment
.\.venv\Scripts\Activate.ps1

# Run ETL pipeline
python -m src.data.pipeline

# Run forecasting experiments
python scripts/run_forecasting.py

# Run unit tests
python -m pytest tests -v

# Launch dashboard
python -m streamlit run app/Home.py
```

## Project Structure

```text
DemandCast/
├── app/                    # Streamlit dashboard (Home.py)
├── data/                   # raw/, interim/, processed/, forecasts/ (gitignored)
├── docs/                   # Implementation status & interview cheat sheet
├── models/                 # Saved model artifacts (gitignored)
├── notebooks/              # 01_data_audit.ipynb, 02_eda.ipynb, 04_forecasting_experiments.ipynb
├── reports/                # Generated audit, EDA, and experiment reports
├── scripts/                # CLI scripts for data download, audit, EDA, and forecasting
├── src/
│   ├── data/               # ingestion.py, cleaning.py, validation.py, aggregation.py, pipeline.py
│   ├── evaluation/         # backtesting.py, metrics.py
│   └── models/             # baselines.py, ets_model.py, xgboost_model.py
├── tests/                  # Unit tests for ingestion, cleaning, validation, and aggregation
├── config.yaml             # Pipeline and model configuration
├── pyproject.toml          # Project metadata and dependencies
└── uv.lock                 # Locked dependency graph
```

## License

This project uses the DataCo dataset under CC BY 4.0. The code is MIT licensed.
