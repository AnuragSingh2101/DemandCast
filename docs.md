# DemandCast — Project Guide & Resume Showcase

## 1. What We Built

**DemandCast** is an end-to-end demand forecasting, statistical evaluation, and prescriptive inventory planning platform built on **180,519 historical supply-chain transactions** (DataCo Smart Supply Chain dataset, 162 weekly periods across 51 categories and 5 global markets).

### End-to-End Pipeline
1. **Ingestion & Cleaning (`src/data/ingestion.py`, `src/data/cleaning.py`)**:
   - Loads raw ISO-8859-1 CSV data, normalizes column names, parses timestamps, and drops **30 PII/ID columns** for privacy and cleanliness.
2. **Automated Data Quality Validation (`src/data/validation.py`)**:
   - Runs **7 automated checks**: schema validation, missing values, duplicates, date continuity, target distribution, aggregation levels, and PII removal verification.
3. **Multi-Level Aggregation (`src/data/aggregation.py`)**:
   - Uses **DuckDB** to aggregate weekly demand (`W-MON`) across 5 levels (`overall`, `category`, `market`, `region`, `category_market`) and exports to **Parquet**.
4. **Leakage-Free Backtesting & Modeling (`src/evaluation/backtesting.py`, `src/models/`)**:
   - Evaluates 6 baseline models (Naive, Seasonal Naive, Moving Average 4/12, Historical Average, Ensemble) and ETS (Auto) using **rolling-origin backtesting** (52-week minimum training window, 4-week horizon, 4-week step).
5. **Statistical Evaluation (`src/evaluation/metrics.py`)**:
   - Computes MAE, RMSE, WAPE, sMAPE, Bias, and MASE, and runs **Diebold-Mariano** significance tests with **Holm-Bonferroni** / **Benjamini-Hochberg** multiple-comparison corrections.
   - **Key Finding**: A simple **4-week Moving Average** achieved the lowest average MAE (**40.1** vs. **45.4** for Naive and ETS), significantly outperforming ETS on 2/5 tested categories (*p* < 0.05).
6. **Prescriptive Inventory Planning (`src/evaluation/inventory.py`)**:
   - Translates forecast error (MAE), expected weekly demand, lead time, and target service level into **Cycle Stock**, **Safety Stock**, and **Reorder Point (ROP)**.
7. **Interactive Dashboard (`app/Home.py`)**:
   - A 3-page **Streamlit + Plotly** dashboard (Overview, Forecasting, Model Comparison) with theme-aware Light/Dark UI and an interactive **Prescriptive Inventory & Safety Stock Planner**.

---

## 2. Resume Bullet Points (Copy & Customize)

- **End-to-End Data & ML Pipeline**: *Built an end-to-end demand forecasting platform on 180K+ supply-chain transactions using Python, DuckDB, and Parquet, automating PII removal (30 columns) and 7 data quality checks.*
- **Statistical Rigor & Backtesting**: *Implemented leakage-free rolling-origin backtesting and Diebold-Mariano significance testing across 5 aggregation levels, demonstrating that a 4-week moving average (MAE 40.1) outperformed ETS (MAE 45.4) and prevented unnecessary model complexity.*
- **Prescriptive Analytics & Dashboard**: *Developed a 3-page interactive Streamlit and Plotly dashboard featuring a safety stock and reorder point planner that translates forecast error (MAE) into actionable inventory policies.*
- **Engineering & Testing**: *Maintained modular, linted (`ruff`) Python code with 69 passing unit tests (`pytest`) and reproducible dependency management (`uv`).*

---

## 3. Interview Talking Points

- **Why did a simple Moving Average beat ETS?**
  - Weekly category demand in this dataset lacks strong trend and annual seasonality, so complex models (ETS) overfit or fell back to naive. Rigorous backtesting and Diebold-Mariano testing proved that a 4-week Moving Average was both more accurate and simpler to maintain.
- **How did you prevent data leakage?**
  - Used `RollingOriginBacktester` with a strict temporal split (52-week minimum training window, 4-week horizon) so future observations never leak into training or feature windows.
- **How does this create business value?**
  - Beyond predicting demand, `compute_inventory_plan()` converts forecast error (MAE) and lead time into **Safety Stock** and **Reorder Points**, directly helping operations teams balance stockout risk against holding costs.
