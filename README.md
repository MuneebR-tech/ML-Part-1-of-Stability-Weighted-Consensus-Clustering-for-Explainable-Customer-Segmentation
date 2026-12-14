# Stability-Weighted Consensus Clustering for Explainable Customer Segmentation (Assignment 1)

## Group Members
- **Muneeb Ur Rehman** (`F2024376357`) — Problem framing, Olist cleaning & leakage-free preprocessing pipeline, K-Means baseline, IEEE LaTeX report integration
- **Meesum Asgher** (`F2024376364`) — Peer-reviewed literature review, comparison table synthesis, dataset ethics & bias documentation
- **Hassaan Ikram** (`F2024376395`) — Exploratory data analysis, summary statistics & IQR outlier audit, research question refinement

**Course:** Machine Learning — Assignment 1 (Problem, Dataset and Preprocessing)  
**Institution:** Department of Artificial Intelligence, University of Management and Technology (UMT), Lahore, Pakistan

## Three-Dataset Portfolio & Original Sources
Our project tests stability-weighted consensus across three contrasting retail marketplaces (raw datasets are linked below, not uploaded to GitHub):
1. **Olist Brazilian E-Commerce (Primary A1 Dataset — `N = 93,357`, `p = 7`):** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (CC BY-NC-SA 4.0) — Sparse-frequency marketplace (97.0% one-time buyers).
2. **UCI Online Retail II (Companion — `N = 5,839`, `p = 7`):** https://archive.ics.uci.edu/dataset/502/online+retail+ii (CC BY 4.0) — High-repeat UK wholesale/gift retailer (27.6% one-time buyers).
3. **Instacart Online Grocery (Companion — `79,349` users, `1,320,588` cleaned order rows):** https://www.kaggle.com/competitions/instacart-market-basket-analysis — High-frequency US grocery cadence without price columns.

## Repository Structure
- `Assignment1_Olist_EDA_Preprocessing.ipynb` — Top-to-bottom runnable Jupyter notebook matching Report Sections I–VI
- `recreate_processed_data.py` — Reproduces Olist `train_processed.csv` (`74,685 x 7`) and `test_processed.csv` (`18,672 x 7`)
- `train_processed.csv` & `test_processed.csv` — Leakage-free 80/20 processed Olist splits
- `olist_preprocessing_params.json` & `olist_eda_summary_stats.csv` — Frozen Olist parameters and raw EDA stats
- `figures/` — All 5 IEEE report figures for Olist
- `companion_datasets/online_retail_ii/` — Already-processed Online Retail II files (`retail_processed.csv`, `retail_preprocessing_params.json`, `retail_pipeline_summary.json`, `retail_eda_summary_stats.csv`, `preprocess.py`)
- `companion_datasets/instacart/` — Instacart preprocessing script (`data_preprocessing.py`) and verified summary stats (`preprocessing_stats.json`) *(Note: Instacart's 92.8 MB `preprocessed_dataset.csv` is excluded to stay under GitHub's file-size limit and can be recreated directly via `data_preprocessing.py`)*

## Python Version & Libraries Used
- **Python:** `3.10.16` (compatible with Python 3.10+)
- **Libraries:** `pandas==2.0.0`, `numpy==1.26.3`, `matplotlib==3.6.0`, `seaborn==0.12.2`, `scikit-learn==1.4.0`

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Assignment1_Olist_EDA_Preprocessing.ipynb
```
