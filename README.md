#  Business Sales Performance Analyzer

---

A full-featured, interactive **Streamlit dashboard** for end-to-end business sales analytics — from raw data ingestion to machine learning-powered predictions and actionable business recommendations.

---

##  Project Overview

This project is a **client-ready sales analytics application** built with Python and Streamlit. It accepts any CSV or Excel sales dataset, automatically detects and maps column roles, cleans the data, and surfaces insights across seven analytical tabs — including five embedded ML models.

The app is designed around a real-world analyst workflow:

- Upload messy sales data → auto-detect schema → clean it → explore KPIs → drill into products, geography, and customers → run ML models → export findings.

---

##  Features

###  Smart Column Detection Engine
- Scores every column against **20+ semantic roles** using weighted pattern matching and dtype validation
- Roles include: revenue, profit, discount, quantity, date, product, category, region, customer ID, order ID, and more
- Zero manual configuration needed — works out of the box on Superstore, Online Retail, and custom datasets

###  Auto-Cleaning Engine
- Strips whitespace and normalizes strings
- Coerces data types (dates, numerics)
- Removes cancelled/returned orders
- Handles missing values and derives computed columns (`_month`, `_quarter`, `_year`, `_profit_margin`)
- Every transformation is **fully logged** in the cleaning report panel

###  Seven Analytical Tabs

| Tab | Description |
|-----|-------------|
| **Revenue Trends** | Monthly / quarterly / yearly revenue, order volume, profit, and YoY comparisons |
| **Products** | Top products by revenue and profit, category breakdown, ABC analysis |
| **Geography** | Revenue and profit by country, region, or state with map-style ranking |
| **Customers** | Customer revenue distribution, repeat vs. one-time buyers, top-N customer analysis |
| **ML Models** | Five embedded machine learning models (see below) |
| **Insights** | Auto-generated business observations and actionable recommendations |
| **Raw Data** | Filterable data preview with a download button for the cleaned dataset |

###  Five Machine Learning Models

| Model | Algorithm | Output |
|-------|-----------|--------|
| **Profit Margin Predictor** | Gradient Boosting Regressor | R², CV-R², MAE, feature importance, discount-tier analysis |
| **Revenue Forecaster** | Gradient Boosting + seasonal features | 3-month forward forecast with MAE, RMSE, R² |
| **RFM Customer Segmentation** | K-Means Clustering (k=4) | Champions / Loyal / Needs Attention / At Risk segments with silhouette score |
| **Churn Classifier** | Random Forest Classifier | Accuracy, F1, precision, recall, top-20 high-risk customers |
| **Discount Impact Analyser** | LOWESS trend + density heatmap | Optimal discount rate per sub-category, profit margin impact |

###  KPI Dashboard
Dynamic headline metrics (auto-computed from detected columns):
- Total Revenue
- Unique Orders
- Units Sold
- Unique Customers
- Average Order Value
- Total Profit & Profit Margin (when profit column is available)

---

##  Tech Stack

| Layer | Library |
|-------|---------|
| UI Framework | `streamlit` |
| Data Processing | `pandas`, `numpy` |
| Visualisation | `plotly.express`, `plotly.graph_objects` |
| Machine Learning | `scikit-learn` |
| Models used | `GradientBoostingRegressor`, `RandomForestClassifier`, `KMeans` |
| Metrics | `r2_score`, `mean_absolute_error`, `mean_squared_error`, `silhouette_score`, `classification_report` |

---

##  Project Structure

```
├── app.py          # Main Streamlit application (single-file)
└── README.md       # This file
```

---

##  Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Install dependencies

```bash
pip install streamlit pandas numpy plotly scikit-learn openpyxl
```

### Run the app

```bash
python -m streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

##  Supported Datasets

The app accepts **any CSV or Excel file** that contains sales-related columns. It works out of the box with:

| Dataset | Source |
|---------|--------|
| Superstore Sales | [Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) |
| Online Retail (E-commerce) | [Kaggle](https://www.kaggle.com/datasets/carrie1/ecommerce-data) |
| Any custom sales dataset | CSV / XLSX / XLS |

**Column names do not need to match exactly.** The detection engine maps columns using fuzzy semantic matching — so `InvoiceDate`, `order_date`, and `PurchaseDate` are all recognised as the date column.

---

##  How It Works

```
Upload CSV/Excel
      │
      ▼
Auto-detect column schema (weighted pattern matching)
      │
      ▼
Auto-clean data (type coercion, nulls, duplicates, derived columns)
      │
      ▼
Compute KPIs → Render 7 analytical tabs
      │
      ├── Revenue Trends (time-series charts)
      ├── Products (ranking, Pareto)
      ├── Geography (regional breakdown)
      ├── Customers (distribution, top-N)
      ├── ML Models (5 models, cached)
      ├── Insights (auto-generated observations)
      └── Raw Data (filterable preview + CSV export)
```

---

##  Sample Insights Generated

- Best and worst performing months by revenue
- Revenue growth/decline percentage over the full period
- Top geographic market and its revenue share
- Product concentration (top-5 SKUs as % of total revenue)
- Loss-making orders count and total loss value
- 3-month revenue forecast vs. historical average
- Optimal discount rate per product sub-category

---

##  Deliverable

This application serves as a **client-ready analytics dashboard** that a data analyst could present to:
- A business owner tracking sales performance
- A startup founder optimising product mix and pricing
- An operations team monitoring regional performance

The cleaned dataset can be downloaded directly from the **Insights** tab for further offline analysis.

---

##  Skills Demonstrated

- Data wrangling & cleaning pipelines
- Semantic column detection and schema inference
- Business KPI design and visualisation
- Time-series analysis and forecasting
- Customer segmentation (RFM + K-Means)
- Churn prediction (classification)
- Profit margin regression and discount analysis
- Interactive dashboard development with Streamlit
- Business storytelling through data

---

##  Notes

- All ML models are **cached** with `@st.cache_data` — they only retrain when the dataset changes
- The app handles datasets of various shapes; missing columns gracefully disable the relevant features rather than crashing
- Sidebar column-mapping overrides allow manual correction if auto-detection misses a column

---

## Author

**[INAPAKURTHI RAJ VENKATA MANIKANTA]**
B.Tech — Data Science
Machine Learning Intern — Future Interns
LinkedIn: [Raj Venkata Manikanta Inapakurthi] | GitHub: [irvmani259]

------------------------------------------------