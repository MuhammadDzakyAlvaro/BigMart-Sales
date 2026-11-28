# BigMart Sales Prediction

Predicting product-level sales across retail outlets with machine learning, from raw data cleaning to a tuned Random Forest model and business recommendations.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-orange) ![Status](https://img.shields.io/badge/status-complete-green)

## Table of Contents

- [Business Problem](#business-problem)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Key Findings](#key-findings)
- [Results](#results)
- [Business Recommendations](#business-recommendations)
- [Limitations and Future Work](#limitations-and-future-work)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)

## Business Problem

BigMart is a retail chain operating outlets of different types, sizes, and locations, each selling a wide range of products. Sales vary a lot between products and between outlets, which makes demand hard to estimate by intuition. Poor estimates lead to overstock, stock-outs, and inefficient storage and distribution costs.

Sales data is available, but there is no analytical model that predicts `Item_Outlet_Sales` accurately, and it is unclear which variables drive sales at each outlet. As a result, stock, pricing, and shelf-display decisions are not optimal.

## Objectives

1. Explore the data to understand sales patterns, variable distributions, and the factors that affect product performance.
2. Build a regression model that estimates the sales value of each product at each outlet.
3. Use the model and its feature importance to support inventory management, pricing, product placement, and other data-driven decisions.

## Dataset

`Train.csv` contains **8,523 records** of product-outlet sales, covering **1,559 products** sold across **10 outlets**, with 12 columns. Source: [https://www.kaggle.com/code/yonatanrabinovich/bigmart-sales-data-analysis-and-prediction#5.-Preprocessing-and-Data-Analysis].

| Group | Columns |
|---|---|
| Item attributes | `Item_Identifier`, `Item_Weight`, `Item_Fat_Content`, `Item_Visibility`, `Item_Type`, `Item_MRP` |
| Outlet attributes | `Outlet_Identifier`, `Outlet_Establishment_Year`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type` |
| Target | `Item_Outlet_Sales` |

## Workflow

### 1. Data cleaning

| Issue | Treatment |
|---|---|
| `Item_Weight`: 1,463 missing values (17.2%) | Filled with the average weight of the same `Item_Identifier`, with the global median as a fallback, because each product has its own typical weight |
| `Outlet_Size`: 2,410 missing values (28.3%) | Filled with the most frequent size within the same `Outlet_Type`, because size follows outlet type |
| `Item_Fat_Content`: inconsistent labels (`LF`, `low fat`, `reg`) | Standardized into `Low Fat` and `Regular` |
| `Item_Visibility`: 526 zero values, which is not plausible for a product on sale | Replaced with the median visibility of the same item, with the global median as a fallback |
| `Item_Identifier`, `Outlet_Identifier`: high-cardinality IDs with no predictive meaning | Dropped after they had been used for imputation |
| `Outlet_Establishment_Year` | Converted into `Outlet_Age` (2025 minus the establishment year) |

No duplicate rows were found, and outliers in sales were kept because they are plausible in retail and carry real information.

### 2. Exploratory data analysis

Univariate and bivariate analysis, plus a correlation heatmap, covered every variable against the target.

<p align="center">
  <img src="assets/target_distribution.png" alt="Distribution of Item_Outlet_Sales" width="48%">
  <img src="assets/correlation_heatmap.png" alt="Correlation heatmap of numerical features" width="48%">
</p>
<p align="center">
  <img src="assets/mrp_vs_sales.png" alt="Item MRP versus sales" width="48%">
  <img src="assets/outlet_type_vs_sales.png" alt="Sales by outlet type" width="48%">
</p>

### 3. Feature engineering

| Technique | Applied to | Why |
|---|---|---|
| Binary encoding | `Item_Fat_Content` | Only two categories |
| Label encoding | `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type` | Few categories, and the tree-based models handle them well |
| One-hot encoding | `Item_Type` (16 categories) | No natural order between categories |
| `RobustScaler` | `Item_Visibility` | Heavily right-skewed with outliers |
| `MinMaxScaler` | `Item_MRP` | Wide price range, scaled to 0 to 1 |
| `StandardScaler` | `Item_Weight`, `Outlet_Age` | Roughly symmetric distributions |

The final feature matrix has 25 columns and is split 80/20 into 6,818 training and 1,705 test rows (`random_state=42`).

### 4. Modeling

Five regression models were compared, from a simple baseline to ensembles:

| Model | Role |
|---|---|
| Linear Regression | Baseline for comparison |
| Ridge Regression | L2 regularization to handle multicollinearity from encoded features |
| Lasso Regression | L1 regularization, which also acts as feature selection |
| Decision Tree Regressor | Captures non-linear relationships and feature interactions |
| Random Forest Regressor | Ensemble that reduces overfitting and stabilizes predictions |

The best baseline was then tuned with `GridSearchCV` (5-fold cross-validation, 48 parameter combinations, scored by RMSE).

## Key Findings

- **Price matters most.** `Item_MRP` has the strongest correlation with sales (about 0.57), and higher-priced products tend to sell more.
- **Outlet type drives sales.** Supermarket Type3 has the highest median sales, followed by Type1, while Grocery Stores sell the least. Tier 3 locations and larger outlets also trend higher.
- **Visibility does not guarantee sales.** `Item_Visibility` has a weak negative correlation with sales, so higher shelf exposure alone does not lift sales.
- **Fat content makes little difference** to sales, and product type shows similar medians across categories.
- **Tree-based models fit better** than linear ones, which points to non-linear relationships between the features and sales.

## Results

Baseline comparison on the held-out test set:

| Model | RMSE | R² |
|---|---|---|
| **Random Forest** | **1062.56** | **0.5846** |
| Ridge Regression | 1144.45 | 0.5181 |
| Lasso Regression | 1144.48 | 0.5181 |
| Linear Regression | 1144.48 | 0.5181 |
| Decision Tree | 1496.22 | 0.1763 |

After hyperparameter tuning, the Random Forest improves to **RMSE 1033.95** and **R² 0.6067**, using `n_estimators=200`, `max_depth=20`, `max_features='sqrt'`, `min_samples_leaf=2`, and `min_samples_split=2`.

Feature importance from the Random Forest agrees with the EDA:

| Rank | Feature | Importance |
|---|---|---|
| 1 | `Item_MRP` | 0.413 |
| 2 | `Outlet_Type` | 0.235 |
| 3 | `Item_Visibility` | 0.075 |
| 4 | `Item_Weight` | 0.061 |
| 5 | `Outlet_Age` | 0.056 |

Location type, outlet size, fat content, and the individual item types each contribute less than 0.01. The notebook's raw importance table also lists a row-position column named `index` (0.083), which is an artifact explained under [Limitations](#limitations-and-future-work) and is left out of the table above.

## Business Recommendations

1. **Keep improving the prediction model.** Favor ensemble or tree-based models, tune them further, and re-evaluate regularly on fresh data.
2. **Enrich the data.** Add promotions, discounts, seasonality, and sales trends over time to represent the business more fully.
3. **Use data-driven pricing.** Since `Item_MRP` is the most influential variable, adjust prices by product characteristics and by outlet type and location.
4. **Plan distribution and stock by outlet profile.** Outlet type, size, and location should guide stock allocation and product placement.

## Limitations and Future Work

- **Row-position feature.** `reset_index()` was called before the one-hot encoding step, which left an `index` column in the feature matrix. It carries no business meaning, and it ranks third in feature importance. Removing it and re-running the evaluation is the first improvement to make, and the reported scores may change slightly.
- **Preprocessing before the split.** Imputation statistics and scalers were fitted on the full dataset before the train/test split. Fitting them on the training set only (for example with a scikit-learn `Pipeline`) would give a stricter estimate of generalization.
- **Label encoding order.** `LabelEncoder` assigns codes alphabetically, so `Outlet_Size` is encoded as High=0, Medium=1, Small=2 rather than by true size order. This has little effect on tree models but matters for the linear ones.
- **Skewed target.** Sales are right-skewed. A log transform of the target and a gradient boosting model (for example XGBoost or LightGBM) are natural next experiments.
- **Single split.** Results come from one 80/20 split, so cross-validated test scores would be more robust.

## Repository Structure

```
.
├── Machine_Learning_Code.ipynb   # Full analysis: cleaning, EDA, feature engineering, modeling
├── Train.csv                     # Dataset
├── requirements.txt              # Python dependencies
├── assets/                       # Figures used in this README
└── README.md
```

The commentary inside the notebook is written in Indonesian.

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook Machine_Learning_Code.ipynb
```

> **Note:** the notebook calls `inplace=True` on column slices during cleaning, which no longer works in pandas 3.0, so `requirements.txt` pins pandas below 3.
