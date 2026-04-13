# Crop Price Prediction and Trend Analysis using Machine Learning

**MINI Project**

---

## What this project is about

I built this project to predict crop prices in India using historical monthly price data. The idea came from the fact that farmers and traders often struggle to plan because they don't know how prices will move next month. So I thought - can machine learning help with that?

The dataset has monthly average, minimum, and maximum prices for several crops from 2010 to 2025, sourced from Kaggle.

---

## Project Structure

```
Crop_Price_Prediction_Project/
│
├── data/
│   ├── crop_price.csv                  ← Original dataset
│   ├── crop_price_cleaned.csv          ← After cleaning (notebook 02)
│   └── crop_price_features.csv         ← After feature engineering (notebook 04)
│
├── notebooks/
│   ├── 01_data_loading_and_overview.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_linear_regression.ipynb
│   ├── 06_model_polynomial_regression.ipynb
│   ├── 07_model_random_forest.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── 09_comparative_analysis.ipynb
│
├── app/
│   └── streamlit_app.py               ← The dashboard
│
├── outputs/
│   ├── plots/                         ← All generated charts
│   └── models/                        ← Saved model files (.pkl)
│
└── README.md
```

---

## How to Run

### Step 1 - Install requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib jupyter
```

### Step 2 - Run the notebooks in order

Open each notebook in the `notebooks/` folder and run them from 01 to 09. Each one builds on the previous. You must run at least notebooks 01-04 before the Streamlit app works.

```bash
cd notebooks
jupyter notebook
```

### Step 3 - Launch the dashboard

```bash
cd app
streamlit run streamlit_app.py
```

---

## The Pipeline I Followed

```
Data Collection → Cleaning → EDA → Feature Engineering
    → Linear Regression
    → Polynomial Regression      → Evaluation → Comparison → Dashboard
    → Random Forest
```

### 1. Data Collection
Used a dataset from Kaggle containing monthly crop prices from India (national level). Covers crops like Maize, Wheat, Rice, Onion, Tomato, and Coconut from around 2010 to 2025.

### 2. Data Cleaning (Notebook 02)
- Converted date column to datetime format
- Filled one missing value in `change` column with 0 (first record of each crop)
- Verified price consistency (min ≤ modal ≤ max)
- Sorted by crop name and date

### 3. Exploratory Data Analysis (Notebook 03)
- Histograms and boxplots for each crop's price distribution
- Time trend charts showing 15+ years of price movement
- Seasonal analysis - which months tend to be more expensive
- Correlation heatmap to understand feature relationships

### 4. Feature Engineering (Notebook 04)
This was the most important step. I created:
- **Lag features** (1, 2, 3 months back): Past prices are strong predictors of current prices
- **Rolling averages** (3-month, 6-month): Capture the recent trend without being noisy
- **Time index**: `months_elapsed` helps linear models understand the long-term trend
- **Cyclical month encoding**: sin/cos encoding so January and December are "close"
- **Price spread**: Max - Min price as a volatility indicator

### 5. Models

**Linear Regression** - Simple baseline. Assumes price is a weighted combination of features. Surprisingly decent because lag features already carry a lot of information.

**Polynomial Regression (Degree 2)** - Extends linear regression to capture curved relationships. I used Ridge regularisation to prevent overfitting. Degree 3 showed signs of overfitting so I stuck with degree 2.

**Random Forest** - An ensemble of 200 decision trees. Handles non-linear patterns and feature interactions naturally. Used `max_depth=12` and `min_samples_leaf=5` to avoid overfitting.

### 6. Train-Test Split
Used time-based splitting (not random) because this is time series data. Tested both:
- 80% train / 20% test
- 70% train / 30% test

The 80-20 split gave slightly better results since the model had more data to learn from.

### 7. Evaluation Metrics
- **MAE**: Mean Absolute Error — average prediction error in ₹
- **RMSE**: Root Mean Squared Error — penalises large errors more
- **R²**: How much of the price variation the model explains (0 to 1, higher is better)
- **MAPE**: Mean Absolute Percentage Error — useful for comparing across crops with different price scales

---

## Results Summary

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | ~₹366.9 | ~₹777.8 | ~0.9714 |
| Polynomial Regression | ~₹493.8 | ~₹1073.27 | ~0.9456 |
| **Random Forest** | **~₹385.98** | **~₹736.57** | **~0.9744** |

*(Run notebook 08 or 09 to see actual numbers — they depend on the exact data)*

**Random Forest was the clear winner.** The non-linear crop price patterns were too complex for linear models to capture perfectly, but Random Forest handled them well.

---

## Challenges I Faced

1. **Data leakage risk**: My first version used the `change` column as a feature, but this is derived from the current and previous price, so it could leak information. I removed it and used lagged versions instead.

2. **Overfitting with Polynomial Regression**: When I tried degree 3, the training score was great but test score was worse. I had to add Ridge regularisation and drop back to degree 2.

3. **Mixed crops in one model**: Different crops have wildly different price scales (coconut vs maize). I handled this by including `crop_encoded` as a feature, but ideally you'd train separate models for each crop.

4. **Time series vs cross-sectional thinking**: I kept reminding myself not to shuffle the data for train-test split. Shuffling would let the model train on "future" data, which is cheating and would inflate metrics.

5. **Feature engineering took more time than modelling**: Building good lag and rolling features was the most impactful part of the whole project, even though it's not the glamorous part.

---


## Libraries Used

- `pandas`, `numpy` - data manipulation
- `matplotlib`, `seaborn` - visualisation
- `scikit-learn` - machine learning models and evaluation
- `streamlit` - dashboard
- `joblib` - model saving

---
