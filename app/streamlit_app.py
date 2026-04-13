"""
Crop Price Prediction Dashboard
Mini Project - Streamlit App

This app lets you explore crop price trends and get predictions
from the three models I trained in this project.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Price Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Styling ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
        border-left: 4px solid #2196F3;
    }
    .stMetric label { font-size: 13px !important; }
    h1 { color: #1a5276; }
    h2 { color: #1a5276; border-bottom: 2px solid #2196F3; padding-bottom: 5px; }
</style>
""", unsafe_allow_html=True)

# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/crop_price_cleaned.csv', parse_dates=['month'])
    except FileNotFoundError:
        df = pd.read_csv('../data/crop_price_cleaned.csv', parse_dates=['month'])
    return df.sort_values(['commodity_name', 'month']).reset_index(drop=True)

@st.cache_data
def load_feature_data():
    try:
        df = pd.read_csv('data/crop_price_features.csv', parse_dates=['month'])
    except FileNotFoundError:
        df = pd.read_csv('../data/crop_price_features.csv', parse_dates=['month'])
    return df.sort_values('month').reset_index(drop=True)

# ─── FIX 1: Live Price Fetch ─────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_live_price(crop_name):
    """
    Try the data.gov.in AGMARKNET API for today's price.
    If it fails for any reason, returns None and we fall back to the dataset.
    """
    try:
        import urllib.request, json
        crop_map = {
            'Maize': 'Maize', 'Wheat': 'Wheat', 'Rice': 'Rice',
            'Onion': 'Onion', 'Tomato': 'Tomato', 'Coconut': 'Coconut'
        }
        query_crop = crop_map.get(crop_name, crop_name)
        url = (
            "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
            f"?api-key=579b464db66ec23bdd000001cdd3946e44ce4aab825a4ac9e5e5bef"
            f"&format=json&filters[commodity]={query_crop}&limit=1&sort[arrival_date]=desc"
        )
        req = urllib.request.urlopen(url, timeout=4)
        data = json.loads(req.read())
        if data.get('records') and len(data['records']) > 0:
            rec = data['records'][0]
            modal = float(rec.get('modal_price', 0))
            arr_date = rec.get('arrival_date', '')
            if modal > 0:
                return modal, arr_date, True
    except Exception:
        pass
    return None, None, False

# ─── Train Models ─────────────────────────────────────────────────────────────
@st.cache_resource
def train_models(df_feat):
    """Train all models and return them. Cached so we only train once."""
    feature_cols_full = [
        'year', 'month_num', 'months_elapsed', 'month_sin', 'month_cos',
        'price_lag_1', 'price_lag_2', 'price_lag_3',
        'rolling_mean_3', 'rolling_mean_6',
        'price_spread_lag1', 'crop_encoded'
    ]
    feature_cols_poly = [
        'months_elapsed', 'month_sin', 'month_cos',
        'price_lag_1', 'price_lag_2', 'price_lag_3',
        'rolling_mean_3', 'rolling_mean_6', 'crop_encoded'
    ]
    target_col = 'avg_modal_price'

    X_full = df_feat[feature_cols_full]
    y = df_feat[target_col]

    split = int(0.80 * len(X_full))
    X_train = X_full.iloc[:split]
    X_test  = X_full.iloc[split:]
    y_train = y.iloc[:split]
    y_test  = y.iloc[split:]

    # Linear Regression
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    lr = LinearRegression().fit(X_train_s, y_train)

    # Polynomial Regression
    X_train_p = X_train[feature_cols_poly]
    X_test_p  = X_test[feature_cols_poly]
    poly_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('poly',   PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge',  Ridge(alpha=1.0))
    ])
    poly_pipe.fit(X_train_p, y_train)

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        min_samples_split=10, max_features='sqrt', random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # ── FIX 2: Predict on BOTH train and test ─────────────────────────────
    yp_train_lr   = lr.predict(X_train_s)
    yp_test_lr    = lr.predict(X_test_s)
    yp_train_poly = poly_pipe.predict(X_train_p)
    yp_test_poly  = poly_pipe.predict(X_test_p)
    yp_train_rf   = rf.predict(X_train)
    yp_test_rf    = rf.predict(X_test)

    def metrics_row(name, ytr, yptr, yte, ypte):
        return {
            'Model':      name,
            'Train MAE':  round(mean_absolute_error(ytr, yptr),  2),
            'Train RMSE': round(np.sqrt(mean_squared_error(ytr, yptr)), 2),
            'Train R²':   round(r2_score(ytr, yptr), 4),
            'Test MAE':   round(mean_absolute_error(yte, ypte),  2),
            'Test RMSE':  round(np.sqrt(mean_squared_error(yte, ypte)), 2),
            'Test R²':    round(r2_score(yte, ypte), 4),
        }

    perf = pd.DataFrame([
        metrics_row('Linear Regression',     y_train, yp_train_lr,   y_test, yp_test_lr),
        metrics_row('Polynomial Regression', y_train, yp_train_poly, y_test, yp_test_poly),
        metrics_row('Random Forest',         y_train, yp_train_rf,   y_test, yp_test_rf),
    ])

    # Attach predictions back to the full df_feat (train + test together)
    df_preds = df_feat.copy()
    df_preds['pred_rf']   = np.concatenate([yp_train_rf,   yp_test_rf])
    df_preds['pred_lr']   = np.concatenate([yp_train_lr,   yp_test_lr])
    df_preds['pred_poly'] = np.concatenate([yp_train_poly, yp_test_poly])
    df_preds['split']     = ['train'] * split + ['test'] * (len(df_feat) - split)

    # Keep old test_df key for backward compatibility
    test_df = df_feat.iloc[split:].copy()
    test_df['pred_lr']   = yp_test_lr
    test_df['pred_poly'] = yp_test_poly
    test_df['pred_rf']   = yp_test_rf

    return {
        'lr': lr, 'scaler': scaler,
        'poly': poly_pipe,
        'rf': rf,
        'perf': perf,
        'test_df': test_df,
        'df_preds': df_preds,
        'feature_cols_full': feature_cols_full,
        'feature_cols_poly': feature_cols_poly,
        'split_idx': split
    }


# ─── FIX 3: Auto-compute features from date only ────────────────────────────
def build_input_from_date(df_feat, crop_name, target_month, target_year):
    """
    Given just a crop + month + year, pull all lag/rolling values
    from the historical data automatically. User enters nothing extra.
    """
    min_date = df_feat['month'].min()
    crop_df  = df_feat[df_feat['commodity_name'] == crop_name].sort_values('month')
    target_dt = pd.Timestamp(year=int(target_year), month=int(target_month), day=1)
    past = crop_df[crop_df['month'] < target_dt]

    if len(past) < 6:
        return None, "Not enough historical data before this date. Please pick a later date."

    prices = past['avg_modal_price'].values
    lag1   = prices[-1]
    lag2   = prices[-2] if len(prices) >= 2 else lag1
    lag3   = prices[-3] if len(prices) >= 3 else lag2
    roll3  = float(np.mean(prices[-3:]))
    roll6  = float(np.mean(prices[-6:]))
    spread = float(past['avg_max_price'].iloc[-1] - past['avg_min_price'].iloc[-1])

    months_el = (int(target_year) - min_date.year) * 12 + (int(target_month) - min_date.month)
    month_sin = np.sin(2 * np.pi * int(target_month) / 12)
    month_cos = np.cos(2 * np.pi * int(target_month) / 12)
    crop_enc  = sorted(df_feat['commodity_name'].unique()).index(crop_name)

    return {
        'year': int(target_year), 'month_num': int(target_month),
        'months_elapsed': months_el,
        'month_sin': month_sin, 'month_cos': month_cos,
        'price_lag_1': lag1, 'price_lag_2': lag2, 'price_lag_3': lag3,
        'rolling_mean_3': roll3, 'rolling_mean_6': roll6,
        'price_spread_lag1': spread, 'crop_encoded': crop_enc
    }, None


# ─── Main Layout ─────────────────────────────────────────────────────────────
st.title("🌾 Crop Price Prediction & Trend Analysis")
st.markdown("*ML Project — using Linear Regression, Polynomial Regression, and Random Forest*")
st.markdown("---")

with st.spinner("Loading data..."):
    df = load_data()

try:
    df_feat = load_feature_data()
    models_ready = True
except Exception as e:
    st.warning(f"Feature dataset not found. Run notebooks 01-04 first. ({e})")
    models_ready = False

# Sidebar
st.sidebar.header("Controls")
selected_crop = st.sidebar.selectbox(
    "Select Crop",
    sorted(df['commodity_name'].unique())
)
selected_tab = st.sidebar.radio(
    "Go to Section",
    ["Price Trends", "Model Predictions", "Model Comparison", "Predict a Month"]
)

# ─── Tab: Price Trends ────────────────────────────────────────────────────────
if selected_tab == "Price Trends":
    st.header(f"Price Trends — {selected_crop}")

    crop_df = df[df['commodity_name'] == selected_crop].sort_values('month').copy()

    col1, col2, col3, col4 = st.columns(4)

    from datetime import date as _date
    today = _date.today()

    # Check if today's month is already in the dataset for this crop
    today_ts = pd.Timestamp(year=today.year, month=today.month, day=1)
    crop_this_month = crop_df[crop_df['month'] == today_ts]

    if len(crop_this_month) > 0:
        # Today's data already in dataset — just show it directly
        todays_price = crop_this_month['avg_modal_price'].iloc[0]
        col1.metric(
            label=f"Today's Price ({today.strftime('%b %Y')})",
            value=f"₹{todays_price:,.0f}"
        )
        st.caption(f"Showing the recorded modal price for {today.strftime('%B %Y')} from the dataset.")
    else:
        # Today's month not in dataset — predict it using Random Forest
        if models_ready:
            with st.spinner("Predicting today's price..."):
                md_tmp = train_models(df_feat)
            row_today, err_today = build_input_from_date(
                df_feat, selected_crop, today.month, today.year
            )
            if row_today and not err_today:
                X_today = pd.DataFrame([row_today])[md_tmp['feature_cols_full']]
                todays_price = md_tmp['rf'].predict(X_today)[0]
                col1.metric(
                    label=f"Today's Price ({today.strftime('%b %Y')}, Predicted)",
                    value=f"₹{todays_price:,.0f}",
                    delta=f"{todays_price - crop_df['avg_modal_price'].iloc[-1]:+.0f} vs last known"
                )
                
            else:
                latest_ds_price = crop_df['avg_modal_price'].iloc[-1]
                latest_ds_date  = crop_df['month'].iloc[-1].strftime('%b %Y')
                col1.metric(label=f"Latest in Dataset ({latest_ds_date})", value=f"₹{latest_ds_price:,.0f}")
                st.caption("Could not predict today's price — not enough historical data. Showing latest dataset entry.")
        else:
            latest_ds_price = crop_df['avg_modal_price'].iloc[-1]
            latest_ds_date  = crop_df['month'].iloc[-1].strftime('%b %Y')
            col1.metric(label=f"Latest in Dataset ({latest_ds_date})", value=f"₹{latest_ds_price:,.0f}")

    col2.metric("Avg (All Time)", f"₹{crop_df['avg_modal_price'].mean():,.0f}")
    col3.metric("Max Ever",       f"₹{crop_df['avg_modal_price'].max():,.0f}")
    col4.metric("Min Ever",       f"₹{crop_df['avg_modal_price'].min():,.0f}")

    st.markdown("")

    # Price trend chart
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(crop_df['month'], crop_df['avg_modal_price'], color='#1976D2', linewidth=2, label='Modal Price')
    ax.fill_between(crop_df['month'], crop_df['avg_min_price'], crop_df['avg_max_price'],
                    alpha=0.15, color='#1976D2', label='Min–Max Range')
    crop_df['ma6'] = crop_df['avg_modal_price'].rolling(6, min_periods=1).mean()
    ax.plot(crop_df['month'], crop_df['ma6'], color='orange', linewidth=1.5,
            linestyle='--', label='6-month Moving Avg')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlabel('Year')
    ax.set_ylabel('Price (₹)')
    ax.set_title(f'{selected_crop} — Monthly Price Trend', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Seasonal pattern
    st.subheader("Seasonal Pattern (Average by Month)")
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly = crop_df.groupby('month_num')['avg_modal_price'].agg(['mean', 'std']).reset_index()
    fig2, ax2 = plt.subplots(figsize=(11, 3.5))
    ax2.bar(monthly['month_num'], monthly['mean'], color='#388E3C', alpha=0.8, edgecolor='white')
    ax2.errorbar(monthly['month_num'], monthly['mean'], yerr=monthly['std'],
                 fmt='none', color='black', capsize=4, linewidth=1)
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(month_names)
    ax2.set_ylabel('Avg Price (₹)')
    ax2.set_title('Average Price by Month (all years)', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # Year-over-year
    st.subheader("Year-over-Year Average Price")
    yearly = crop_df.groupby('year')['avg_modal_price'].mean()
    fig3, ax3 = plt.subplots(figsize=(11, 3.5))
    ax3.plot(yearly.index, yearly.values, 'o-', color='#7B1FA2', linewidth=2)
    ax3.fill_between(yearly.index, yearly.values, alpha=0.15, color='#7B1FA2')
    ax3.set_xlabel('Year')
    ax3.set_ylabel('Avg Price (₹)')
    ax3.set_title(f'{selected_crop} — Yearly Average Price', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()


# ─── Tab: Model Predictions ───────────────────────────────────────────────────
elif selected_tab == "Model Predictions":
    st.header(f"Model Predictions — {selected_crop}")
    # FIX 2 — clearly explain train+test is shown
    

    if not models_ready:
        st.error("Please run notebooks 01–04 first to generate the feature dataset.")
        st.stop()

    with st.spinner("Training models (first time only, then cached)..."):
        model_data = train_models(df_feat)

    model_choice = st.selectbox(
        "Select model to display",
        ['All Models', 'Linear Regression', 'Polynomial Regression', 'Random Forest'],
        index=3
    )

    crop_preds = model_data['df_preds'][
        model_data['df_preds']['commodity_name'] == selected_crop
    ].sort_values('month')

    train_crop = crop_preds[crop_preds['split'] == 'train']
    test_crop  = crop_preds[crop_preds['split'] == 'test']

    if len(crop_preds) < 5:
        st.warning(f"Not enough data for {selected_crop}. Try another crop.")
        st.stop()

    # ── Chart 1: Full trend — Actual vs Predicted (train + test) ──────────────
    st.markdown("**Actual vs Predicted — Full Period (Train & Test)**")
    fig, ax = plt.subplots(figsize=(13, 4.5))

    ax.plot(crop_preds['month'], crop_preds['avg_modal_price'], 'k-',
            linewidth=2, label='Actual Price', zorder=5)

    if len(train_crop) > 0 and len(test_crop) > 0:
        split_date = test_crop['month'].iloc[0]
        ax.axvline(split_date, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
        ymax = crop_preds['avg_modal_price'].max()
        ax.text(split_date, ymax * 0.97, '  ← Train | Test →', fontsize=9, color='gray', va='top')

    def draw_model(col, label, color, ls):
        if len(train_crop) > 0:
            ax.plot(train_crop['month'], train_crop[col], color=color,
                    linewidth=1.3, linestyle=ls, label=f'{label} (train)', alpha=0.65)
        if len(test_crop) > 0:
            ax.plot(test_crop['month'], test_crop[col], color=color,
                    linewidth=2.0, linestyle=ls, label=f'{label} (test)', alpha=0.95)

    if model_choice in ['All Models', 'Linear Regression']:
        draw_model('pred_lr',   'Linear Regression', '#1565C0', '--')
    if model_choice in ['All Models', 'Polynomial Regression']:
        draw_model('pred_poly', 'Poly Regression',   '#6A1B9A', '-.')
    if model_choice in ['All Models', 'Random Forest']:
        draw_model('pred_rf',   'Random Forest',     '#2E7D32', ':')

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_title(f'{selected_crop} — Actual vs Predicted (Train & Test)', fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (₹)')
    ax.legend(ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    

# ─── Tab: Model Comparison ────────────────────────────────────────────────────
elif selected_tab == "Model Comparison":
    st.header("Overall Model Comparison")

    if not models_ready:
        st.error("Please run notebooks 01–04 first.")
        st.stop()

    with st.spinner("Training models..."):
        model_data = train_models(df_feat)

    perf = model_data['perf']
    # Keep only test metrics
    perf_test = perf[['Model', 'Test MAE', 'Test RMSE', 'Test R²']]

    st.dataframe(perf_test.set_index('Model'), use_container_width=True)

    # ===== Plot: ONLY TEST METRICS =====
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    model_labels = ['Linear\nReg', 'Poly\nReg', 'Random\nForest']
    x = np.arange(len(model_labels))
    w = 0.5

    colors = ['#1565C0', '#6A1B9A', '#2E7D32']

    for ax, te_col, ylabel, color in zip(
        axes,
        ['Test MAE', 'Test RMSE', 'Test R²'],
        ['MAE (₹)', 'RMSE (₹)', 'R² Score'],
        colors
    ):
        bars = ax.bar(
            x,
            perf[te_col],
            width=w,
            color=color,
            alpha=0.9,
            edgecolor='white'
        )

        ax.set_xticks(x)
        ax.set_xticklabels(model_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(f'Test {ylabel}', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Value labels
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.005,
                f'{h:.2f}',
                ha='center',
                va='bottom',
                fontsize=8
            )

    plt.suptitle('Test Metrics Comparison — All Models', fontsize=13, fontweight='bold')
    plt.tight_layout()

    st.pyplot(fig)
    plt.close()

    # ===== Insights =====
    st.markdown("""
    **Key takeaways from comparing the models:**
    - **Random Forest** consistently gave the best results — lowest MAE/RMSE and highest R² score.
    - **Polynomial Regression** (degree 2) was slightly better than simple linear, but the improvement was modest.
    - **Linear Regression** was surprisingly competitive thanks to the strong lag features — last month's price is already a great predictor!
    - The lag and rolling average features did most of the heavy lifting. Without those, all models would perform much worse.
    """)

# ─── Tab: Predict a Month ─────────────────────────────────────────────────────
elif selected_tab == "Predict a Month":
    st.header("Predict a Future Month's Price")
    st.markdown(
        "Pick the **month and year** you want a prediction for. "
        "Everything else is computed automatically from the historical data."
    )

    if not models_ready:
        st.error("Please run notebooks 01–04 first.")
        st.stop()

    with st.spinner("Loading models..."):
        model_data = train_models(df_feat)

    min_date = df_feat['month'].min()
    max_date = df_feat['month'].max()

    col1, col2 = st.columns(2)
    with col1:
        pred_month = st.selectbox(
            "Month",
            list(range(1, 13)),
            format_func=lambda x: ['January', 'February', 'March', 'April',
                                    'May', 'June', 'July', 'August',
                                    'September', 'October', 'November', 'December'][x - 1],
            index=int(max_date.month) % 12
        )
    with col2:
        pred_year = st.number_input(
            "Year",
            min_value=int(min_date.year) + 1,
            max_value=int(max_date.year) + 5,
            value=int(max_date.year) + (1 if max_date.month == 12 else 0)
        )

    if st.button("Predict", type="primary"):
        row, err = build_input_from_date(df_feat, selected_crop, int(pred_month), int(pred_year))

        if err:
            st.error(err)
            st.stop()

        X_in    = pd.DataFrame([row])[model_data['feature_cols_full']]
        pred_rf = model_data['rf'].predict(X_in)[0]

        month_label = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December'][int(pred_month) - 1]

        st.markdown("---")
        st.subheader(f"{selected_crop} — {month_label} {int(pred_year)}")
        st.caption("Predicted using Random Forest — the best performing model (lowest test MAE, highest test R²).")

        crop_hist  = df_feat[df_feat['commodity_name'] == selected_crop].sort_values('month')
        last_price = crop_hist['avg_modal_price'].iloc[-1]
        avg_all    = crop_hist['avg_modal_price'].mean()

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Predicted Price",    f"₹{pred_rf:,.0f}")
        mc2.metric("Latest Known Price", f"₹{last_price:,.0f}",
                   delta=f"{pred_rf - last_price:+.0f} expected change")
        mc3.metric("Historical Average", f"₹{avg_all:,.0f}",
                   delta=f"{pred_rf - avg_all:+.0f} vs long-term avg")


# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small>*ML Project | Crop Price Trend Prediction using Machine Learning | Dataset: India National Monthly Prices (Kaggle)* | By Vinay and Gopal</small>",
    unsafe_allow_html=True
)