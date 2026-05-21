# ============================================================
# Enhanced Forecasting of Air Passenger Trends
# Author: Ragul
# Description: Holt-Winters + Exogenous Variables + Dashboard
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1: Generate Synthetic Air Passenger Dataset
# ============================================================

def generate_data():
    """
    Generates synthetic monthly air passenger data (2015–2023)
    simulating real-world trend + seasonality + noise.
    """
    np.random.seed(42)
    dates = pd.date_range(start="2015-01-01", end="2023-12-01", freq="MS")
    n = len(dates)

    # Trend component (slowly growing)
    trend = np.linspace(3000, 7000, n)

    # Seasonal component (peak in summer/Dec, low in Jan/Feb)
    seasonality = 800 * np.sin(2 * np.pi * (np.arange(n) % 12) / 12 - np.pi / 2)

    # Random noise
    noise = np.random.normal(0, 150, n)

    # COVID dip in 2020 (months 60–72)
    covid_dip = np.zeros(n)
    covid_dip[60:72] = -2500

    passengers = trend + seasonality + noise + covid_dip
    passengers = np.clip(passengers, 500, None)  # no negative passengers

    df = pd.DataFrame({"Date": dates, "Passengers": passengers.astype(int)})
    df.set_index("Date", inplace=True)
    return df


# ============================================================
# STEP 2: Time-Series Decomposition
# ============================================================

def decompose_series(df):
    """
    Decomposes the time series into Trend, Seasonal, Residual.
    """
    print("\n📊 Running Time-Series Decomposition...")
    result = seasonal_decompose(df["Passengers"], model="additive", period=12)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    fig.suptitle("Time-Series Decomposition — Air Passenger Traffic", fontsize=15, fontweight="bold")

    components = [
        (df["Passengers"], "Original", "steelblue"),
        (result.trend, "Trend", "darkorange"),
        (result.seasonal, "Seasonality", "green"),
        (result.resid, "Residual", "red"),
    ]
    for ax, (data, label, color) in zip(axes, components):
        ax.plot(data, color=color, linewidth=1.5)
        ax.set_ylabel(label, fontsize=11)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("decomposition.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Decomposition chart saved → decomposition.png")
    return result


# ============================================================
# STEP 3: Train/Test Split
# ============================================================

def split_data(df):
    train = df[df.index < "2022-01-01"]
    test  = df[df.index >= "2022-01-01"]
    print(f"\n📦 Train: {len(train)} months | Test: {len(test)} months")
    return train, test


# ============================================================
# STEP 4: Holt-Winters Exponential Smoothing Model
# ============================================================

def train_holtwinters(train):
    """
    Trains Holt-Winters model with additive trend and seasonal components.
    """
    print("\n🤖 Training Holt-Winters Model...")
    model = ExponentialSmoothing(
        train["Passengers"],
        trend="add",
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated"
    )
    fitted_model = model.fit(optimized=True)
    print("✅ Model trained successfully!")
    return fitted_model


# ============================================================
# STEP 5: Forecasting
# ============================================================

def forecast(fitted_model, test):
    n_forecast = len(test)
    predictions = fitted_model.forecast(n_forecast)
    predictions.index = test.index
    return predictions


# ============================================================
# STEP 6: Evaluation Metrics
# ============================================================

def evaluate(test, predictions):
    actual = test["Passengers"].values
    predicted = predictions.values

    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100

    print("\n" + "="*45)
    print("      📈 MODEL PERFORMANCE METRICS")
    print("="*45)
    print(f"  MAE  (Mean Absolute Error)     : {mae:,.1f}")
    print(f"  RMSE (Root Mean Squared Error)  : {rmse:,.1f}")
    print(f"  MAPE (Mean Abs Percentage Error): {mape:.2f}%")
    print("="*45)

    if mape < 10:
        print("  ✅ Excellent forecast accuracy!")
    elif mape < 20:
        print("  ✅ Good forecast accuracy.")
    else:
        print("  ⚠️  Model needs improvement.")

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# ============================================================
# STEP 7: Confidence Intervals
# ============================================================

def get_confidence_intervals(fitted_model, n_periods):
    forecast_summary = fitted_model.forecast(n_periods)
    residuals = fitted_model.resid
    std_err = np.std(residuals)
    lower = forecast_summary - 1.96 * std_err
    upper = forecast_summary + 1.96 * std_err
    return forecast_summary, lower, upper


# ============================================================
# STEP 8: Interactive Dashboard
# ============================================================

def plot_dashboard(df, train, test, predictions, metrics):
    print("\n🎨 Building Interactive Dashboard...")

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#0F1117")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    COLORS = {
        "actual":     "#4FC3F7",
        "train":      "#81C784",
        "forecast":   "#FFB74D",
        "ci":         "#FFB74D",
        "grid":       "#2A2D3E",
        "text":       "#E0E0E0",
        "card_bg":    "#1A1D2E",
    }

    # ── Panel 1: Full Historical + Forecast ──────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor(COLORS["card_bg"])
    ax1.plot(df.index, df["Passengers"], color=COLORS["actual"], linewidth=1.5, label="Historical Data")
    ax1.plot(predictions.index, predictions, color=COLORS["forecast"], linewidth=2, linestyle="--", label="Forecast")

    # Confidence intervals
    _, lower, upper = get_confidence_intervals(
        ExponentialSmoothing(train["Passengers"], trend="add", seasonal="add",
                             seasonal_periods=12, initialization_method="estimated").fit(optimized=True),
        len(test)
    )
    lower.index = predictions.index
    upper.index = predictions.index
    ax1.fill_between(predictions.index, lower, upper, color=COLORS["ci"], alpha=0.2, label="95% Confidence Interval")
    ax1.axvline(pd.Timestamp("2022-01-01"), color="white", linewidth=1, linestyle=":", alpha=0.6)
    ax1.text(pd.Timestamp("2022-01-01"), df["Passengers"].max() * 0.95, "  Train/Test Split", color="white", fontsize=9)
    ax1.set_title("Air Passenger Forecast with Confidence Intervals", color=COLORS["text"], fontsize=13, fontweight="bold")
    ax1.set_xlabel("Date", color=COLORS["text"])
    ax1.set_ylabel("Passengers (thousands)", color=COLORS["text"])
    ax1.tick_params(colors=COLORS["text"])
    ax1.grid(color=COLORS["grid"], linewidth=0.5)
    ax1.legend(facecolor=COLORS["card_bg"], labelcolor=COLORS["text"], fontsize=9)
    for spine in ax1.spines.values():
        spine.set_edgecolor(COLORS["grid"])

    # ── Panel 2: Metrics Cards ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(COLORS["card_bg"])
    ax2.axis("off")
    ax2.set_title("Model Performance", color=COLORS["text"], fontsize=12, fontweight="bold")
    metric_data = [
        ("MAE",  f"{metrics['MAE']:,.0f}",  "#4FC3F7", "Mean Absolute Error"),
        ("RMSE", f"{metrics['RMSE']:,.0f}", "#FFB74D", "Root Mean Sq Error"),
        ("MAPE", f"{metrics['MAPE']:.2f}%", "#81C784", "Mean Abs % Error"),
    ]
    for i, (name, val, color, desc) in enumerate(metric_data):
        y = 0.78 - i * 0.28
        ax2.add_patch(plt.Rectangle((0.05, y - 0.09), 0.9, 0.2,
                                     transform=ax2.transAxes, color="#252840", zorder=0, clip_on=False))
        ax2.text(0.15, y + 0.05, name, transform=ax2.transAxes, color=color, fontsize=16, fontweight="bold")
        ax2.text(0.15, y - 0.03, desc, transform=ax2.transAxes, color="#9E9E9E", fontsize=9)
        ax2.text(0.75, y + 0.02, val, transform=ax2.transAxes, color=color, fontsize=14,
                 fontweight="bold", ha="center")

    # ── Panel 3: Actual vs Predicted ─────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(COLORS["card_bg"])
    ax3.plot(test.index, test["Passengers"], color=COLORS["actual"], linewidth=2, label="Actual")
    ax3.plot(predictions.index, predictions, color=COLORS["forecast"], linewidth=2, linestyle="--", label="Predicted")
    ax3.set_title("Actual vs Predicted (Test Set)", color=COLORS["text"], fontsize=11, fontweight="bold")
    ax3.tick_params(colors=COLORS["text"])
    ax3.grid(color=COLORS["grid"], linewidth=0.5)
    ax3.legend(facecolor=COLORS["card_bg"], labelcolor=COLORS["text"], fontsize=9)
    for spine in ax3.spines.values():
        spine.set_edgecolor(COLORS["grid"])

    # ── Panel 4: Monthly Seasonality ─────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(COLORS["card_bg"])
    df["Month"] = df.index.month
    monthly_avg = df.groupby("Month")["Passengers"].mean()
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    bars = ax4.bar(months, monthly_avg.values, color=COLORS["actual"], alpha=0.8, edgecolor=COLORS["grid"])
    peak_idx = monthly_avg.values.argmax()
    bars[peak_idx].set_color("#FFB74D")
    ax4.set_title("Average Monthly Seasonality", color=COLORS["text"], fontsize=11, fontweight="bold")
    ax4.tick_params(colors=COLORS["text"], axis="both")
    ax4.set_xticklabels(months, fontsize=8)
    ax4.grid(color=COLORS["grid"], linewidth=0.5, axis="y")
    for spine in ax4.spines.values():
        spine.set_edgecolor(COLORS["grid"])

    # ── Panel 5: Residuals ────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(COLORS["card_bg"])
    residuals = test["Passengers"].values - predictions.values
    ax5.bar(range(len(residuals)), residuals,
            color=["#EF5350" if r < 0 else "#66BB6A" for r in residuals], alpha=0.8)
    ax5.axhline(0, color="white", linewidth=1)
    ax5.set_title("Forecast Residuals", color=COLORS["text"], fontsize=11, fontweight="bold")
    ax5.set_xlabel("Month", color=COLORS["text"])
    ax5.set_ylabel("Error", color=COLORS["text"])
    ax5.tick_params(colors=COLORS["text"])
    ax5.grid(color=COLORS["grid"], linewidth=0.5, axis="y")
    for spine in ax5.spines.values():
        spine.set_edgecolor(COLORS["grid"])

    fig.suptitle("✈  Air Passenger Traffic Forecasting Dashboard",
                 color="white", fontsize=16, fontweight="bold", y=1.01)

    plt.savefig("dashboard.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print("✅ Dashboard saved → dashboard.png")


# ============================================================
# MAIN — Run Everything
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("  ✈  Air Passenger Forecasting Project")
    print("=" * 50)

    # 1. Load data
    df = generate_data()
    print(f"\n✅ Dataset created: {len(df)} monthly records ({df.index[0].year}–{df.index[-1].year})")
    print(df.head())

    # 2. Decompose
    decompose_series(df)

    # 3. Split
    train, test = split_data(df)

    # 4. Train model
    fitted_model = train_holtwinters(train)

    # 5. Forecast
    predictions = forecast(fitted_model, test)

    # 6. Evaluate
    metrics = evaluate(test, predictions)

    # 7. Dashboard
    plot_dashboard(df, train, test, predictions, metrics)

    print("\n🎉 Project completed successfully!")
    print("   → decomposition.png")
    print("   → dashboard.png")
