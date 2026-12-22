# ============================================================
# Program 8: Time Series Analysis — Decomposition, Smoothing & ARIMA
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import (SimpleExpSmoothing,
                                          Holt,
                                          ExponentialSmoothing)
from statsmodels.graphics.tsaplots import (plot_acf,
                                            plot_pacf)
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ============================================================
# GENERATE REALISTIC TIME SERIES
# ============================================================
n_months = 72
dates = pd.date_range(start='2018-01-01', periods=n_months, freq='MS')
t = np.arange(n_months)
trend = 100 + 0.8 * t
seasonality = 20 * np.sin(2 * np.pi * t / 12)
noise = np.random.normal(0, 5, n_months)
ts = pd.Series(trend + seasonality + noise, index=dates)

print("=" * 60)
print("TIME SERIES OVERVIEW")
print("=" * 60)
print(f"Period    : {dates[0].date()} to {dates[-1].date()}")
print(f"Frequency : Monthly")
print(f"Length    : {len(ts)} observations")
print(f"\nDescriptive Statistics:")
print(ts.describe().round(4))

# ============================================================
# SECTION A: TIME SERIES DECOMPOSITION
# ============================================================
print("\n" + "=" * 60)
print("SECTION A: TIME SERIES DECOMPOSITION")
print("=" * 60)

decomp_add  = seasonal_decompose(ts, model='additive', period=12)
decomp_mult = seasonal_decompose(ts, model='multiplicative', period=12)

print("\nAdditive Model: Y = Trend + Seasonality + Residual")
print(f"  Trend range    : {decomp_add.trend.dropna().min():.2f} to {decomp_add.trend.dropna().max():.2f}")
print(f"  Seasonal range : {decomp_add.seasonal.min():.2f} to {decomp_add.seasonal.max():.2f}")
print(f"  Residual std   : {decomp_add.resid.dropna().std():.4f}")

print("\nFirst 12 seasonal factors (Additive):")
print(decomp_add.seasonal[:12].round(4).values)

# ============================================================
# SECTION B: MOVING AVERAGE SMOOTHING
# ============================================================
print("\n" + "=" * 60)
print("SECTION B: MOVING AVERAGE METHOD")
print("=" * 60)

for window in [3, 6, 12]:
    ma = ts.rolling(window=window).mean()
    rmse = np.sqrt(np.mean((ts[window-1:] - ma[window-1:])**2))
    print(f"  MA({window:>2}): RMSE = {rmse:.4f}")

ma_3  = ts.rolling(3).mean()
ma_6  = ts.rolling(6).mean()
ma_12 = ts.rolling(12).mean()

# ============================================================
# SECTION C: EXPONENTIAL SMOOTHING
# ============================================================
print("\n" + "=" * 60)
print("SECTION C: EXPONENTIAL SMOOTHING METHODS")
print("=" * 60)

# Simple Exponential Smoothing
for alpha in [0.1, 0.3, 0.5, 0.9]:
    ses = SimpleExpSmoothing(ts).fit(
        smoothing_level=alpha, optimized=False)
    rmse = np.sqrt(np.mean((ts - ses.fittedvalues)**2))
    print(f"  SES (α={alpha}): RMSE = {rmse:.4f}")

# Optimal SES
ses_opt = SimpleExpSmoothing(ts).fit(optimized=True)
print(f"\n  Optimal α = {ses_opt.model.params['smoothing_level']:.4f}")

# Double Exponential Smoothing (Holt's)
holt_model = Holt(ts).fit(optimized=True)
print(f"\n  Holt's DES: α={holt_model.model.params['smoothing_level']:.4f},"
      f" β={holt_model.model.params['smoothing_trend']:.4f}")

# Triple Exponential Smoothing (Holt-Winters)
hw_add  = ExponentialSmoothing(ts, seasonal='add',
                                trend='add', seasonal_periods=12).fit()
hw_mult = ExponentialSmoothing(ts, seasonal='mul',
                                trend='add', seasonal_periods=12).fit()

rmse_hw_add  = np.sqrt(np.mean((ts - hw_add.fittedvalues)**2))
rmse_hw_mult = np.sqrt(np.mean((ts - hw_mult.fittedvalues)**2))
print(f"\n  Holt-Winters Additive RMSE        : {rmse_hw_add:.4f}")
print(f"  Holt-Winters Multiplicative RMSE  : {rmse_hw_mult:.4f}")

# ============================================================
# SECTION D: STATIONARITY TESTING
# ============================================================
print("\n" + "=" * 60)
print("SECTION D: STATIONARITY TESTING (ADF Test)")
print("=" * 60)

def adf_test(series, name):
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"\n  {name}:")
    print(f"    ADF Statistic : {result[0]:.4f}")
    print(f"    p-value       : {result[1]:.4f}")
    print(f"    Critical Values: 1%={result[4]['1%']:.4f},"
          f" 5%={result[4]['5%']:.4f}")
    print(f"    Is Stationary : {result[1] < 0.05}")

adf_test(ts, "Original Series")
ts_diff1 = ts.diff(1).dropna()
adf_test(ts_diff1, "First Difference")
ts_seasonal_diff = ts.diff(12).dropna()
adf_test(ts_seasonal_diff, "Seasonal Difference (lag=12)")

# ============================================================
# SECTION E: ACF & PACF ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("SECTION E: ACF & PACF — MODEL IDENTIFICATION")
print("=" * 60)

acf_vals  = acf(ts_diff1, nlags=20)
pacf_vals = pacf(ts_diff1, nlags=20)
print("\nACF values (first 10 lags):")
print([f"{v:.4f}" for v in acf_vals[:10]])
print("PACF values (first 10 lags):")
print([f"{v:.4f}" for v in pacf_vals[:10]])

# ============================================================
# SECTION F: ARIMA MODEL FITTING & FORECASTING
# ============================================================
print("\n" + "=" * 60)
print("SECTION F: ARIMA MODEL — FIT & FORECAST")
print("=" * 60)

train = ts[:-12]
test  = ts[-12:]

# Fit ARIMA(1,1,1) with seasonal component
arima_model = ARIMA(train, order=(1, 1, 1),
                    seasonal_order=(1, 1, 1, 12))
arima_fit = arima_model.fit()

print(arima_fit.summary().tables[0])
print(f"\nAIC  = {arima_fit.aic:.4f}")
print(f"BIC  = {arima_fit.bic:.4f}")

# Forecast
forecast = arima_fit.forecast(steps=12)
rmse_arima = np.sqrt(np.mean((test.values - forecast.values)**2))
mae_arima  = np.mean(np.abs(test.values - forecast.values))
mape_arima = np.mean(np.abs((test.values - forecast.values) / test.values)) * 100

print(f"\nForecast Evaluation (12-month horizon):")
print(f"  RMSE : {rmse_arima:.4f}")
print(f"  MAE  : {mae_arima:.4f}")
print(f"  MAPE : {mape_arima:.2f}%")

# ============================================================
# VISUALIZATION
# ============================================================
fig, axes = plt.subplots(4, 2, figsize=(18, 22))
fig.suptitle('Time Series Analysis — Decomposition, Smoothing & ARIMA',
             fontsize=16, fontweight='bold')

# 1. Original Series
axes[0, 0].plot(ts, 'b-', linewidth=1.5, label='Time Series')
axes[0, 0].set_title('Original Time Series')
axes[0, 0].legend()

# 2. Decomposition
decomp_add.plot()
plt.suptitle('Additive Decomposition', fontsize=12)
plt.savefig('decomp_plot.png', dpi=100, bbox_inches='tight')
plt.close()
axes[0, 1].imshow(plt.imread('decomp_plot.png'))
axes[0, 1].axis('off')
axes[0, 1].set_title('Time Series Decomposition')

# 3. Moving Average Smoothing
axes[1, 0].plot(ts, 'gray', alpha=0.5, linewidth=1, label='Original')
axes[1, 0].plot(ma_3,  'r-', linewidth=2, label='MA(3)')
axes[1, 0].plot(ma_6,  'b-', linewidth=2, label='MA(6)')
axes[1, 0].plot(ma_12, 'g-', linewidth=2, label='MA(12)')
axes[1, 0].set_title('Moving Average Smoothing')
axes[1, 0].legend()

# 4. Exponential Smoothing Comparison
axes[1, 1].plot(ts, 'gray', alpha=0.5, linewidth=1, label='Original')
axes[1, 1].plot(ses_opt.fittedvalues, 'r-',
                linewidth=2, label='SES (optimal α)')
axes[1, 1].plot(holt_model.fittedvalues, 'b-',
                linewidth=2, label="Holt's DES")
axes[1, 1].plot(hw_add.fittedvalues, 'g-',
                linewidth=2, label='Holt-Winters Add')
axes[1, 1].set_title('Exponential Smoothing Methods')
axes[1, 1].legend(fontsize=8)

# 5. Stationarity — Original vs Differenced
axes[2, 0].plot(ts, 'b-', linewidth=1.5, label='Original')
axes[2, 0].set_title('Original (Non-Stationary)')
axes[2, 0].legend()

axes[2, 1].plot(ts_diff1, 'green', linewidth=1.5,
                label='1st Difference')
axes[2, 1].axhline(0, color='red', linestyle='--')
axes[2, 1].set_title('First Difference (Stationary)')
axes[2, 1].legend()

# 6. ACF & PACF
plot_acf(ts_diff1, lags=20, ax=axes[3, 0], alpha=0.05)
axes[3, 0].set_title('ACF — First Differenced Series')

plot_pacf(ts_diff1, lags=20, ax=axes[3, 1],
          alpha=0.05, method='ywm')
axes[3, 1].set_title('PACF — First Differenced Series')

plt.tight_layout()
plt.savefig('P8_timeseries.png', dpi=150, bbox_inches='tight')
plt.show()

# Forecast Plot
fig_f, ax_f = plt.subplots(figsize=(14, 5))
ax_f.plot(train, 'b-', linewidth=1.5, label='Train')
ax_f.plot(test, 'g-', linewidth=2, label='Actual Test')
ax_f.plot(forecast, 'r--', linewidth=2, label='ARIMA Forecast')
ax_f.set_title(f'ARIMA Forecast vs Actual\nRMSE={rmse_arima:.2f}, MAPE={mape_arima:.1f}%')
ax_f.legend()
plt.tight_layout()
plt.savefig('P8_forecast.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nProgram 8 Completed Successfully.")
