# EDA 

## Import

```python
import sys
sys.path.append("EDA")

from eda import EDA
import eda as eda_tools
```

```python
tool = EDA(
    df,
    time_col="datetime",
    price_col="close",
    target_col=None,
    cold_palette=True,  # True/False
    copy=True,          # True/False
)
```

Standalone calendar functions need either a `DatetimeIndex` or `time_col`.
Do not pass a bare column name to standalone functions: use `df["return"]` or `data=df, col="return"`.

```python
eda_tools.calendar_seasonality(df, col="return", bucket="hour", time_col="datetime")  # bucket: hour/dayofweek/month
eda_tools.intraday_periodicity_heatmap(df, cols=["return", "volume"], agg="mean", time_col="datetime", plot=True)  # agg: options not explicit in code; plot: True/False
eda_tools.seasonality_adjusted_surprise_report(df, col="volume", bucket="hour", time_col="datetime", target=target, method="spearman")  # bucket: hour/dayofweek/month/date; method: pearson/spearman/kendall
```

## EDA Class Methods

```python
tool.plot(
    data,
    cols=None,
    ax=None,
    figsize=(9, 4),
    xlabel="",
    ylabel=None,
    title=None,
    grid=False,    # True/False
    legend=True,   # True/False
    lw=1.5,
    alpha=1.0,
)

tool.plot2(left, right)
tool.plotm(*series)

tool.missing_pct(cols=None)
tool.series_summary(cols=None, quantiles=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99))

tool.rolling_mean(col, window, min_periods=None)
tool.rolling_std(col, window, min_periods=None)
tool.rolling_median(col, window, min_periods=None)
tool.rolling_mode(col, window, min_periods=None)
tool.rolling_skewness(col, window, min_periods=None)
tool.rolling_kurtosis(col, window, min_periods=None)

tool.forward_return(
    horizon=1,
    price_col=None,
    log_return=True,  # True/False
)

tool.target_selection(
    horizons,
    price_col=None,
    cost=0.0005,
    cost_is_multiplier=False,  # True/False
    log_return=True,           # True/False
    rolling_window=None,
    min_periods=None,
    plot=True,                 # True/False
)

tool.acf_pacf(
    col,
    lags=40,
    alpha=0.05,
    step=1,
    plot=True,  # True/False
)

tool.stationarity_tests(
    col,
    step=1,
    max_test_size=100000,
    adf_lag=10,
    kpss_lag=10,
    za_lag=10,
)

tool.stationarity_summary(cols=None, **kwargs)

tool.data_diagnostics(
    cols=None,
    sections=("summary",),  # summary/stationarity/acf_pacf/rolling/all
    rolling_windows=(10080, 43200, 86400),
    quantiles=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
    lags=40,
    step=1,
    plot=True,     # True/False
    verbose=False, # True/False
)

tool.distribution_report(
    col,
    q=0.95,
    tail="abs",    # abs/right/left
    arch_lags=10,
    step=1,
    plot=True,     # True/False
)

tool.seasonality_report(
    col,
    fs=1.0,
    plot=True,     # True/False
    verbose=False, # True/False
)

tool.time_index_diagnostics(expected_freq=None, gap_multiplier=1.5)

tool.calendar_seasonality(
    col,
    bucket="hour",  # hour/dayofweek/month
)

tool.missingness_by_time_bucket(
    col,
    bucket="hour",  # hour/dayofweek/month
)

tool.intraday_periodicity_heatmap(
    cols=None,
    agg="mean",  # options: not explicit in code
    plot=True,   # True/False
)

tool.seasonality_adjusted_surprise_report(
    col,
    bucket="hour",      # hour/dayofweek/month/date
    target=None,
    method="spearman",  # pearson/spearman/kendall
)

tool.feature_target_report(
    features,
    target=None,
    price_col=None,
    horizons=(1,),
    log_return=True,     # True/False
    method="spearman",   # pearson/spearman/kendall; rolling curves only pearson/spearman
    rolling_window=None,
    min_periods=None,
    rolling_step=1,
    quantiles=5,
    cost=None,
    hac_lags="auto",     # int/auto/None
    plot=True,           # True/False
    run_granger=False,   # True/False
    granger_maxlag=5,
    run_nonlinear=False, # True/False
    verbose=False,       # True/False
)

tool.feature_relation_report(
    features,
    method="pearson", # pearson/spearman/kendall
    scale=True,       # True/False
    max_rows=10000,
    plot=True,        # True/False
)
```

## Standalone Objects

```python
eda_tools.COLD_PALETTE

eda_tools.EDA(
    df,
    time_col=None,
    price_col="close",
    target_col=None,
    cold_palette=True,  # True/False
    copy=True,          # True/False
)

eda_tools.EDAResult(data=None, title="EDA result", max_rows=20)
```

## Plotting

```python
eda_tools.set_plot_style()

eda_tools.style_axis(
    ax,
    xlabel="",
    ylabel="",
    title=None,
    grid=False,   # True/False
    legend=True,  # True/False
)

eda_tools.plot(
    data,
    cols=None,
    ax=None,
    figsize=(9, 4),
    xlabel="",
    ylabel=None,
    title=None,
    grid=False,   # True/False
    legend=True,  # True/False
    lw=1.5,
    alpha=1.0,
)

eda_tools.plot2(left, right)
eda_tools.plotm(*series)

eda_tools.density_plot(
    series,
    normal_overlay=True, # True/False
    points=600,
    plot=True,           # True/False
)

eda_tools.qq_plot(
    series,
    dist="both",    # normal/student_t/both
    max_points=50000,
    plot=True,      # True/False
)

eda_tools.heatmap_correlation_matrix(
    data,
    features=None,
    method="pearson", # pearson/spearman/kendall
    plot=True,        # True/False
)
```

## Target / Horizon

```python
eda_tools.forward_return(
    price,
    horizon=1,
    log_return=True, # True/False
    name=None,
)

eda_tools.target_selection(
    close,
    horizons,
    cost=0.0005,
    cost_is_multiplier=False, # True/False
    log_return=True,          # True/False
    rolling_window=None,
    min_periods=None,
    plot=True,                # True/False
)

eda_tools.rolling_target_probability(
    close,
    horizons,
    cost=0.0005,
    cost_is_multiplier=False, # True/False
    window=10080,
    min_periods=None,
    log_return=True,          # True/False
    plot=True,                # True/False
)
```

## Data Quality

```python
eda_tools.missing_pct(data, cols=None)

eda_tools.series_summary(
    data,
    cols=None,
    quantiles=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
)

eda_tools.data_diagnostics(
    data,
    cols=None,
    sections=("summary",), # summary/stationarity/acf_pacf/rolling/all
    rolling_windows=(10080, 43200, 86400),
    quantiles=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
    lags=40,
    step=1,
    plot=True,             # True/False
    verbose=False,         # True/False
)

eda_tools.time_index_diagnostics(
    data,
    expected_freq=None,
    gap_multiplier=1.5,
    time_col=None,
)

eda_tools.ohlcv_sanity_report(
    data,
    open_col="open",
    high_col="high",
    low_col="low",
    close_col="close",
    volume_col="volume",
    stale_window=5,
    range_z=10.0,
)
```

## Rolling Stats

```python
eda_tools.rolling_mean(series, window, min_periods=None)
eda_tools.rolling_std(series, window, min_periods=None)
eda_tools.rolling_median(series, window, min_periods=None)
eda_tools.rolling_mode(series, window, min_periods=None)
eda_tools.rolling_skewness(series, window, min_periods=None)
eda_tools.rolling_kurtosis(series, window, min_periods=None)
```

## ACF / Stationarity

```python
eda_tools.acf_pacf(
    series,
    lags=40,
    alpha=0.05,
    step=1,
    plot=True, # True/False
)

eda_tools.adf_test(
    series,
    maxlag=10,
    regression="c", # options: not explicit in code
)

eda_tools.kpss_test(
    series,
    nlags=10,       # int/str; string options not explicit in code
    regression="c", # c/ct
)

eda_tools.zivot_andrews_test(
    series,
    maxlag=10,
    regression="c", # options: not explicit in code
)

eda_tools.stationarity_tests(
    series,
    step=1,
    max_test_size=100000,
    adf_lag=10,
    kpss_lag=10,
    za_lag=10,
)

eda_tools.stationarity_summary(data, cols=None, **kwargs)

eda_tools.ljung_box_tests(
    returns,
    lags=(10, 20, 50),
    squared=True, # True/False
)
```

Use `step=h` for overlapping `h`-bar returns.

## Distribution / Tails

```python
eda_tools.distribution_report(
    series,
    q=0.95,
    tail="abs", # abs/right/left
    arch_lags=10,
    step=1,
    plot=True,  # True/False
)

eda_tools.normality_tests(
    series,
    step=1,
    max_test_size=100000,
    shapiro_size=5000,
    random_state=42,
)

eda_tools.arch_lm_test(series, nlags=10, step=1, max_test_size=100000)

eda_tools.hill_estimator(
    series,
    q=0.95,
    tail="abs", # abs/right/left
)

eda_tools.evt_gpd_fit(
    series,
    q=0.95,
    tail="abs", # abs/right/left
    plot=False, # True/False
)

eda_tools.class_balance(
    target,
    normalize=True, # True/False
    max_classes=50,
)

eda_tools.tail_dependence(
    x,
    y,
    q=0.95,
    tail="upper", # upper/lower
)

eda_tools.upside_downside_volatility(returns, threshold=0.0)
eda_tools.hit_rate(prediction, target, threshold=0.0)
```

## Seasonality / Time Buckets

```python
eda_tools.periodogram(
    series,
    fs=1.0,
    detrend="constant", # options: not explicit in code
    plot=True,          # True/False
)

eda_tools.hurst_exponent(
    series,
    method="rs", # rs/dfa
    min_window=16,
    max_window=None,
    n_windows=20,
)

eda_tools.cusum_test(series)

eda_tools.seasonality_report(
    series,
    fs=1.0,
    plot=True,     # True/False
    verbose=False, # True/False
)

eda_tools.calendar_seasonality(
    data,
    col=None,
    bucket="hour", # hour/dayofweek/month
    time_col=None,
)

eda_tools.missingness_by_time_bucket(
    data,
    col=None,
    bucket="hour", # hour/dayofweek/month
    time_col=None,
)

eda_tools.intraday_periodicity_heatmap(
    data,
    cols=None,
    agg="mean", # options: not explicit in code
    time_col=None,
    plot=True,  # True/False
)

eda_tools.seasonality_adjusted_surprise_report(
    data,
    col=None,
    bucket="hour",     # hour/dayofweek/month/date
    time_col=None,
    target=None,
    method="spearman", # pearson/spearman/kendall
)
```

## Feature vs Target

```python
eda_tools.feature_target_correlation(
    features,
    target,
    method="spearman", # pearson/spearman/kendall
)

eda_tools.ic_summary(
    features,
    target,
    method="spearman", # pearson/spearman/kendall
    hac_lags="auto",   # int/auto/None
    min_hac_lags=0,
)

eda_tools.cumulative_ic(
    features,
    target,
    method="spearman", # pearson/spearman
    cumulative="sum",  # sum/mean
    plot=True,         # True/False
)

eda_tools.rolling_ic(
    features,
    target,
    window=1000,
    min_periods=None,
    method="spearman", # pearson/spearman
)

eda_tools.rolling_ic_stats(
    features,
    target,
    window=1000,
    min_periods=None,
    method="spearman", # pearson/spearman/kendall
    hac_lags="auto",   # int/auto/None
    min_hac_lags=0,
    step=1,
)

eda_tools.feature_quantile_stats(features, target, quantiles=5, cost=None)

eda_tools.granger_causality(
    feature,
    target,
    maxlag=5,
    test="ssr_ftest", # options: not explicit in code
    verbose=False,    # True/False
)

eda_tools.mutual_information(
    features,
    target,
    discrete_target=None, # True/False/None
    n_neighbors=3,
    random_state=42,
)

eda_tools.conditional_ic(
    features,
    target,
    condition_feature,
    quantile=0.5,
    side="above",     # above/below
    method="spearman", # pearson/spearman/kendall
    hac_lags="auto",   # int/auto/None
)

eda_tools.rolling_conditional_ic(
    features,
    target,
    condition_feature,
    window=1000,
    min_periods=None,
    quantile=0.5,
    side="above",      # above/below
    method="spearman", # pearson/spearman/kendall
    step=1,
)

eda_tools.cross_sectional_ic(
    features,
    target,
    time_level=0,
    method="spearman", # options: not explicit in code
)

eda_tools.feature_target_report(
    data,
    features,
    target=None,
    price=None,
    horizons=(1,),
    log_return=True,     # True/False
    method="spearman",   # pearson/spearman/kendall; rolling curves only pearson/spearman
    rolling_window=None,
    min_periods=None,
    rolling_step=1,
    quantiles=5,
    cost=None,
    hac_lags="auto",     # int/auto/None
    plot=True,           # True/False
    run_granger=False,   # True/False
    granger_maxlag=5,
    run_nonlinear=False, # True/False
    verbose=False,       # True/False
)
```

## Feature Robustness / Leakage

```python
eda_tools.lead_lag_ic_report(
    features,
    target,
    max_lag=5,
    method="spearman", # pearson/spearman/kendall
    hac_lags="auto",   # int/auto/None
    plot=True,         # True/False
)

eda_tools.momentum_reversal_grid(
    price,
    lookbacks=(5, 10, 20, 60),
    horizons=(1, 5, 10),
    cost=0.0,
    log_return=True,    # True/False
    method="spearman",  # pearson/spearman/kendall
    hac_lags="auto",    # int/auto/None
)

eda_tools.regime_ic_report(
    features,
    target,
    regimes,
    method="spearman", # pearson/spearman/kendall
    quantiles=5,
    hac_lags="auto",   # int/auto/None
)

eda_tools.ic_by_block_report(
    features,
    target,
    block="W",
    method="spearman", # options: not explicit in code
    time_col=None,
)

eda_tools.multiple_testing_report(results, pvalue_col="pvalue_hac", alpha=0.05)

eda_tools.winsorization_rank_sensitivity(
    features,
    target,
    transforms=("raw", "winsor", "rank", "zscore", "log", "clip"), # raw/winsor/rank/zscore/log/clip
    limits=(0.01, 0.99),
    method="spearman", # pearson/spearman/kendall
    hac_lags="auto",   # int/auto/None
)

eda_tools.worldquant_operator_diagnostics(
    features,
    target,
    windows=(5, 20),
    operators=("rank", "ts_rank", "delta", "delay", "decay_linear", "signed_power", "scale"), # rank/ts_rank/delta/delay/decay_linear/signed_power/scale
    method="spearman", # pearson/spearman/kendall
)
```

For calendar blocks with a non-datetime index:

```python
eda_tools.ic_by_block_report(df[["datetime", "feature_1"]], target, block="W", method="spearman", time_col="datetime")
```

## Feature vs Feature

```python
eda_tools.correlation_matrix(
    data,
    features=None,
    method="pearson", # pearson/spearman/kendall
)

eda_tools.vif(data, features=None)

eda_tools.cluster_features(
    data,
    features=None,
    method="pearson",          # pearson/spearman/kendall
    linkage_method="average",  # options: not explicit in code
    use_abs=True,              # True/False
    plot=True,                 # True/False
)

eda_tools.pca_analysis(
    data,
    features=None,
    n_components=None,
    scale=True,  # True/False
    max_rows=None,
    random_state=42,
    plot=True,   # True/False
)

eda_tools.feature_relation_report(
    data,
    features,
    method="pearson", # pearson/spearman/kendall
    scale=True,       # True/False
    max_rows=10000,
    plot=True,        # True/False
)

eda_tools.alpha_diversity_report(
    signals,
    method="spearman", # options: not explicit in code
)
```

## Volatility / Risk

```python
eda_tools.realized_volatility(returns, window, min_periods=None, annualization=None)
eda_tools.bipower_variation(returns, window, min_periods=None)
eda_tools.realized_jump_report(returns, window, min_periods=None, jump_quantile=0.99)
eda_tools.rolling_sharpe(returns, window, min_periods=None, periods_per_year=None)

eda_tools.drawdown_diagnostics(
    series,
    input_type="returns", # returns/price/equity
)
```

## Liquidity / Costs / Microstructure

```python
eda_tools.turnover_cost_diagnostics(positions, returns=None, cost=0.0005)

eda_tools.liquidity_report(
    data,
    price_col="close",
    volume_col="volume",
    return_col=None,
    spread_col=None,
    high_col="high",
    low_col="low",
    windows=(100,),
    q=0.95,
)

eda_tools.carry_funding_basis_report(
    data,
    price_col="close",
    funding_col="funding_rate",
    basis_col=None,
    horizons=(1, 8, 24),
    log_return=True,    # True/False
    method="spearman",  # pearson/spearman/kendall
)

eda_tools.rolling_beta_residual_report(
    asset_returns,
    market_returns,
    window=500,
    min_periods=None,
    features=None,
    method="spearman", # pearson/spearman/kendall
)

eda_tools.order_flow_imbalance_report(
    data,
    bid_size_col="bid_size",
    ask_size_col="ask_size",
    bid_price_col="bid",
    ask_price_col="ask",
    mid_col=None,
    window=100,
)

eda_tools.microstructure_cost_report(
    data,
    price_col="close",
    fee_bps=0.0,
    spread_col=None,
    high_col="high",
    low_col="low",
    slippage_bps=0.0,
    edge=None,
)
```

## Removed From Public API

```text
lomb_scargle_periodogram
stl_decomposition
structural_breaks
tsne_projection
distance_correlation
rolling_distance_correlation
rolling_mutual_information
```

## Parameter options

- `plot`: `True` / `False`
- `grid`: `True` / `False`
- `legend`: `True` / `False`
- `verbose`: `True` / `False`
- `log_return`: `True` / `False`
- `cost_is_multiplier`: `True` / `False`
- `scale`: `True` / `False`
- `run_granger`: `True` / `False`
- `run_nonlinear`: `True` / `False`
- `normalize`: `True` / `False`
- `normal_overlay`: `True` / `False`
- `squared`: `True` / `False`
- `use_abs`: `True` / `False`
- `discrete_target`: `True` / `False` / `None`
- `method` for explicit correlation/IC functions: `pearson` / `spearman` / `kendall`
- `method` for `rolling_ic` and `cumulative_ic`: `pearson` / `spearman`
- `method` for `hurst_exponent`: `rs` / `dfa`
- `sections`: `summary` / `stationarity` / `acf_pacf` / `rolling` / `all`
- `tail` for distribution tails: `abs` / `right` / `left`
- `tail` for tail dependence: `upper` / `lower`
- `dist`: `normal` / `student_t` / `both`
- `bucket` for `calendar_seasonality` and `missingness_by_time_bucket`: `hour` / `dayofweek` / `month`
- `bucket` for `seasonality_adjusted_surprise_report`: `hour` / `dayofweek` / `month` / `date`
- `cumulative`: `sum` / `mean`
- `side`: `above` / `below`
- `hac_lags`: integer / `auto` / `None`
- `input_type`: `returns` / `price` / `equity`
- `regression` for `kpss_test`: `c` / `ct`
- `transforms`: `raw` / `winsor` / `rank` / `zscore` / `log` / `clip`
- `operators`: `rank` / `ts_rank` / `delta` / `delay` / `decay_linear` / `signed_power` / `scale`
- `agg`: options not explicit in code
- `detrend`: options not explicit in code
- `test` in `granger_causality`: options not explicit in code
- `linkage_method`: options not explicit in code
- `method` in `cross_sectional_ic`, `ic_by_block_report`, and `alpha_diversity_report`: options not explicit in code
- `regression` in `adf_test` and `zivot_andrews_test`: options not explicit in code
