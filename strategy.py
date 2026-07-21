"""Core implementation of the volatility term-structure strategy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


TRADING_DAYS = 252


@dataclass(frozen=True)
class StrategyConfig:
    """Parameters that define the strategy and its simplified cost model."""

    term_structure_threshold: float = 1.0
    volatility_target: float = 0.10
    realized_volatility_window: int = 20
    max_leverage: float = 2.0
    cost_bps: float = 1.0
    annualization: int = TRADING_DAYS

    def validated(self) -> "StrategyConfig":
        if self.term_structure_threshold <= 0:
            raise ValueError("term_structure_threshold must be positive")
        if self.volatility_target <= 0:
            raise ValueError("volatility_target must be positive")
        if self.realized_volatility_window < 2:
            raise ValueError("realized_volatility_window must be at least 2")
        if self.max_leverage <= 0:
            raise ValueError("max_leverage must be positive")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")
        if self.annualization <= 0:
            raise ValueError("annualization must be positive")
        return self

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self.validated())


def download_prices(start: str, end: str) -> pd.DataFrame:
    """Download adjusted closes using explicit ticker-keyed columns.

    Yahoo Finance treats ``end`` as exclusive. The returned columns are SPY,
    VIX, and VIX3M, ordered explicitly instead of relying on provider order.
    """

    tickers = ["SPY", "^VIX", "^VIX3M"]
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=False,
    )
    if raw.empty:
        raise ValueError("Yahoo Finance returned no data")
    if not isinstance(raw.columns, pd.MultiIndex) or "Close" not in raw.columns.get_level_values(0):
        raise ValueError("unexpected Yahoo Finance response: adjusted Close columns are missing")

    close = raw["Close"]
    missing = [ticker for ticker in tickers if ticker not in close.columns]
    if missing:
        raise ValueError(f"missing adjusted close series: {', '.join(missing)}")
    prices = close.loc[:, tickers].rename(columns={"^VIX": "VIX", "^VIX3M": "VIX3M"})
    prices = prices.dropna().sort_index()
    if prices.empty or not prices.index.is_unique:
        raise ValueError("price history must be non-empty with a unique index")
    return prices


def compute_strategy(prices: pd.DataFrame, config: StrategyConfig = StrategyConfig()) -> pd.DataFrame:
    """Compute aligned features, exposure, returns, and transaction costs.

    Exposure on row ``t`` is based on features shifted by one observation, so
    it uses information through ``t-1``. That exposure earns the row-``t`` SPY
    close-to-close return. This timing convention is explicit and unit-tested.
    """

    config = config.validated()
    required = ["SPY", "VIX", "VIX3M"]
    missing = [column for column in required if column not in prices.columns]
    if missing:
        raise ValueError(f"prices are missing columns: {', '.join(missing)}")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("price index must be unique and monotonically increasing")
    if not np.isfinite(prices[required].to_numpy(dtype=float)).all():
        raise ValueError("prices contain NaN or infinite values")
    if (prices[required] <= 0).any().any():
        raise ValueError("prices and index levels must be positive")

    output = prices[required].copy()
    output["spy_return"] = output["SPY"].pct_change()
    output["term_structure"] = output["VIX3M"] / output["VIX"]
    output["term_structure_lag"] = output["term_structure"].shift(1)
    output["realized_volatility_lag"] = (
        output["spy_return"]
        .rolling(config.realized_volatility_window)
        .std()
        .shift(1)
        * sqrt(config.annualization)
    )
    output["raw_exposure"] = (
        config.volatility_target / output["realized_volatility_lag"]
    ).clip(upper=config.max_leverage)
    output["regime_on"] = output["term_structure_lag"] > config.term_structure_threshold
    output["exposure"] = output["regime_on"].astype(float) * output["raw_exposure"]
    output["turnover"] = output["exposure"].diff().abs().fillna(0.0)
    output["gross_strategy_return"] = output["exposure"] * output["spy_return"]
    output["transaction_cost"] = output["turnover"] * config.cost_bps / 10_000.0
    output["strategy_return"] = output["gross_strategy_return"] - output["transaction_cost"]
    output["benchmark_return"] = output["spy_return"]
    output = output.dropna().copy()

    if output.empty or not np.isfinite(output.to_numpy(dtype=float)).all():
        raise ValueError("strategy output is empty or non-finite")
    if (output["exposure"] < 0).any() or (output["exposure"] > config.max_leverage).any():
        raise AssertionError("exposure escaped its declared bounds")
    return output


def _performance(returns: pd.Series, annualization: int) -> dict[str, float | int | None]:
    values = returns.to_numpy(dtype=float)
    if values.size < 2 or not np.isfinite(values).all() or np.any(values <= -1.0):
        raise ValueError("returns must contain at least two finite simple returns greater than -1")
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(equity)
    drawdowns = equity / peaks - 1.0
    total_return = float(equity[-1] - 1.0)
    years = values.size / annualization
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0)
    annual_return = float(np.mean(values) * annualization)
    annual_volatility = float(np.std(values, ddof=1) * sqrt(annualization))
    sharpe = annual_return / annual_volatility if annual_volatility > 0 else None
    max_drawdown = float(np.min(drawdowns))
    return {
        "observations": int(values.size),
        "total_return": total_return,
        "cagr": cagr,
        "annual_return_arithmetic": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": cagr / abs(max_drawdown) if max_drawdown < 0 else None,
        "positive_day_rate": float(np.mean(values > 0.0)),
    }


def summarize_results(frame: pd.DataFrame, config: StrategyConfig) -> dict[str, Any]:
    """Return machine-readable descriptive strategy, benchmark, and active metrics."""

    strategy = frame["strategy_return"]
    benchmark = frame["benchmark_return"]
    active = strategy - benchmark
    tracking_error = float(active.std(ddof=1) * sqrt(config.annualization))
    benchmark_variance = float(benchmark.var(ddof=1))
    beta = float(strategy.cov(benchmark) / benchmark_variance) if benchmark_variance > 0 else None
    return {
        "configuration": config.to_dict(),
        "sample": {
            "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()),
            "observations": int(len(frame)),
        },
        "strategy": _performance(strategy, config.annualization),
        "benchmark": _performance(benchmark, config.annualization),
        "active": {
            "annual_return": float(active.mean() * config.annualization),
            "tracking_error": tracking_error,
            "information_ratio": (
                float(active.mean() * config.annualization / tracking_error)
                if tracking_error > 0
                else None
            ),
            "correlation": float(strategy.corr(benchmark)),
            "beta": beta,
        },
        "trading": {
            "average_exposure": float(frame["exposure"].mean()),
            "maximum_exposure": float(frame["exposure"].max()),
            "annualized_turnover": float(frame["turnover"].mean() * config.annualization),
            "regime_on_fraction": float(frame["regime_on"].mean()),
            "total_modelled_cost": float(frame["transaction_cost"].sum()),
        },
    }
