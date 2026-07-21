"""Generate the committed strategy snapshot, metrics, and charts."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from strategy import StrategyConfig, compute_strategy, download_prices, summarize_results


DEFAULT_START = "2013-01-01"
DEFAULT_END_EXCLUSIVE = "2026-07-21"


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "Simple-Strategy"})
    plt.close(figure)


def _style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#d1d5db", linewidth=0.6, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _write_charts(frame: pd.DataFrame, output_dir: Path, config: StrategyConfig) -> None:
    strategy_equity = (1.0 + frame["strategy_return"]).cumprod()
    benchmark_equity = (1.0 + frame["benchmark_return"]).cumprod()

    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    axis.plot(strategy_equity.index, strategy_equity, label="Strategy", color="#0f766e", linewidth=2.0)
    axis.plot(benchmark_equity.index, benchmark_equity, label="SPY buy-and-hold", color="#374151", linewidth=1.5)
    axis.set_title("Growth of $1")
    axis.set_ylabel("Portfolio value")
    axis.legend(frameon=False)
    _style_axis(axis)
    _save_figure(figure, output_dir / "equity-curve.png")

    strategy_drawdown = strategy_equity / strategy_equity.cummax() - 1.0
    benchmark_drawdown = benchmark_equity / benchmark_equity.cummax() - 1.0
    figure, axis = plt.subplots(figsize=(10.5, 4.6))
    axis.fill_between(strategy_drawdown.index, strategy_drawdown, 0, label="Strategy", color="#0f766e", alpha=0.55)
    axis.plot(benchmark_drawdown.index, benchmark_drawdown, label="SPY buy-and-hold", color="#374151", linewidth=1.1)
    axis.set_title("Drawdown from previous peak")
    axis.set_ylabel("Drawdown")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axis.legend(frameon=False)
    _style_axis(axis)
    _save_figure(figure, output_dir / "drawdowns.png")

    figure, axes = plt.subplots(3, 1, figsize=(10.5, 8.4), sharex=True)
    axes[0].plot(frame.index, frame["term_structure_lag"], color="#374151", linewidth=1.0)
    axes[0].axhline(config.term_structure_threshold, color="#b45309", linewidth=1.2, linestyle="--", label="Regime threshold")
    axes[0].set_ylabel("VIX3M / VIX")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].set_title("Lagged signal, realized volatility, and exposure")

    axes[1].plot(frame.index, frame["realized_volatility_lag"], color="#7c3aed", linewidth=1.0, label="Lagged realized volatility")
    axes[1].axhline(config.volatility_target, color="#b45309", linewidth=1.2, linestyle="--", label="10% target")
    axes[1].set_ylabel("Annualized vol")
    axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes[1].legend(frameon=False, loc="upper right")

    axes[2].fill_between(frame.index, frame["exposure"], 0, color="#0f766e", alpha=0.65)
    axes[2].set_ylabel("SPY exposure")
    axes[2].set_ylim(0, config.max_leverage * 1.05)
    axes[2].set_xlabel("Date")
    for axis in axes:
        _style_axis(axis)
    _save_figure(figure, output_dir / "strategy-diagnostics.png")


def _derived_export(frame: pd.DataFrame) -> pd.DataFrame:
    strategy_equity = (1.0 + frame["strategy_return"]).cumprod()
    benchmark_equity = (1.0 + frame["benchmark_return"]).cumprod()
    return pd.DataFrame(
        {
            "term_structure_lag": frame["term_structure_lag"],
            "realized_volatility_lag": frame["realized_volatility_lag"],
            "regime_on": frame["regime_on"].astype(int),
            "exposure": frame["exposure"],
            "turnover": frame["turnover"],
            "strategy_return": frame["strategy_return"],
            "benchmark_return": frame["benchmark_return"],
            "strategy_equity": strategy_equity,
            "benchmark_equity": benchmark_equity,
        },
        index=frame.index,
    )


def _update_readme(metrics: dict, readme_path: Path) -> None:
    if not readme_path.exists():
        return
    start_marker = "<!-- METRICS_TABLE_START -->"
    end_marker = "<!-- METRICS_TABLE_END -->"
    current = readme_path.read_text(encoding="utf-8")
    if start_marker not in current or end_marker not in current:
        raise ValueError("README metrics markers are missing")

    strategy = metrics["strategy"]
    benchmark = metrics["benchmark"]
    active = metrics["active"]
    trading = metrics["trading"]
    sample = metrics["sample"]
    table = "\n".join(
        [
            start_marker,
            f"Sample: **{sample['start']} to {sample['end']}**, {sample['observations']:,} aligned trading observations.",
            "",
            "| Metric | Strategy | SPY buy-and-hold |",
            "|---|---:|---:|",
            f"| CAGR | {strategy['cagr']:.2%} | {benchmark['cagr']:.2%} |",
            f"| Annualized volatility | {strategy['annual_volatility']:.2%} | {benchmark['annual_volatility']:.2%} |",
            f"| Sharpe (0% risk-free rate) | {strategy['sharpe']:.3f} | {benchmark['sharpe']:.3f} |",
            f"| Maximum drawdown | {strategy['max_drawdown']:.2%} | {benchmark['max_drawdown']:.2%} |",
            f"| Total return | {strategy['total_return']:.2%} | {benchmark['total_return']:.2%} |",
            "",
            "| Relative/trading diagnostic | Value |",
            "|---|---:|",
            f"| Annualized active return | {active['annual_return']:.2%} |",
            f"| Information ratio | {active['information_ratio']:.3f} |",
            f"| Correlation with SPY | {active['correlation']:.3f} |",
            f"| Beta to SPY | {active['beta']:.3f} |",
            f"| Average SPY exposure | {trading['average_exposure']:.1%} |",
            f"| Annualized turnover | {trading['annualized_turnover']:.2f}x |",
            f"| Regime on | {trading['regime_on_fraction']:.1%} of observations |",
            end_marker,
        ]
    )
    prefix, remainder = current.split(start_marker, 1)
    _, suffix = remainder.split(end_marker, 1)
    readme_path.write_text(prefix + table + suffix, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END_EXCLUSIVE, help="exclusive Yahoo Finance end date")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = StrategyConfig()
    prices = download_prices(args.start, args.end)
    frame = compute_strategy(prices, config)
    metrics = {
        "schema_version": "simple-strategy-results/v1",
        "data_source": "Yahoo Finance adjusted daily closes",
        "requested_start": args.start,
        "requested_end_exclusive": args.end,
        **summarize_results(frame, config),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export = _derived_export(frame)
    export.index.name = "date"
    snapshot_path = args.output_dir / "backtest.csv"
    export.to_csv(snapshot_path, float_format="%.10g")
    metrics["derived_snapshot_sha256"] = sha256(snapshot_path.read_bytes()).hexdigest()
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_charts(frame, args.output_dir, config)
    _update_readme(metrics, Path("README.md"))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
