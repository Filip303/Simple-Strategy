import unittest

import numpy as np
import pandas as pd

from strategy import StrategyConfig, compute_strategy, summarize_results


def synthetic_prices(rows: int = 160) -> pd.DataFrame:
    index = pd.bdate_range("2020-01-01", periods=rows)
    steps = np.arange(rows, dtype=float)
    spy_returns = 0.0004 + 0.006 * np.sin(steps / 7.0)
    spy = 100.0 * np.cumprod(1.0 + spy_returns)
    vix = 18.0 + 3.0 * np.sin(steps / 11.0)
    vix3m = vix * (1.04 + 0.08 * np.sin(steps / 17.0))
    return pd.DataFrame({"SPY": spy, "VIX": vix, "VIX3M": vix3m}, index=index)


class StrategyTests(unittest.TestCase):
    def test_features_are_lagged_before_row_return(self):
        config = StrategyConfig(realized_volatility_window=10)
        original = synthetic_prices()
        changed = original.copy()
        changed.iloc[-1, changed.columns.get_loc("SPY")] *= 1.25
        changed.iloc[-1, changed.columns.get_loc("VIX")] *= 2.0
        changed.iloc[-1, changed.columns.get_loc("VIX3M")] *= 0.5

        base_result = compute_strategy(original, config)
        changed_result = compute_strategy(changed, config)

        self.assertAlmostEqual(base_result.iloc[-1]["exposure"], changed_result.iloc[-1]["exposure"])
        self.assertNotAlmostEqual(
            base_result.iloc[-1]["benchmark_return"],
            changed_result.iloc[-1]["benchmark_return"],
        )

    def test_cost_accounting_and_exposure_bounds(self):
        config = StrategyConfig(realized_volatility_window=10, cost_bps=7.5, max_leverage=1.5)
        result = compute_strategy(synthetic_prices(), config)
        expected = result["gross_strategy_return"] - result["turnover"] * 7.5 / 10_000.0
        np.testing.assert_allclose(result["strategy_return"], expected, rtol=0.0, atol=1e-15)
        self.assertGreaterEqual(float(result["exposure"].min()), 0.0)
        self.assertLessEqual(float(result["exposure"].max()), 1.5)

    def test_summary_is_finite_and_aligned(self):
        config = StrategyConfig(realized_volatility_window=10)
        result = compute_strategy(synthetic_prices(), config)
        summary = summarize_results(result, config)
        self.assertEqual(summary["strategy"]["observations"], len(result))
        self.assertEqual(summary["benchmark"]["observations"], len(result))
        self.assertTrue(np.isfinite(summary["strategy"]["sharpe"]))
        self.assertTrue(np.isfinite(summary["active"]["tracking_error"]))


if __name__ == "__main__":
    unittest.main()
