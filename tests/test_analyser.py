"""
Tests for the Stock Price Analyser.
All tests use synthetic DataFrames — no live network calls.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import patch

from analyser import (
    add_indicators,
    compute_summary,
    fetch_data,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_df(days: int = 100, start_price: float = 100.0, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame for testing."""
    rng = np.random.default_rng(seed)

    close = start_price + np.cumsum(rng.normal(0, 1, days))
    close = np.maximum(close, 1.0)

    # FIX: use a fixed start date so the index length never depends
    # on what day of the week today is
    dates = pd.bdate_range(start="2020-01-01", periods=days)

    return pd.DataFrame({
        "Open":   close * rng.uniform(0.99, 1.01, days),
        "High":   close * rng.uniform(1.00, 1.02, days),
        "Low":    close * rng.uniform(0.98, 1.00, days),
        "Close":  close,
        "Volume": rng.integers(1_000_000, 10_000_000, days),
    }, index=dates)



    
@pytest.fixture
def sample_df():
    return make_df()


@pytest.fixture
def small_df():
    """DataFrame too small for SMA_50 (fewer than 50 rows)."""
    return make_df(days=30)


# ── add_indicators ────────────────────────────────────────────────────────────

class TestAddIndicators:
    def test_adds_sma_20(self, sample_df):
        result = add_indicators(sample_df)
        assert "SMA_20" in result.columns

    def test_adds_sma_50(self, sample_df):
        result = add_indicators(sample_df)
        assert "SMA_50" in result.columns

    def test_adds_ema_12(self, sample_df):
        result = add_indicators(sample_df)
        assert "EMA_12" in result.columns

    def test_adds_daily_return(self, sample_df):
        result = add_indicators(sample_df)
        assert "Daily_Return" in result.columns

    def test_adds_volatility(self, sample_df):
        result = add_indicators(sample_df)
        assert "Volatility_20" in result.columns

    def test_does_not_modify_original(self, sample_df):
        original_cols = list(sample_df.columns)
        add_indicators(sample_df)
        assert list(sample_df.columns) == original_cols

    def test_sma_20_is_nan_for_first_19_rows(self, sample_df):
        result = add_indicators(sample_df)
        assert result["SMA_20"].iloc[:19].isna().all()

    def test_sma_20_not_nan_from_row_20(self, sample_df):
        result = add_indicators(sample_df)
        assert not result["SMA_20"].iloc[19:].isna().any()

    def test_daily_return_first_row_is_nan(self, sample_df):
        result = add_indicators(sample_df)
        assert pd.isna(result["Daily_Return"].iloc[0])

    def test_sma_50_all_nan_when_less_than_50_rows(self, small_df):
        result = add_indicators(small_df)
        assert result["SMA_50"].isna().all()


# ── compute_summary ───────────────────────────────────────────────────────────

class TestComputeSummary:
    def test_returns_dict(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        assert isinstance(result, dict)

    def test_contains_required_keys(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        required = [
            "ticker", "period_start", "period_end", "trading_days",
            "current_price", "period_high", "period_low", "total_return_pct",
            "avg_daily_return", "best_day_pct", "worst_day_pct",
            "volatility_ann", "sma_20", "sma_50",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_ticker_is_correct(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("TSLA", df)
        assert result["ticker"] == "TSLA"

    def test_trading_days_matches_df_length(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        assert result["trading_days"] == len(sample_df)

    def test_period_high_gte_period_low(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        assert result["period_high"] >= result["period_low"]

    def test_current_price_equals_last_close(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        assert result["current_price"] == round(float(sample_df["Close"].iloc[-1]), 2)

    def test_total_return_positive_when_price_rose(self):
        df = make_df(start_price=100.0, seed=1)
        # Force last price to be higher than first
        df.iloc[-1, df.columns.get_loc("Close")] = df["Close"].iloc[0] * 1.5
        df = add_indicators(df)
        result = compute_summary("AAPL", df)
        assert result["total_return_pct"] > 0

    def test_total_return_negative_when_price_fell(self):
        df = make_df(start_price=100.0, seed=1)
        # Force last price to be lower than first
        df.iloc[-1, df.columns.get_loc("Close")] = df["Close"].iloc[0] * 0.5
        df = add_indicators(df)
        result = compute_summary("AAPL", df)
        assert result["total_return_pct"] < 0

    def test_best_day_gte_worst_day(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        assert result["best_day_pct"] >= result["worst_day_pct"]

    def test_dates_are_formatted_strings(self, sample_df):
        df = add_indicators(sample_df)
        result = compute_summary("AAPL", df)
        # Should parse without error
        datetime.strptime(result["period_start"], "%Y-%m-%d")
        datetime.strptime(result["period_end"], "%Y-%m-%d")


# ── fetch_data ────────────────────────────────────────────────────────────────

class TestFetchData:
    def test_raises_on_empty_response(self):
        """fetch_data should raise ValueError if yfinance returns empty data."""
        with patch("analyser.yf.download", return_value=pd.DataFrame()):
            with pytest.raises(ValueError, match="No data returned"):
                fetch_data("FAKE", "1y")

    def test_returns_dataframe_on_success(self):
        mock_df = make_df()
        with patch("analyser.yf.download", return_value=mock_df):
            result = fetch_data("AAPL", "1y")
        assert isinstance(result, pd.DataFrame)
        assert not result.empty