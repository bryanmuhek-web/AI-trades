#!/usr/bin/env python3
"""
Test script to verify timeframe normalization in MT5Connector.
After applying the fix (mapping "1h" → "H1", "15m" → "M15", etc.), this script
fetches real data for each timeframe and validates that trends are non‑zero.
"""

import sys
import numpy as np
import pandas as pd
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("timeframe_test")

try:
    from mt5_connector import MT5Connector
    from ai_trade_engine import (
        RealTimeDataCollector,
        HierarchicalTimescales,
        RegimeDetector,
        load_config,
    )
except ImportError as e:
    logger.error(f"Failed to import modules: {e}")
    sys.exit(1)


def test_timeframe(mt5, symbol, tf_string):
    """Fetch and analyze one timeframe."""
    logger.info(f"\n--- Testing timeframe: {tf_string} ---")
    df = mt5.get_historical_data(symbol, tf_string, 100)
    if df is None or df.empty:
        logger.error(f"❌ Failed to fetch data for {tf_string}")
        return None
    last_time = df.index[-1]
    last_close = df["close"].iloc[-1]
    logger.info(
        f"✅ Data fetched: last bar time = {last_time}, close = {last_close:.2f}"
    )

    # Check freshness
    now = datetime.now(last_time.tzinfo)
    delta = now - last_time
    logger.info(f"   Age: {delta.total_seconds() / 60:.1f} minutes")

    # Compute simple trend from last 20 bars
    prices = df["close"].values[-20:]
    if len(prices) >= 5:
        x = np.arange(len(prices))
        slope, _ = np.polyfit(x, prices, 1)
        norm_slope = (
            np.tanh(slope * 100 / np.mean(prices)) if np.mean(prices) != 0 else 0
        )
        logger.info(
            f"   Trend slope (last 20): {slope:.6f}, normalized: {norm_slope:.4f}"
        )
    else:
        logger.warning("   Not enough data for trend calc")

    # Compute volatility
    returns = df["close"].pct_change().dropna()
    if len(returns) > 0:
        vol = returns.std()
        logger.info(f"   Volatility (daily %): {vol * 100:.3f}%")
    return df


def test_full_pipeline(mt5, symbol):
    """Run the full data collection and analysis pipeline."""
    logger.info("\n--- Testing full pipeline (MarketState + analysis) ---")
    collector = RealTimeDataCollector(mt5)
    market_state = collector.collect_market_data(symbol)
    if not market_state:
        logger.error("❌ Could not collect market state")
        return

    logger.info(f"MarketState: price={market_state.price:.2f}")
    logger.info(
        f"  volatility={market_state.volatility:.6f} ({market_state.volatility * 100:.3f}%)"
    )
    logger.info(
        f"  htf_trend={market_state.htf_trend:.4f}, mtf_trend={market_state.mtf_trend:.4f}, ltf_trend={market_state.ltf_trend:.4f}"
    )

    # Get historical data for timescale analysis
    hist = mt5.get_multi_timeframe_data(symbol)
    timescale_data = {}
    for tf in ["1h", "15m", "5m"]:
        if tf in hist and hist[tf] is not None and not hist[tf].empty:
            timescale_data[tf] = hist[tf]["close"].values
        else:
            timescale_data[tf] = np.array([market_state.price] * 20)

    ht = HierarchicalTimescales()
    ts_res = ht.analyze_confluence(timescale_data)
    logger.info(
        f"Timescale analysis: confluence={ts_res.get('confluence', 0):.4f}, aligned={ts_res.get('aligned', False)}"
    )

    # Regime detection
    detector = RegimeDetector()
    if "1h" in timescale_data and len(timescale_data["1h"]) > 20:
        regime = detector.detect_regime(timescale_data["1h"])
        logger.info(
            f"Regime detection: {regime['regime']}, confidence={regime['confidence']:.2%}"
        )


def main():
    logger.info("=" * 60)
    logger.info("TIMEFRAME FIX VERIFICATION TEST")
    logger.info("=" * 60)

    config = load_config("config.yaml")
    symbol = config.get("general", {}).get("primary_symbol", "BTCUSDm")

    mt5 = MT5Connector()
    if not mt5.connect():
        logger.error("Failed to connect to MT5")
        return

    # Test each timeframe string used by the system
    test_timeframes = ["1h", "15m", "5m", "1m"]  # include 1m if used
    for tf in test_timeframes:
        test_timeframe(mt5, symbol, tf)

    # Run the full pipeline
    test_full_pipeline(mt5, symbol)

    mt5.disconnect()
    logger.info(
        "\nTest completed. If you see real data and non‑zero trends, the fix works!"
    )


if __name__ == "__main__":
    main()
