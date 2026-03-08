#!/usr/bin/env python3
"""
Test script to verify all components are properly initialized
"""

import sys
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("=" * 70)
print("TESTING TRADING ENGINE INTEGRATION")
print("=" * 70)

try:
    # Test imports
    print("\n1. Testing imports...")
    from ai_trade_engine import TradingEngine, MarketState, Decision

    print("✅ All imports successful")

    # Test class creation
    print("\n2. Testing class instantiation...")

    # Create mock config
    config = {
        "general": {"primary_symbol": "BTCUSDm", "paper_trading": True},
        "trading": {"initial_balance": 10000.0},
        "mt5": {"enable": False},
    }

    # Test MarketState
    ms = MarketState(
        symbol="BTCUSDm",
        price=75000.0,
        bid=74999.0,
        ask=75001.0,
        spread=2.0,
        volatility=0.01,
        htf_trend=0.3,
    )
    print(f"✅ MarketState created: {ms.symbol} @ ${ms.price:.2f}")

    # Test Decision
    decision = Decision(
        direction=1,
        confidence=0.75,
        risk=0.02,
        position_size=0.1,
        reason="Test decision",
        stop_loss=74000.0,
        take_profit=76000.0,
        risk_reward=2.0,
        market_state=ms,
    )
    print(f"✅ Decision created: {decision.reason}")

    # Test TradingEngine (with minimal config)
    engine = TradingEngine(account_balance=10000.0, config=config)
    print(f"✅ TradingEngine created with symbol: {engine.current_symbol}")

    # Check components
    print("\n3. Checking internal components...")
    print(f"   - TradingSystem: {type(engine.trading_system).__name__}")
    print(
        f"   - DataCollector: {type(engine.data_collector).__name__ if engine.data_collector else 'None'}"
    )
    print(f"   - Active positions: {len(engine.active_positions)}")
    print(f"   - MT5 connector: {'Available' if engine.mt5 else 'None'}")

    # Test methods
    print("\n4. Testing method interfaces...")
    print(f"   - analyze_market() exists: {hasattr(engine, 'analyze_market')}")
    print(f"   - execute_trade() exists: {hasattr(engine, 'execute_trade')}")
    print(f"   - update_positions() exists: {hasattr(engine, 'update_positions')}")
    print(
        f"   - get_performance_report() exists: {hasattr(engine, 'get_performance_report')}"
    )

    # Test pip size
    pip_size = engine.get_pip_size("BTCUSDm")
    print(f"   - Pip size for BTCUSDm: {pip_size}")

    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED - TradingEngine is properly initialized!")
    print("=" * 70)

except Exception as e:
    print(f"\n❌ TEST FAILED: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
