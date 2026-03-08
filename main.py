"""
main.py
AI Trading System v4.1 - Clean Orchestrator
All trading logic delegated to TradingEngine (ai_trade_engine.py)
"""

import os
import time
import pickle
import yaml
import logging
from datetime import datetime
import signal
import sys
import math
import traceback
import json
from typing import Dict

import numpy as np  # needed for type hints (but not directly used, keep if used in logging)  # noqa: F401

# === Setup logging ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("trading_system.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# === Import modules ===
# Only import monitor – query is used inside knowledge_connector, not directly here
try:
    from knowledge_engine.monitor import show_knowledge_stats

    logger.info("Knowledge engine modules imported successfully")
except ImportError as e:
    logger.error(f"Failed to import knowledge engine: {e}")
    sys.exit(1)

# === Import TradingEngine from ai_trade_engine ===
try:
    from ai_trade_engine import TradingEngine

    logger.info("✅ TradingEngine imported from ai_trade_engine")
    HAS_TRADING_ENGINE = True
except ImportError as e:
    logger.error(f"Failed to import trading modules: {e}")
    HAS_TRADING_ENGINE = False
    sys.exit(1)

# === Configuration ===
CONFIG_FILE = "config.yaml"
KNOWLEDGE_STORE = "knowledge_engine/store.pkl"
DOCUMENTS_PATH = "knowledge_engine/documents"


def load_yaml_config(config_path: str = CONFIG_FILE) -> Dict:
    """Load configuration from YAML file (with multi‑document support)"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            documents = list(yaml.safe_load_all(f))
            config = {}
            for doc in documents:
                if isinstance(doc, dict):
                    config.update(doc)
            logger.info(f"Configuration loaded from {config_path}")
            return config
    except Exception as e:
        logger.error(f"Failed to load YAML config from {config_path}: {e}")
        return {}


def save_yaml_config(config: Dict, config_path: str = CONFIG_FILE):
    """Save configuration to YAML file"""
    try:
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Configuration saved to {config_path}")
    except Exception as e:
        logger.error(f"Failed to save YAML config: {e}")


def load_knowledge():
    """Load knowledge base from pickle file"""
    if os.path.exists(KNOWLEDGE_STORE):
        with open(KNOWLEDGE_STORE, "rb") as f:
            return pickle.load(f)
    return None


class TradingBot:
    """
    Main trading bot – now a thin orchestrator.
    All trading decisions are delegated to TradingEngine.
    """

    def __init__(self, config_path: str = CONFIG_FILE):
        self.config = self.load_yaml_config(config_path)
        self.knowledge_base = None
        self.trading_engine = None
        self.running = False
        self.start_time = None
        self.cycle_count = 0
        self.total_trades = 0

        # Basic settings from config
        general_config = self.config.get("general", {})
        self.current_symbol = general_config.get("primary_symbol", "BTCUSDm")
        self.learning_enabled = self.config.get("learning", {}).get(
            "enable_learning", False
        )

        logger.info(f"✅ TradingBot initialized for symbol: {self.current_symbol}")

    def load_yaml_config(self, config_path: str) -> dict:
        """Load YAML config with defaults – kept for completeness."""
        default_config = {
            "general": {
                "name": "AI Trading System v4.1",
                "version": "4.1.0",
                "log_level": "INFO",
                "update_interval": 60,
                "max_runtime_hours": 24,
                "enable_learning": True,
                "enable_knowledge": True,
                "enable_trading": True,
                "paper_trading": True,
                "symbols": ["BTCUSDm"],
                "primary_symbol": "BTCUSDm",
                "data_timeframe": "H1",
            },
            "knowledge": {
                "documents_path": "knowledge_engine/documents",
                "store_path": "knowledge_engine/store.pkl",
                "chunk_size": 500,
                "overlap": 50,
                "embedding_model": "all-MiniLM-L6-v2",
            },
            "trading": {
                "risk_per_trade": 0.02,
                "max_daily_loss": 0.05,
                "max_positions": 3,
                "min_confidence": 0.65,
                "min_risk_reward": 1.0,
                "enable_stop_loss": True,
                "enable_take_profit": True,
                "trailing_stop": False,
            },
                "mt5": {
                "enable": True,
                "login": "YOUR_MT5_LOGIN",
                "password": "YOUR_MT5_PASSWORD",
                "server": "YOUR_MT5_SERVER",
                "path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe",
                "timeout": 10000,
                "retry_attempts": 3,
                "retry_delay": 5,
            },
            "learning": {
                "enable_learning": True,
                "learning_db_path": "trade_learning_db.json",
                "min_trades_for_learning": 10,
                "confidence_adjustment_enabled": True,
                "save_learning_db": True,
                "knowledge_categories": [
                    "core_strategies",
                    "risk_psychology",
                    "quantitative_models",
                    "trade_journals",
                ],
            },
            "monitoring": {
                "performance_update_interval": 10,
                "save_performance_logs": True,
                "telemetry_enabled": True,
            },
        }

        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    documents = list(yaml.safe_load_all(f))
                    user_config = {}
                    for doc in documents:
                        if isinstance(doc, dict):
                            user_config.update(doc)

                def deep_merge(base, update):
                    for key, value in update.items():
                        if (
                            key in base
                            and isinstance(base[key], dict)
                            and isinstance(value, dict)
                        ):
                            deep_merge(base[key], value)
                        else:
                            base[key] = value
                    return base

                config = deep_merge(default_config.copy(), user_config)
                logger.info(f"YAML configuration loaded from {config_path}")
                mt5_enabled = config.get("mt5", {}).get("enable", False)
                paper_trading = config.get("general", {}).get("paper_trading", True)
                primary_symbol = config.get("general", {}).get(
                    "primary_symbol", "BTCUSDm"
                )
                logger.info(f"MT5 Enabled: {mt5_enabled}")
                logger.info(f"Paper Trading: {paper_trading}")
                logger.info(f"Primary Symbol: {primary_symbol}")
            except Exception as e:
                logger.error(f"Failed to load YAML config: {e}, using defaults")
                config = default_config
        else:
            logger.info(f"Config file {config_path} not found, using defaults")
            config = default_config
            try:
                with open(config_path, "w", encoding="utf-8") as f:
                    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
                logger.info(f"Default YAML config saved to {config_path}")
            except Exception as e:
                logger.error(f"Failed to save default YAML config: {e}")

        return config

    def setup_knowledge_base(self) -> bool:
        """Load knowledge base from pre-built store.pkl."""
        try:
            knowledge_config = self.config.get("knowledge", {})
            store_path = knowledge_config.get("store_path", KNOWLEDGE_STORE)

            if os.path.exists(store_path):
                logger.info("Loading existing knowledge base...")
                with open(store_path, "rb") as f:
                    self.knowledge_base = pickle.load(f)
                logger.info(
                    f"Knowledge base loaded: {len(self.knowledge_base.get('chunks', []))} chunks"
                )
                show_knowledge_stats(self.knowledge_base)

                return True
            else:
                logger.warning(
                    f"Knowledge store not found at {store_path}. "
                    "Please run build_knowledge.py first to create it."
                )
                return False
        except Exception as e:
            logger.error(f"Knowledge base setup failed: {e}")
            return False

    def initialize_trading_engine(self) -> bool:
        """Initialize TradingEngine – unchanged."""
        try:
            general_config = self.config.get("general", {})
            trading_config = self.config.get("trading", {})
            learning_config = self.config.get("learning", {})
            mt5_config = self.config.get("mt5", {})

            engine_config = {
                "enable_mt5": mt5_config.get("enable", False),
                "symbol": general_config.get("primary_symbol", "BTCUSDm"),
                "risk_per_trade": trading_config.get("risk_per_trade", 0.02),
                "max_positions": trading_config.get("max_positions", 3),
                "update_interval": general_config.get("update_interval", 60),
                "min_confidence": trading_config.get("min_confidence", 0.65),
                "max_daily_loss": trading_config.get("max_daily_loss", 0.05),
                "paper_trading": general_config.get("paper_trading", True),
                "enable_learning": learning_config.get("enable_learning", False),
                "learning_config": learning_config,
                "mt5": mt5_config,
                "config": self.config,
            }

            self.trading_engine = TradingEngine(
                knowledge_base=self.knowledge_base,
                account_balance=None,  # will use MT5 balance if available
                config=engine_config,
            )

            actual_balance = self.trading_engine.trading_system.account_balance
            logger.info(
                f"✅ Trading engine initialized with REAL balance: ${actual_balance:,.2f}"
            )

            # Optionally attach knowledge connector if knowledge base exists
            if self.knowledge_base:
                try:
                    from knowledge_connector import KnowledgeConnector

                    self.trading_engine.knowledge_connector = KnowledgeConnector()
                    logger.info("✅ Knowledge connector attached to trading engine")
                except Exception as e:
                    logger.warning(f"Knowledge connector failed: {e}")

            return True
        except Exception as e:
            logger.error(f"Trading engine initialization failed: {e}")
            traceback.print_exc()
            return False

    def setup_signal_handlers(self):
        """Signal handlers for graceful shutdown."""

        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, shutting down gracefully...")
            self.running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        logger.info("Signal handlers configured")

    # ==================== CYCLE METHODS ====================

    def process_cycle(self):
        """One trading cycle – delegates everything to TradingEngine."""
        try:
            # 1. Update existing positions (check SL/TP, trailing stops)
            closed = self.trading_engine.update_positions()
            self.trading_engine.manage_trailing_stops()

            # Log any closed positions
            if closed:
                for pos in closed:
                    outcome = "WIN" if pos.get("pnl", 0) > 0 else "LOSS"
                    logger.info(
                        f"  Closed: {pos.get('type', 'UNKNOWN')} {pos.get('symbol', '')} "
                        f"| PnL: ${pos.get('pnl', 0):.2f} | {outcome}"
                    )

            # 2. Get fresh market analysis and decision
            analysis = self.trading_engine.analyze_market()
            if not analysis:
                logger.warning("No market analysis available")
                return

            decision = analysis.get("decision", {})
            direction = decision.get("direction", 0)
            confidence = decision.get("confidence", 0.0)

            # 3. Log the decision
            dir_str = "BUY" if direction > 0 else "SELL" if direction < 0 else "HOLD"
            logger.info(
                f"Decision: {dir_str} (confidence: {confidence:.1%}) - {decision.get('reason', '')}"
            )

            # 4. Execute if not HOLD
            if direction != 0:
                trade_result = self.trading_engine.execute_trade(analysis)
                if trade_result.get("status") == "success":
                    self.total_trades += 1
                    logger.info(f"Trade executed: {trade_result.get('message')}")
                else:
                    logger.info(
                        f"Trade skipped: {trade_result.get('message', 'Unknown reason')}"
                    )

            # 5. Periodic performance logging
            if self.cycle_count % 5 == 0:
                self.log_performance_update()

        except Exception as e:
            logger.error(f"Error in process_cycle: {e}")
            traceback.print_exc()

    def process_learning_cycle(self):
        """Learning cycle – uses the same engine logic; additional insights logged."""
        self.process_cycle()  # core trading is identical
        # Optionally fetch learning insights from the engine every few cycles
        if self.cycle_count % 10 == 0 and hasattr(
            self.trading_engine.trading_system, "get_learning_insights"
        ):
            insights = self.trading_engine.trading_system.get_learning_insights()
            logger.info(f"Learning insights: {insights}")

    # ==================== RUN & SHUTDOWN ====================

    def run(self):
        """Main trading loop."""
        logger.info("=" * 70)
        logger.info("AI TRADING SYSTEM v4.1 - STARTING")
        logger.info("=" * 70)

        # Setup knowledge base if enabled
        if self.config.get("general", {}).get("enable_knowledge", True):
            if not self.setup_knowledge_base():
                logger.warning("Knowledge base setup failed, continuing without it")

        # Initialize trading engine
        if not self.initialize_trading_engine():
            logger.error("Failed to initialize trading engine")
            return

        self.setup_signal_handlers()

        self.running = True
        self.start_time = datetime.now()
        update_interval = self.config.get("general", {}).get("update_interval", 60)

        logger.info("\n" + "=" * 70)
        logger.info("STARTING TRADING OPERATIONS")
        logger.info(f"Update interval: {update_interval} seconds")
        logger.info(f"Primary symbol: {self.current_symbol}")
        logger.info(
            f"Paper trading: {self.config.get('general', {}).get('paper_trading', True)}"
        )
        logger.info(
            f"Learning mode: {'ENABLED' if self.learning_enabled else 'DISABLED'}"
        )
        logger.info("=" * 70 + "\n")

        try:
            while self.running:
                self.cycle_count += 1
                cycle_start = time.time()

                if self.learning_enabled:
                    self.process_learning_cycle()
                else:
                    self.process_cycle()

                # Sleep until next cycle
                cycle_time = time.time() - cycle_start
                sleep_time = max(1, update_interval - cycle_time)

                if self.check_max_runtime():
                    logger.info("Maximum runtime reached, shutting down")
                    break

                if sleep_time > 0:
                    logger.info(
                        f"Cycle {self.cycle_count} completed in {cycle_time:.1f}s, "
                        f"next in {sleep_time:.1f}s"
                    )
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        except Exception as e:
            logger.error(f"Unexpected error in main loop: {e}")
            traceback.print_exc()
        finally:
            self.shutdown()

    def check_max_runtime(self) -> bool:
        """Check if maximum runtime has been reached."""
        max_hours = self.config.get("general", {}).get("max_runtime_hours", 24)
        if max_hours <= 0:
            return False
        runtime_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        return runtime_hours >= max_hours

    def log_performance_update(self):
        """Log performance report from trading engine."""
        try:
            report = self.trading_engine.get_performance_report()
            logger.info("\n" + "-" * 70)
            logger.info("PERFORMANCE UPDATE")
            logger.info("-" * 70)
            logger.info(f"Total Trades: {report.get('total_trades', 0)}")
            logger.info(f"Win Rate: {report.get('win_rate', 0):.1%}")
            logger.info(f"Total PnL: ${report.get('total_pnl', 0):,.2f}")
            logger.info(f"Daily PnL: ${report.get('daily_pnl', 0):,.2f}")
            logger.info(f"Active Positions: {report.get('active_positions', 0)}")
            if "account_balance" in report:
                logger.info(f"Account Balance: ${report['account_balance']:,.2f}")

            # 🔥 NEW: Log pattern performance if learner exists
            if (
                hasattr(self.trading_engine, "trading_system")
                and hasattr(self.trading_engine.trading_system, "knowledge_learner")
                and self.trading_engine.trading_system.knowledge_learner
            ):
                self.trading_engine.trading_system.knowledge_learner.log_pattern_performance()

            # Save to performance log if enabled
            if self.config.get("monitoring", {}).get("save_performance_logs", True):
                self.save_performance_log(report)
        except Exception as e:
            logger.error(f"Error logging performance: {e}")

    def save_performance_log(self, report: dict):
        """Save performance log to JSON file – with datetime and Infinity conversion."""
        try:
            log_file = "performance_log.json"

            def json_serializable(obj):
                if isinstance(obj, datetime):
                    return obj.isoformat()
                if isinstance(obj, np.integer):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                # Handle infinite and NaN floats
                if isinstance(obj, float):
                    if math.isinf(obj) or math.isnan(obj):
                        return None  # becomes null in JSON
                # Add other custom types as needed
                raise TypeError(f"Type {type(obj)} not serializable")

            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "cycle": self.cycle_count,
                "runtime_hours": (datetime.now() - self.start_time).total_seconds()
                / 3600,
                **report,
            }

            # Read existing logs
            logs = []
            if os.path.exists(log_file):
                try:
                    with open(log_file, "r") as f:
                        logs = json.load(f)
                except (json.JSONDecodeError, IOError):
                    logs = []

            logs.append(log_entry)
            if len(logs) > 1000:
                logs = logs[-1000:]

            with open(log_file, "w") as f:
                json.dump(logs, f, indent=2, default=json_serializable)

        except Exception as e:
            logger.error(f"Error saving performance log: {e}")

    def shutdown(self):
        """Graceful shutdown – close trades and disconnect."""
        logger.info("\n" + "=" * 70)
        logger.info("SYSTEM SHUTDOWN INITIATED")
        logger.info("=" * 70)

        if self.trading_engine:
            open_positions = len(self.trading_engine.active_positions)
            if open_positions > 0:
                logger.info(f"Closing {open_positions} open positions...")
                # The engine will handle closing via its own shutdown if needed
                self.trading_engine.shutdown()  # assume TradingEngine has a shutdown method

        # Generate final report
        if self.trading_engine:
            final_report = self.trading_engine.get_performance_report()
            logger.info("\nFINAL PERFORMANCE REPORT:")
            logger.info("-" * 40)
            logger.info(f"Total Cycles: {self.cycle_count}")
            logger.info(f"Total Trades: {self.total_trades}")
            logger.info(f"Final Win Rate: {final_report.get('win_rate', 0):.1%}")
            logger.info(f"Total PnL: ${final_report.get('total_pnl', 0):,.2f}")
            logger.info(
                f"Runtime: {(datetime.now() - self.start_time).total_seconds() / 3600:.1f} hours"
            )

        logger.info("\nSystem shutdown complete")
        logger.info("=" * 70)


def main():
    """Main entry point – normal mode."""
    bot = TradingBot()
    bot.run()


def main_learning_mode():
    """Learning mode – just runs the bot with learning enabled (config already handles it)."""
    bot = TradingBot()
    bot.run()


if __name__ == "__main__":
    # Check command line for learning mode flag
    if len(sys.argv) > 1 and sys.argv[1] == "--learning":
        print("Learning mode selected")
        main_learning_mode()
    else:
        main()
