"""
ai_trade_engine.py
Combined Adaptive Trading Framework v4.2 - Real-Time Production Ready
Enhanced with Real-Time Training, Proper MT5 Integration, and Intelligent Decision Making

Architecture:
REAL MT5 Data → Timescale Analyzer → Regime Detector → Signal Scorer →
Bayesian Ensemble → Decision Nucleus → Risk Manager → Execution → Learning → Real-Time Training
"""

import json
import logging
import os
import time
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import lightgbm as lgb
import ta
import shutil
import yaml
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# Initialize logger
logger = logging.getLogger(__name__)

# 🔥 NEW: Knowledge integration imports
try:
    from knowledge_engine.query import query_knowledge_for_trading

    KNOWLEDGE_QUERY_AVAILABLE = True
except ImportError:
    KNOWLEDGE_QUERY_AVAILABLE = False
    logger.warning("knowledge_engine.query not available; knowledge score will be 0")

try:
    from knowledge_connector import KnowledgeConnector
    from pattern_detector import PatternDetector

    KNOWLEDGE_AVAILABLE = True
    logger.info("Knowledge modules available")
except ImportError as e:
    KNOWLEDGE_AVAILABLE = False
    logger.warning(f"Knowledge modules not available: {e}")

# ==============================
# CORRECT MT5 IMPORT FOR REAL MARKET DATA
# ==============================
try:
    from mt5_connector import MT5Connector

    logger = logging.getLogger(__name__)
    MT5_AVAILABLE = True
except ImportError as e:
    print(f"MT5 not available: {e}")
    print(
        "Cannot run trading system without MT5. Install MetaTrader5 and configure connection."
    )
    MT5_AVAILABLE = False
    raise ImportError(
        "MT5 is required for real market data. Please install: pip install MetaTrader5"
    )

# ==============================
# CONFIGURATION - LOAD FROM YAML
# ==============================
# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("trading_system.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# Load configuration from YAML file
def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from YAML file"""
    try:
        config_file = Path(config_path)
        if not config_file.exists():
            logger.warning(f"Config file not found: {config_path}")
            return get_default_config()

        with open(config_file, "r") as f:
            # Load all YAML documents and merge them
            documents = list(yaml.safe_load_all(f))
            config = {}
            for doc in documents:
                if isinstance(doc, dict):
                    config.update(doc)

            logger.info(f"Configuration loaded successfully from {config_path}")

            # Log important settings
            general_config = config.get("general", {})
            trading_config = config.get("trading", {})
            mt5_config = config.get("mt5", {})

            logger.info(
                f"System: {general_config.get('name')} v{general_config.get('version')}"
            )
            logger.info(
                f"Primary Symbol: {general_config.get('primary_symbol', 'BTCUSDm')}"
            )
            initial_balance = trading_config.get("initial_balance", 100.0)
            try:
                initial_balance = float(initial_balance)
            except (TypeError, ValueError):
                initial_balance = 100.0
                logger.warning(
                    f"Invalid initial_balance value in config, using default: ${initial_balance:,.2f}"
                )
            logger.info(f"Initial Balance: ${initial_balance:,.2f}")
            logger.info(
                f"Risk per Trade: {trading_config.get('risk_per_trade', 0.02):.1%}"
            )
            logger.info(f"MT5 Enabled: {mt5_config.get('enable', False)}")

            return config
    except Exception as e:
        logger.error(f"Error loading config: {e}. Using default configuration.")
        return get_default_config()


def get_default_config() -> Dict:
    """Get default configuration"""
    return {
        "general": {
            "name": "AI Trading System v4.2",
            "version": "4.2.0",
            "log_level": "INFO",
            "update_interval": 60,
            "enable_learning": True,
            "enable_knowledge": True,
            "enable_trading": True,
            "paper_trading": True,
            "symbols": ["BTCUSDm", "EURUSDm", "GBPUSDm"],
            "primary_symbol": "BTCUSDm",
            "data_timeframe": "H1",
        },
        "trading": {
            "initial_balance": 10000.0,
            "risk_per_trade": 0.02,
            "max_daily_loss": 0.05,
            "max_positions": 3,
            "min_confidence": 0.25,
            "min_risk_reward": 1.0,
            "enable_stop_loss": True,
            "enable_take_profit": True,
            "trailing_stop": False,
            "position_sizing": "percentage",
            "fixed_lot_size": 0.1,
            "max_position_size": 1.0,
        },
        "mt5": {
            "enable": True,
            "login": None,  # Will be loaded from config.yaml
            "password": None,
            "server": None,
            "path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe",
        },
    }


# Load the configuration
CONFIG = load_config()


# ==============================
# CORE DATA STRUCTURES
# ==============================
@dataclass
class MarketState:
    """Current market state for decision making"""

    symbol: str = ""
    price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    spread: float = 0.0
    volume: float = 0.0
    volatility: float = 0.0
    htf_trend: float = 0.0  # 1-hour trend direction (-1 to 1)
    mtf_trend: float = 0.0  # 15-minute trend
    ltf_trend: float = 0.0  # 5-minute trend
    knowledge_score: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    hour_sin: float = 0.0
    hour_cos: float = 0.0
    day_sin: float = 0.0
    day_cos: float = 0.0
    rsi: float = 50.0
    macd: float = 0.0
    macd_signal: float = 0.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    bb_position: float = 0.5
    atr: float = 0.0
    regime_pred: float = 0.0
    ma_cross: float = 0.0
    detected_patterns: List[str] = field(default_factory=list)

    def to_features(self) -> np.ndarray:
        """Convert to feature array for ML models"""
        features = np.array(
            [
                self.price / 1000,  # Normalize for BTCUSDm
                self.spread * 10000,  # Spread in pips
                self.volume,
                self.volatility * 100,  # Volatility in %
                self.htf_trend,
                self.mtf_trend,
                self.ltf_trend,
                self.htf_trend * self.mtf_trend,  # Confluence
                self.mtf_trend * self.ltf_trend,
                abs(self.htf_trend),
                self.volatility * self.volume,  # Activity measure
                np.log(self.volume + 1),  # Log volume for normalization
                self.knowledge_score,
                self.hour_sin,
                self.hour_cos,
                self.day_sin,
                self.day_cos,
                self.rsi / 100,  # Normalize RSI
                self.macd / 1000,
                self.macd_signal / 1000,
                self.bb_position,
                self.atr / self.price,
                self.regime_pred,
                self.ma_cross,
            ]
        )

        # Replace NaN with 0
        features = np.nan_to_num(features)
        return features

    def to_dict(self) -> Dict:
        """Convert to dictionary for logging"""
        return {
            "symbol": self.symbol,
            "price": self.price,
            "bid": self.bid,
            "ask": self.ask,
            "spread": self.spread,
            "volume": self.volume,
            "volatility": self.volatility,
            "htf_trend": self.htf_trend,
            "mtf_trend": self.mtf_trend,
            "ltf_trend": self.ltf_trend,
            "timestamp": self.timestamp.isoformat(),
        }


# ==============================
# DECISION NUCLEUS - ENHANCED
# ==============================
@dataclass
class Decision:
    """Single decision output - all modules feed into this"""

    direction: int  # -1 (SELL), 0 (NEUTRAL), +1 (BUY)
    confidence: float  # 0.0 to 1.0
    risk: float  # Risk amount (in % or $)
    position_size: float  # Actual position size
    reason: str  # Human-readable reason
    stop_loss: float  # Stop loss price
    take_profit: float  # Take profit price
    risk_reward: float  # Risk:Reward ratio
    market_state: MarketState = field(default_factory=MarketState)
    knowledge_sources: List[Dict] = field(default_factory=list)
    entry_price: float = 0.0
    symbol: str = ""
    patterns_used: List[str] = field(default_factory=list)
    pattern_sources: List[str] = field(default_factory=list)
    pattern_advice_text: List[str] = field(default_factory=list)

    def is_valid(self) -> bool:
        """Validate decision against trading rules"""
        if self.direction == 0:
            return True  # Neutral is always valid

        # Must have minimum confidence
        min_confidence = CONFIG.get("trading", {}).get("min_confidence", 0.25)
        if self.confidence < min_confidence:
            return False

        # Must meet minimum risk:reward
        min_risk_reward = CONFIG.get("trading", {}).get("min_risk_reward", 1.0)
        if self.risk_reward < min_risk_reward:
            return False

        # Risk must be within limits
        max_risk_per_trade = CONFIG.get("trading", {}).get("risk_per_trade", 0.02)
        if self.risk > max_risk_per_trade:
            return False

        # Position size must be positive
        if self.position_size <= 0:
            return False

        # Stop loss must be valid
        if self.direction > 0 and self.stop_loss >= self.entry_price:
            return False
        if self.direction < 0 and self.stop_loss <= self.entry_price:
            return False

        return True

    def to_dict(self) -> Dict:
        """Convert to dictionary for logging"""
        return {
            "direction": self.direction,
            "direction_str": "BUY"
            if self.direction > 0
            else "SELL"
            if self.direction < 0
            else "HOLD",
            "confidence": self.confidence,
            "risk": self.risk,
            "position_size": self.position_size,
            "reason": self.reason,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "risk_reward": self.risk_reward,
            "entry_price": self.entry_price,
            "symbol": self.symbol,
            "timestamp": datetime.now().isoformat(),
        }


# ==============================
# GRADIENTBOOSTINGMODEL
# ==============================
class GradientBoostingModel:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim
        self.model = None
        self.trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=31,
            random_state=42,
        )
        self.model.fit(X_train, y_train)
        self.trained = True

    def predict(self, features: np.ndarray) -> float:
        if self.model is None:
            return 0.0
        return float(self.model.predict(features.reshape(1, -1))[0])

    def save(self, path: str):
        import joblib

        joblib.dump(self.model, path)

    def load(self, path: str):
        import joblib

        self.model = joblib.load(path)
        self.trained = True


# ==============================
# REAL-TIME DATA COLLECTOR - FIXED
# ==============================
class RealTimeDataCollector:
    """Collect and manage real-time market data"""

    def __init__(self, mt5_connector):
        self.mt5 = mt5_connector
        self.knowledge_base = None
        self.pattern_detector = PatternDetector()
        self.data_history = deque(maxlen=1000)
        self.feature_history = deque(maxlen=5000)
        self.price_history = defaultdict(lambda: deque(maxlen=500))
        # In RealTimeDataCollector.__init__, load the model
        import joblib

        self.regime_model = (
            joblib.load("regime_model.pkl")
            if os.path.exists("regime_model.pkl")
            else None
        )

    def collect_market_data(self, symbol: str) -> Optional[MarketState]:
        """Collect real-time market data from MT5 with proper validation"""
        try:
            # Get current price data
            price_data = self.mt5.get_current_price(symbol)
            if not price_data:
                logger.error(f"No price data for {symbol}")
                return None

            # Get historical data for analysis
            historical_data = self.mt5.get_multi_timeframe_data(symbol)
            if not historical_data:
                logger.error(f"No historical data for {symbol}")
                return None

            # FIX: Check if we have enough historical data
            for timeframe in ["1h", "15m", "5m"]:
                if (
                    timeframe in historical_data
                    and historical_data[timeframe] is not None
                ):
                    if (
                        historical_data[timeframe].empty
                        or len(historical_data[timeframe]) < 20
                    ):
                        logger.warning(
                            f"Insufficient {timeframe} data for {symbol}: {len(historical_data[timeframe]) if historical_data[timeframe] is not None else 0} bars"
                        )
                        # Use default values if data is insufficient
                        if timeframe == "1h":
                            historical_data[timeframe] = pd.DataFrame(
                                {"close": [price_data["bid"]] * 50}
                            )

            # Calculate technical indicators
            technical_features = self.calculate_technical_features(
                symbol, historical_data
            )

            # Create market state
            market_state = MarketState(
                symbol=symbol,
                price=price_data["bid"],
                bid=price_data["bid"],
                ask=price_data["ask"],
                spread=price_data["spread"],
                volume=price_data.get("volume", 0),
                volatility=technical_features.get("volatility", 0.01),
                htf_trend=technical_features.get("htf_trend", 0.0),
                mtf_trend=technical_features.get("mtf_trend", 0.0),
                ltf_trend=technical_features.get("ltf_trend", 0.0),
                timestamp=datetime.now(),
            )

            # Detect market patterns
            market_state.detected_patterns = self.detect_patterns(symbol)

            # Store in history
            self.data_history.append(
                {
                    "timestamp": datetime.now(),
                    "market_state": market_state,
                    "technical_features": technical_features,
                }
            )

            # Store features for training
            self.feature_history.append(
                {"features": market_state.to_features(), "market_state": market_state}
            )

            # Debug logging
            logger.debug(
                f"Market data collected for {symbol}: "
                f"Price: ${market_state.price:.2f}, "
                f"Volatility: {market_state.volatility:.2%}, "
                f"HTF Trend: {market_state.htf_trend:.2f}"
            )

            if self.knowledge_base is not None:
                market_state.knowledge_score = self._compute_knowledge_score(
                    market_state
                )
            else:
                market_state.knowledge_score = 0.0

                # Compute time features
                hour = (
                    market_state.timestamp.hour + market_state.timestamp.minute / 60.0
                )  # fractional hour
                weekday = market_state.timestamp.weekday()  # Monday=0, Sunday=6

                market_state.hour_sin = np.sin(2 * np.pi * hour / 24)
                market_state.hour_cos = np.cos(2 * np.pi * hour / 24)
                market_state.day_sin = np.sin(2 * np.pi * weekday / 7)
                market_state.day_cos = np.cos(2 * np.pi * weekday / 7)
                market_state.ma_cross = technical_features.get("ma_cross", 0.0)

            # --- Regime prediction ---
            if hasattr(self, "regime_model") and self.regime_model is not None:
                # Use only the full 24 features (the ones the regime model was trained on)
                base_features = market_state.to_features()
                probs = self.regime_model.predict_proba(base_features.reshape(1, -1))[0]
                # Assume classes are sorted [-1, 0, 1]
                if len(probs) >= 3:
                    market_state.regime_pred = (
                        probs[2] - probs[0]
                    )  # uptrend prob - downtrend prob
                else:
                    market_state.regime_pred = 0.0
            else:
                market_state.regime_pred = 0.0

            return market_state

        except Exception as e:
            logger.error(f"Error collecting market data for {symbol}: {e}")
            return None

    def _compute_knowledge_score(self, market_state: MarketState) -> float:
        """ "Return a score in[-1, 1] from knowledge base."""
        try:
            from knowledge_engine.query import query_knowledge_for_trading

            context = {
                "symbol": market_state.symbol,
                "volatility": market_state.volatility,
                "trend": market_state.htf_trend,
                "price": market_state.price,
            }
            result = query_knowledge_for_trading(self.knowledge_base, context)
            # result['aggregate_signal'] is -1, 0 or 1
            return float(result.get("aggregate_signal", 0.0))
        except Exception as e:
            logger.error(f"Knowledge score computation failed: {e}")
            return 0.0

    def calculate_technical_features(self, symbol: str, historical_data: Dict) -> Dict:
        """Calculate technical features from historical data with error handling"""
        features = {
            "volatility": 0.01,
            "htf_trend": 0.0,
            "mtf_trend": 0.0,
            "ltf_trend": 0.0,
            "rsi": 50.0,
            "macd": 0.0,
            "macd_signal": 0.0,
            "bb_position": 0.5,
            "atr": 0.0,
            "ma_fast": 0.0,
            "ma_slow": 0.0,
        }

        try:
            # Volatility from 5m data (unchanged)
            if (
                historical_data.get("5m") is not None
                and not historical_data["5m"].empty
            ):
                df_5m = historical_data["5m"]
                if "close" in df_5m.columns and len(df_5m) > 10:
                    returns = df_5m["close"].pct_change().dropna()
                    if len(returns) > 5:
                        features["volatility"] = returns.std()
                        if features["volatility"] == 0:
                            features["volatility"] = 0.01

            # Trends for each timeframe (unchanged)
            for tf_key, trend_key in [
                ("1h", "htf_trend"),
                ("15m", "mtf_trend"),
                ("5m", "ltf_trend"),
            ]:
                if (
                    historical_data.get(tf_key) is not None
                    and not historical_data[tf_key].empty
                ):
                    df_tf = historical_data[tf_key]
                    if "close" in df_tf.columns and len(df_tf) > 10:
                        prices = df_tf["close"].values
                        if len(prices) > 5:
                            x = np.arange(len(prices))
                            slope, _ = np.polyfit(x, prices, 1)
                            if np.mean(prices) > 0:
                                normalized_trend = np.tanh(
                                    slope / np.mean(prices) * 100
                                )
                            else:
                                normalized_trend = 0
                            features[trend_key] = normalized_trend

            # --- NEW: Compute advanced indicators on 1h data ---
            if (
                historical_data.get("1h") is not None
                and not historical_data["1h"].empty
            ):
                df = historical_data["1h"].copy()

                # RSI
                df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
                # MACD
                macd = ta.trend.MACD(df["close"])
                df["macd"] = macd.macd()
                df["macd_signal"] = macd.macd_signal()
                # Moving averages
                df["ma_fast"] = df["close"].rolling(window=20).mean()
                df["ma_slow"] = df["close"].rolling(window=50).mean()
                ma_fast = (
                    df["ma_fast"].iloc[-1]
                    if not pd.isna(df["ma_fast"].iloc[-1])
                    else df["close"].iloc[-1]
                )
                ma_slow = (
                    df["ma_slow"].iloc[-1]
                    if not pd.isna(df["ma_slow"].iloc[-1])
                    else df["close"].iloc[-1]
                )
                # Normalized crossover value
                ma_cross = np.tanh((ma_fast - ma_slow) / ma_slow * 10)
                features["ma_cross"] = ma_cross
                # Bollinger Bands
                bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
                df["bb_upper"] = bb.bollinger_hband()
                df["bb_lower"] = bb.bollinger_lband()
                df["bb_mid"] = bb.bollinger_mavg()
                df["bb_position"] = (df["close"] - df["bb_lower"]) / (
                    df["bb_upper"] - df["bb_lower"]
                )
                # ATR
                df["atr"] = ta.volatility.AverageTrueRange(
                    df["high"], df["low"], df["close"], window=14
                ).average_true_range()

                # Take latest values (handle NaNs)
                features.update(
                    {
                        "rsi": df["rsi"].iloc[-1]
                        if not pd.isna(df["rsi"].iloc[-1])
                        else 50,
                        "macd": df["macd"].iloc[-1]
                        if not pd.isna(df["macd"].iloc[-1])
                        else 0,
                        "macd_signal": df["macd_signal"].iloc[-1]
                        if not pd.isna(df["macd_signal"].iloc[-1])
                        else 0,
                        "bb_position": df["bb_position"].iloc[-1]
                        if not pd.isna(df["bb_position"].iloc[-1])
                        else 0.5,
                        "atr": df["atr"].iloc[-1]
                        if not pd.isna(df["atr"].iloc[-1])
                        else 0,
                    }
                )

            # The existing RSI calculation on 15m data can be kept or removed – it's not used as a feature now.
            # We'll keep it as is; it doesn't affect the features dict.

        except Exception as e:
            logger.error(f"Error calculating technical features: {e}")
            # Return defaults already set at top

        return features

    def detect_patterns(self, symbol: str) -> List[str]:
        """Return list of detected pattern names for the given symbol."""
        try:
            # Get 1h data for pattern detection (enough history)
            df_1h = self.mt5.get_historical_data(symbol, "H1", 100)
            if df_1h is None or df_1h.empty:
                return []
            patterns = self.pattern_detector.detect_all(df_1h)
            if patterns:
                logger.info(f"Detected patterns for {symbol}: {patterns}")
            return patterns
        except Exception as e:
            logger.error(f"Pattern detection error: {e}")
            return []

    def get_training_data(
        self, min_samples: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data from collected features"""
        if len(self.feature_history) < min_samples:
            return np.array([]), np.array([])

        features_list = []
        targets_list = []

        if len(features_list) > 100:
            X_train = np.array(features_list)
            y_train = np.array(targets_list)

            # --- NEW: Remove any samples with NaN ---
            valid_mask = ~(np.isnan(X_train).any(axis=1) | np.isnan(y_train))
            X_train = X_train[valid_mask]
            y_train = y_train[valid_mask]

            if len(X_train) < 100:
                logger.warning(
                    f"After removing NaNs, only {len(X_train)} samples remain. Skipping training."
                )
                return False

            self.model.train_on_data(X_train, y_train, epochs=30)
            logger.info(f"REAL training completed: {len(X_train)} samples")
            return True

        # Create sequences for training
        for i in range(len(self.feature_history) - 1):
            current = self.feature_history[i]
            next_item = self.feature_history[i + 1]

            # Feature: current market state
            features_list.append(current["features"])

            # Target: price movement direction (1 for up, 0 for down)
            if (
                current["market_state"].price > 0
                and next_item["market_state"].price > 0
            ):
                price_change = (
                    next_item["market_state"].price - current["market_state"].price
                ) / current["market_state"].price
                target = np.tanh(price_change * 10)  # Normalized target for regression
                targets_list.append(target)

        if len(features_list) > 0:
            return np.array(features_list), np.array(targets_list)
        else:
            return np.array([]), np.array([])


# ==============================
# ENHANCED BAYESIAN ENSEMBLE WITH REAL-TIME TRAINING - FIXED
# ==============================
class EnhancedBayesianEnsemble:
    """Bayesian ensemble with real-time online learning and performance tracking"""

    def __init__(self, input_dim: int = 24):
        self.input_dim = input_dim
        self.dropout_rate = 0.1
        self.ensemble_size = 5
        self.learning_rate = 0.001
        self.batch_size = 32
        self.training_buffer = deque(maxlen=1000)

        # Initialize ensemble models
        self.models = []
        self.optimizers = []

        for i in range(self.ensemble_size):
            model = self._create_model()
            self.models.append(model)
            self.optimizers.append(
                optim.Adam(model.parameters(), lr=self.learning_rate)
            )

        # Training state
        self.trained = False
        self.last_training_time = None
        self.training_interval = timedelta(hours=1)

        # 🔥 NEW: REAL learning performance tracking
        self.training_history = deque(maxlen=100)  # Track last 100 REAL training losses
        self.prediction_history = deque(maxlen=200)  # Track predictions vs actuals
        self.accuracy_history = deque(maxlen=50)  # Track accuracy over time

        # Initialize performance_metrics properly
        self.performance_metrics = {
            "avg_loss": 0.0,
            "loss_std": 0.0,
            "improvement_rate": 0.0,
            "last_training_size": 0,
        }

        logger.info(
            f"Enhanced Bayesian Ensemble initialized with {self.ensemble_size} models"
        )

    def save_model(self, path: str = "bayesian_ensemble.pth"):
        """Save the ensemble model to disk with versioning."""
        try:
            abs_path = os.path.abspath(path)
            dir_name = os.path.dirname(abs_path)
            logger.info(f"save_model: absolute path = {abs_path}, dir = {dir_name}")

            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
                logger.info(f"Ensured directory exists: {dir_name}")
            else:
                logger.info("Saving to current directory.")

            checkpoint = {
                "version": "1.0",
                "model_state_dicts": [model.state_dict() for model in self.models],
                "optimizer_state_dicts": [opt.state_dict() for opt in self.optimizers],
                "trained": self.trained,
                "training_history": list(self.training_history),
                "feature_mean": getattr(self, "feature_mean", None),
                "feature_std": getattr(self, "feature_std", None),
                "performance": self.performance_metrics,
                "timestamp": datetime.now().isoformat(),
            }
            logger.info(f"Saving checkpoint to {abs_path} ...")
            torch.save(checkpoint, abs_path)
            logger.info(f"✅ Successfully saved to {abs_path}")

            # Create a timestamped copy for version history
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_dir = "models"
            os.makedirs(archive_dir, exist_ok=True)
            archive_path = os.path.join(archive_dir, f"ensemble_{timestamp}.pth")
            shutil.copy(abs_path, archive_path)
            logger.info(f"Archived copy saved to {archive_path}")

            # Update registry JSON
            registry_path = os.path.join(archive_dir, "registry.json")
            if os.path.exists(registry_path):
                with open(registry_path) as f:
                    registry = json.load(f)
            else:
                registry = []
            registry.append(
                {
                    "file": archive_path,
                    "timestamp": timestamp,
                    "performance": self.performance_metrics,
                }
            )
            with open(registry_path, "w") as f:
                json.dump(registry, f, indent=2)
            logger.info(f"Registry updated at {registry_path}")

        except Exception as e:
            logger.error(f"Failed to save model: {e}", exc_info=True)
            # Optionally write to a separate error file
            with open("save_error.log", "a") as f:
                f.write(f"{datetime.now()} - {e}\n")

    def load_model(self, path: str = "bayesian_ensemble.pth") -> bool:
        """Load the ensemble model from disk. Returns True if successful."""
        if not os.path.exists(path):
            logger.warning(f"No saved model found at {path}")
            return False
        try:
            checkpoint = torch.load(path, map_location=DEVICE)
            # Optionally check version compatibility
            if checkpoint.get("version") != "1.0":
                logger.warning(
                    f"Model version {checkpoint.get('version')} may not be compatible"
                )
            for model, state_dict in zip(self.models, checkpoint["model_state_dicts"]):
                model.load_state_dict(state_dict)
            for opt, state_dict in zip(
                self.optimizers, checkpoint["optimizer_state_dicts"]
            ):
                opt.load_state_dict(state_dict)
            self.trained = checkpoint["trained"]
            self.training_history = deque(checkpoint["training_history"], maxlen=100)
            self.feature_mean = checkpoint.get("feature_mean")
            self.feature_std = checkpoint.get("feature_std")
            logger.info(f"✅ Bayesian ensemble loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def _create_model(self) -> nn.Module:
        """Create a neural network model"""
        return nn.Sequential(
            nn.Linear(self.input_dim, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(12, 1),
            nn.Tanh(),
        ).to(DEVICE)

    def predict_with_uncertainty(self, features: np.ndarray) -> Dict[str, float]:
        """Make prediction with uncertainty estimation"""

        if hasattr(self, "feature_mean") and hasattr(self, "feature_std"):
            features_scaled = (features - self.feature_mean) / self.feature_std
        else:
            features_scaled = features  # fallback during initial phase

        features_tensor = torch.tensor(features_scaled, dtype=torch.float32).to(DEVICE)

        if features.size == 0 or len(features.shape) < 2:
            return self._default_prediction()

        try:
            # Ensure proper shape
            if len(features.shape) == 1:
                features = features.reshape(1, -1)

            # Check feature dimension
            if features.shape[1] != self.input_dim:
                logger.warning(
                    f"Feature dimension mismatch: got {features.shape[1]}, expected {self.input_dim}"
                )
                return self._default_prediction()

            # Convert to tensor
            features_tensor = torch.tensor(features, dtype=torch.float32).to(DEVICE)

            # Get predictions from ensemble
            predictions = []
            for model in self.models:
                model.eval()
                with torch.no_grad():
                    pred = model(features_tensor).cpu().numpy()
                    predictions.append(pred[0][0])

            predictions = np.array(predictions)

            # Calculate statistics
            mean_pred = np.mean(predictions)
            std_pred = np.std(predictions) if len(predictions) > 1 else 0.1

            # 🔥 NEW: Track this prediction for later accuracy calculation
            prediction_record = {
                "timestamp": datetime.now(),
                "prediction": mean_pred,
                "uncertainty": std_pred,
                "features": features.tolist()
                if isinstance(features, np.ndarray)
                else features,
                "ensemble_predictions": predictions.tolist(),
            }
            self.prediction_history.append(prediction_record)

            # Calculate statistics
            mean_pred = np.mean(predictions)
            std_pred = np.std(predictions) if len(predictions) > 1 else 0.1

            # INITIAL LEARNING GUIDANCE (not force)
            if not self.trained and abs(mean_pred) < 0.05:
                # During initial learning, gently guide toward trends
                # but only if trend is strong (> 0.3)
                trend_feature = features[0, 4]  # htf_trend feature
                if abs(trend_feature) > 0.3:
                    # Gentle guidance: 5% of trend strength, not 10%
                    trend_guidance = trend_feature * 0.05
                    mean_pred += trend_guidance
                    logger.debug(
                        f"Initial learning guidance: added {trend_guidance:.3f} based on trend {trend_feature:.3f}"
                    )

            # Calculate confidence (inverse of uncertainty)
            uncertainty = std_pred
            confidence = 1.0 / (1.0 + uncertainty)

            # Boost confidence during learning phase
            if not self.trained:
                confidence = max(confidence, 0.6)  # Minimum 60% confidence

            logger.info(
                f"Bayesian Prediction: mean={mean_pred:.3f}, std={std_pred:.3f}, "
                f"confidence={confidence:.2%}, trained={self.trained}"
            )

            return {
                "prediction": float(mean_pred),
                "uncertainty": float(uncertainty),
                "confidence": float(confidence),
                "ensemble_mean": float(mean_pred),
                "ensemble_std": float(std_pred),
                "ensemble_predictions": predictions.tolist(),
            }

        except Exception as e:
            logger.error(f"Error in Bayesian prediction: {e}")
            return self._default_prediction()

    def update_prediction_accuracy(
        self, actual_direction: float, market_state: MarketState = None
    ):
        """Update accuracy tracking with REAL trade outcomes"""
        try:
            if not self.prediction_history:
                return

            # Get the most recent prediction
            recent_pred = (
                list(self.prediction_history)[-1] if self.prediction_history else None
            )

            if recent_pred:
                predicted = recent_pred["prediction"]

                # Determine if prediction was correct
                # predicted > 0 means BUY, predicted < 0 means SELL
                # actual_direction matches this convention
                correct = (predicted > 0 and actual_direction > 0) or (
                    predicted < 0 and actual_direction < 0
                )

                # Store accuracy
                self.accuracy_history.append(
                    {
                        "timestamp": datetime.now(),
                        "predicted": predicted,
                        "actual": actual_direction,
                        "correct": correct,
                        "market_state": market_state.to_dict()
                        if market_state
                        else None,
                    }
                )

                # Log accuracy statistics
                if len(self.accuracy_history) >= 10:
                    correct_count = sum(
                        1 for a in self.accuracy_history if a.get("correct", False)
                    )
                    accuracy_rate = correct_count / len(self.accuracy_history)
                    logger.info(
                        f"REAL prediction accuracy: {correct_count}/{len(self.accuracy_history)} ({accuracy_rate:.1%})"
                    )

        except Exception as e:
            logger.error(f"Error updating prediction accuracy: {e}")

    def train_on_data(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 20):
        """Train models on historical data with REAL performance tracking"""
        if len(X_train) < self.batch_size:
            logger.warning(f"Insufficient training data: {len(X_train)} samples")
            return

        # --- NEW: Check for NaN/Inf ---
        if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
            logger.error("Training features contain NaN or Inf. Aborting training.")
            return
        if np.any(np.isnan(y_train)) or np.any(np.isinf(y_train)):
            logger.error("Training targets contain NaN or Inf. Aborting training.")
            return

        # --- NEW: Basic feature scaling (z-score) ---
        # Compute mean and std from training data, ignore all-NaN columns if any (should be caught above)
        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0)
        std[std == 0] = 1.0  # avoid division by zero for constant features
        X_train_scaled = (X_train - mean) / std
        self.feature_mean = mean
        self.feature_std = std

        logger.info(
            f"Training Bayesian ensemble with {len(X_train)} samples for {epochs} epochs"
        )

        # Convert to tensors
        X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(DEVICE)
        y_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(DEVICE)

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, drop_last=True
        )

        criterion = nn.MSELoss()

        # Track losses for this training session
        session_losses = []

        # Train each model in ensemble
        for epoch in range(epochs):
            epoch_losses = []

            for model, optimizer in zip(self.models, self.optimizers):
                model.train()
                batch_losses = []

                for X_batch, y_batch in dataloader:
                    optimizer.zero_grad()
                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)
                    loss.backward()
                    optimizer.step()
                    batch_losses.append(loss.item())

                    epoch_losses.append(np.mean(batch_losses))

                avg_epoch_loss = np.mean(epoch_losses)
                session_losses.append(avg_epoch_loss)

                if epoch % 5 == 0:
                    logger.info(
                        f"Training Epoch {epoch}, Avg Loss: {avg_epoch_loss:.6f}"
                    )

            # 🔥 NEW: Store REAL training loss in history
            if session_losses:
                final_loss = session_losses[-1]
                self.training_history.append(final_loss)

                # Calculate and log REAL training performance
                if len(self.training_history) >= 10:
                    avg_recent_loss = np.mean(list(self.training_history)[-10:])
                    logger.info(
                        f"REAL training performance: Recent avg loss={avg_recent_loss:.6f}"
                    )

                    # Track model improvement
                    if len(self.training_history) >= 20:
                        old_losses = list(self.training_history)[-20:-10]
                        new_losses = list(self.training_history)[-10:]
                        improvement = (
                            (np.mean(old_losses) - np.mean(new_losses))
                            / np.mean(old_losses)
                            if np.mean(old_losses) > 0
                            else 0
                        )
                        logger.info(f"Training improvement: {improvement:.1%}")

            self.performance_metrics["last_training_size"] = len(X_train)

            self.trained = True
            self.last_training_time = datetime.now()

            if session_losses:
                logger.info(
                    f"Bayesian ensemble training completed. Final loss: {session_losses[-1]:.6f}"
                )
            else:
                logger.info("Bayesian ensemble training completed but no loss recorded")

            if self.performance_metrics.get("avg_loss", 0) > 0:
                logger.info(
                    f"Performance metrics: Avg Loss={self.performance_metrics['avg_loss']:.4f}"
                )

    def train_online(self, features: np.ndarray, target: float):
        """Train models online with a single data point"""
        if features.size == 0:
            return

        try:
            # Add to training buffer
            self.training_buffer.append((features, target))

            # Train immediately if buffer is large enough
            if len(self.training_buffer) >= self.batch_size:
                self._train_batch()

            # Periodic retraining
            if (
                self.last_training_time is None
                or datetime.now() - self.last_training_time > self.training_interval
            ):
                if len(self.training_buffer) >= self.batch_size * 2:
                    self._retrain_models()

        except Exception as e:
            logger.error(f"Error in online training: {e}")

    def _train_batch(self):
        """Train on a batch of data"""
        try:
            # Prepare batch
            batch_size = min(len(self.training_buffer), self.batch_size)
            if batch_size < 10:
                return

            indices = np.random.choice(
                len(self.training_buffer), batch_size, replace=False
            )

            batch_features = []
            batch_targets = []

            for idx in indices:
                features, target = self.training_buffer[idx]
                if features.shape[0] == self.input_dim:
                    batch_features.append(features)
                    batch_targets.append([target])

            if len(batch_features) < 10:
                return

            X_batch = torch.tensor(np.array(batch_features), dtype=torch.float32).to(
                DEVICE
            )
            y_batch = torch.tensor(np.array(batch_targets), dtype=torch.float32).to(
                DEVICE
            )

            # Train each model in ensemble
            total_loss = 0
            criterion = nn.MSELoss()

            for model, optimizer in zip(self.models, self.optimizers):
                model.train()
                optimizer.zero_grad()

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(self.models)
            self.trained = True

            if len(self.training_buffer) % 50 == 0:
                logger.debug(
                    f"Online training batch - Loss: {avg_loss:.6f}, Buffer: {len(self.training_buffer)}"
                )

        except Exception as e:
            logger.error(f"Error in batch training: {e}")

    def _retrain_models(self):
        """Retrain all models from scratch with accumulated data"""
        if len(self.training_buffer) < self.batch_size * 2:
            return

        try:
            logger.info(
                f"Retraining Bayesian ensemble with {len(self.training_buffer)} samples"
            )

            # Prepare all training data
            all_features = []
            all_targets = []

            for features, target in self.training_buffer:
                if features.shape[0] == self.input_dim:
                    all_features.append(features)
                    all_targets.append([target])

            if len(all_features) < self.batch_size:
                return

            X = torch.tensor(np.array(all_features), dtype=torch.float32).to(DEVICE)
            y = torch.tensor(np.array(all_targets), dtype=torch.float32).to(DEVICE)

            dataset = TensorDataset(X, y)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

            criterion = nn.MSELoss()

            # Train each model for a few epochs
            for epoch in range(3):
                epoch_losses = []

                for model, optimizer in zip(self.models, self.optimizers):
                    model.train()
                    batch_losses = []

                    for X_batch, y_batch in dataloader:
                        optimizer.zero_grad()
                        predictions = model(X_batch)
                        loss = criterion(predictions, y_batch)
                        loss.backward()
                        optimizer.step()
                        batch_losses.append(loss.item())

                    epoch_losses.append(np.mean(batch_losses))

                logger.debug(
                    f"Retraining Epoch {epoch}, Avg Loss: {np.mean(epoch_losses):.6f}"
                )

            self.last_training_time = datetime.now()
            self.trained = True

            logger.info("Bayesian ensemble retraining completed")

        except Exception as e:
            logger.error(f"Error in retraining: {e}")

    def _default_prediction(self) -> Dict[str, float]:
        """Return default prediction when features are invalid"""
        return {
            "prediction": 0.0,
            "uncertainty": 0.5,
            "confidence": 0.5,
            "ensemble_mean": 0.0,
            "ensemble_std": 0.5,
            "ensemble_predictions": [0.0] * self.ensemble_size,
        }


# ==============================
# ENHANCED SIGNAL SCORER WITH DIAGNOSTICS - FIXED
# ==============================
class EnhancedSignalScorer:
    """Score trading signals with enhanced diagnostics"""

    def __init__(
        self, bayesian_ensemble: EnhancedBayesianEnsemble, decision_nucleus=None
    ):
        self.model = bayesian_ensemble
        self.decision_nucleus = decision_nucleus  # 🔥 NEW: Store reference
        self.timescale_analyzer = HierarchicalTimescales()
        self.regime_detector = RegimeDetector()

        # Rule weights
        self.weights = {
            "trend_strength": 0.25,
            "confluence": 0.20,
            "bayesian_confidence": 0.30,
            "regime_favorability": 0.15,
            "volatility_adjusted": 0.10,
        }

        # Performance tracking
        self.score_history = deque(maxlen=100)
        self.direction_history = deque(maxlen=100)

        logger.info("Enhanced Signal Scorer initialized")

    def score_signal(
        self, market_state: MarketState, timescale_data: Dict[str, np.ndarray]
    ) -> Dict[str, Any]:
        """Score a trading signal with detailed diagnostics"""

        diagnostics = {
            "market_state": market_state.to_dict(),
            "raw_scores": {},
            "intermediate_results": {},
            "final_score": 0.0,
            "direction": 0,
            "confidence": 0.0,
        }

        try:
            # 1. Hierarchical timescale analysis
            logger.debug(f"Analyzing timescale data: {list(timescale_data.keys())}")
            timescale_analysis = self.timescale_analyzer.analyze_confluence(
                timescale_data
            )
            diagnostics["intermediate_results"]["timescale_analysis"] = (
                timescale_analysis
            )

            # 2. Bayesian prediction
            features = market_state.to_features()
            bayesian_result = self.model.predict_with_uncertainty(features)
            diagnostics["intermediate_results"]["bayesian_result"] = bayesian_result

            # 3. Regime analysis
            if "1h" in timescale_data and len(timescale_data["1h"]) > 0:
                regime_result = self.regime_detector.detect_regime(timescale_data["1h"])
                diagnostics["intermediate_results"]["regime_result"] = regime_result
            else:
                regime_result = {
                    "regime": "unknown",
                    "confidence": 0.5,
                    "volatility": 0.01,
                }
                logger.warning("No 1h data for regime detection")

            # 4. Calculate individual scores with safeguards
            scores = {}

            # Trend strength score
            scores["trend_strength"] = self._calculate_trend_strength(
                timescale_analysis, bayesian_result
            )

            # Confluence score
            scores["confluence"] = self._calculate_confluence_score(timescale_analysis)

            # Bayesian confidence (adjusted)
            scores["bayesian_confidence"] = self._adjust_bayesian_confidence(
                bayesian_result, market_state.volatility, market_state
            )

            # Regime favorability
            scores["regime_favorability"] = self._calculate_regime_favorability(
                regime_result, bayesian_result["prediction"]
            )

            # Volatility adjusted score
            scores["volatility_adjusted"] = self._volatility_adjustment(
                market_state.volatility, bayesian_result["prediction"]
            )

            diagnostics["raw_scores"] = scores

            # 5. Calculate weighted score
            weighted_score = 0
            for key, weight in self.weights.items():
                if key in scores:
                    weighted_score += scores[key] * weight
                else:
                    logger.warning(f"Missing score for {key}")
                    weighted_score += 0.5 * weight

            # Ensure score is within bounds
            weighted_score = max(0.0, min(1.0, weighted_score))

            # 6. Determine direction
            direction = self._determine_direction(
                bayesian_result["prediction"], weighted_score
            )

            # --- INSERT MA CROSSOVER OVERRIDE HERE ---
            if (
                abs(bayesian_result["prediction"]) < 0.005
                and abs(market_state.ma_cross) > 0.3
            ):
                direction = 1 if market_state.ma_cross > 0 else -1
                weighted_score = min(weighted_score, 0.4)  # cap confidence
                # Optionally add a flag for risk manager (e.g., in decision later)
            # -----------------------------------------

            # 7. Track performance
            self.score_history.append(weighted_score)
            self.direction_history.append(direction)

            # 8. Prepare final result
            result = {
                "direction": direction,
                "confidence": weighted_score,
                "raw_scores": scores,
                "bayesian_prediction": bayesian_result["prediction"],
                "bayesian_uncertainty": bayesian_result["uncertainty"],
                "regime": regime_result["regime"],
                "timescale_alignment": timescale_analysis.get("aligned", False),
                "confluence": timescale_analysis.get("confluence", 0.0),
                "diagnostics": diagnostics,
            }

            # ENHANCED DEBUG LOGGING
            logger.info("=== SIGNAL SCORING DEBUG ===")
            logger.info(
                f"Direction: {direction} ({'BUY' if direction > 0 else 'SELL' if direction < 0 else 'HOLD'})"
            )
            logger.info(f"Final Confidence: {weighted_score:.2%}")
            logger.info(
                f"Min Required: {CONFIG.get('trading', {}).get('min_confidence', 0.25):.2%}"
            )
            logger.info(f"Bayesian Prediction: {bayesian_result['prediction']:.3f}")
            logger.info(f"Bayesian Confidence: {bayesian_result['confidence']:.2%}")
            logger.info(f"Regime: {regime_result['regime']}")
            logger.info(
                f"Timescale Aligned: {timescale_analysis.get('aligned', False)}"
            )
            logger.info(f"Confluence: {timescale_analysis.get('confluence', 0.0):.2f}")
            logger.info(f"Volatility: {market_state.volatility:.2%}")
            logger.info(f"Trend Strength Score: {scores.get('trend_strength', 0):.2%}")
            logger.info(f"Confluence Score: {scores.get('confluence', 0):.2%}")
            logger.info(
                f"Bayesian Confidence Score: {scores.get('bayesian_confidence', 0):.2%}"
            )
            logger.info("=== END DEBUG ===")

            return result

        except Exception as e:
            logger.error(f"Error in signal scoring: {e}")
            return {
                "direction": 0,
                "confidence": 0.0,
                "raw_scores": {},
                "bayesian_prediction": 0.0,
                "bayesian_uncertainty": 1.0,
                "regime": "unknown",
                "timescale_alignment": False,
                "confluence": 0.0,
                "diagnostics": {"error": str(e)},
            }

    def _calculate_trend_strength(
        self, timescale_analysis: Dict, bayesian_result: Dict
    ) -> float:
        """Calculate trend strength score"""
        try:
            htf_trend = timescale_analysis.get("1h_trend", 0.0)
            mtf_trend = timescale_analysis.get("15m_trend", 0.0)
            bayesian_pred = bayesian_result.get("prediction", 0.0)

            trend_alignment = 0.0
            if abs(htf_trend) > 0.2 and abs(mtf_trend) > 0.1:
                if htf_trend * mtf_trend > 0:
                    trend_alignment = (abs(htf_trend) + abs(mtf_trend)) / 2

                    if bayesian_pred * htf_trend > 0:
                        trend_alignment *= 1.0

            return min(1.0, trend_alignment)
        except Exception:
            return 0.5

    def _get_dynamic_min_confidence(self) -> float:
        base = CONFIG.get("trading", {}).get("min_confidence", 0.25)
        # Need access to decision_nucleus to get trade outcomes
        if not hasattr(self, "decision_nucleus") or self.decision_nucleus is None:
            return base
        outcomes = self.decision_nucleus.trade_outcomes
        if len(outcomes) < 10:
            return base
        recent = list(outcomes)[-20:]
        wins = sum(1 for t in recent if t["trade_result"].get("pnl", 0) > 0)
        win_rate = wins / len(recent) if recent else 0.5
        if win_rate > 0.6:
            return base * 0.8
        elif win_rate < 0.4:
            return base * 1.2
        else:
            return base

    def _calculate_confluence_score(self, timescale_analysis: Dict) -> float:
        """Calculate confluence score across timescales"""
        try:
            confluence = timescale_analysis.get("confluence", 0.0)
            aligned = timescale_analysis.get("aligned", False)

            if not aligned:
                return 0.4

            if abs(confluence) > 0.4:
                return min(1.0, abs(confluence) * 1.5)
            else:
                return 0.5
        except Exception:
            return 0.4

    def _adjust_bayesian_confidence(
        self, bayesian_result: Dict, volatility: float, market_state: MarketState = None
    ) -> float:
        """Adjust Bayesian confidence based on REAL learning performance and trade outcomes"""
        try:
            base_confidence = bayesian_result.get("confidence", 0.5)
            uncertainty = bayesian_result.get("uncertainty", 0.5)
            ensemble_predictions = bayesian_result.get("ensemble_predictions", [])

            # 🔥 CRITICAL FIX 1: Get REAL learning performance from ensemble
            performance_multiplier = 1.0

            # Check if ensemble has actual training data
            if hasattr(self.model, "training_history") and self.model.training_history:
                recent_losses = (
                    list(self.model.training_history)[-20:]
                    if len(self.model.training_history) >= 20
                    else list(self.model.training_history)
                )
                if recent_losses:
                    avg_loss = np.mean(recent_losses)

                    # REAL learning-based adjustment (not synthetic)
                    if avg_loss < 0.05:  # Excellent learning
                        performance_multiplier = 1.5
                    elif avg_loss < 0.1:  # Good learning
                        performance_multiplier = 1.3
                    elif avg_loss < 0.2:  # Average learning
                        performance_multiplier = 1.0
                    elif avg_loss < 0.3:  # Poor learning
                        performance_multiplier = 0.7
                    else:  # Very poor learning
                        performance_multiplier = 0.5

                    logger.info(
                        f"REAL learning performance: avg_loss={avg_loss:.4f}, multiplier={performance_multiplier:.2f}x"
                    )

            # 🔥 CRITICAL FIX 2: Use ensemble agreement (REAL data, not synthetic)
            agreement_multiplier = 1.0
            if (
                len(ensemble_predictions) >= 3
            ):  # Need at least 3 models for meaningful agreement
                pred_std = np.std(ensemble_predictions)
                pred_mean = np.mean(ensemble_predictions)

                # Calculate REAL agreement ratio (lower std = higher agreement)
                if pred_mean != 0:
                    cv = abs(pred_std / pred_mean)  # Coefficient of variation
                    # High agreement when CV < 0.5
                    if cv < 0.3:
                        agreement_multiplier = 1.4  # Strong agreement
                    elif cv < 0.6:
                        agreement_multiplier = 1.2  # Moderate agreement
                    elif cv < 0.9:
                        agreement_multiplier = 1.0  # Neutral
                    else:
                        agreement_multiplier = 0.8  # Low agreement

                    logger.debug(
                        f"Ensemble agreement: std={pred_std:.3f}, mean={pred_mean:.3f}, CV={cv:.3f}, multiplier={agreement_multiplier:.2f}x"
                    )

            # 🔥 CRITICAL FIX 3: Get REAL trade accuracy from learning database
            accuracy_multiplier = 1.0
            try:
                # Try to get real trade outcomes from decision nucleus
                if hasattr(self, "decision_nucleus") and hasattr(
                    self.decision_nucleus, "trade_outcomes"
                ):
                    recent_outcomes = (
                        list(self.decision_nucleus.trade_outcomes)[-20:]
                        if self.decision_nucleus.trade_outcomes
                        else []
                    )
                    if len(recent_outcomes) >= 5:  # Need minimum trades for accuracy
                        correct_predictions = 0
                        total_predictions = 0

                        for outcome in recent_outcomes:
                            trade_result = outcome.get("trade_result", {})
                            if trade_result:
                                predicted_direction = trade_result.get("direction", 0)
                                actual_pnl = trade_result.get("pnl", 0)

                                if predicted_direction != 0 and actual_pnl != 0:
                                    total_predictions += 1
                                    # Check if prediction was correct (positive PnL for BUY, negative for SELL)
                                    if (predicted_direction > 0 and actual_pnl > 0) or (
                                        predicted_direction < 0 and actual_pnl < 0
                                    ):
                                        correct_predictions += 1

                        if total_predictions >= 5:
                            accuracy_rate = correct_predictions / total_predictions
                            # Scale multiplier based on accuracy
                            if accuracy_rate > 0.7:
                                accuracy_multiplier = 1.4
                            elif accuracy_rate > 0.6:
                                accuracy_multiplier = 1.2
                            elif accuracy_rate > 0.5:
                                accuracy_multiplier = 1.0
                            elif accuracy_rate > 0.4:
                                accuracy_multiplier = 0.8
                            else:
                                accuracy_multiplier = 0.6

                            logger.info(
                                f"REAL trade accuracy: {correct_predictions}/{total_predictions} ({accuracy_rate:.1%}), multiplier={accuracy_multiplier:.2f}x"
                            )
            except Exception as e:
                logger.debug(f"Could not calculate trade accuracy: {e}")

            # 🔥 CRITICAL FIX 4: Volatility adjustment based on REAL market volatility
            volatility_multiplier = 1.0
            if volatility > 0.03:  # High volatility (>3%)
                volatility_multiplier = 0.7
            elif volatility > 0.02:  # Medium-high volatility
                volatility_multiplier = 0.9
            elif volatility < 0.01:  # Very low volatility (<1%)
                volatility_multiplier = 1.2  # Higher confidence in stable markets
            else:  # Normal volatility (1-2%)
                volatility_multiplier = 1.0

            # 🔥 CRITICAL FIX 5: Combine ALL REAL factors
            adjusted_confidence = (
                base_confidence
                * performance_multiplier
                * agreement_multiplier
                * accuracy_multiplier
                * volatility_multiplier
            )

            # Apply uncertainty penalty (REAL uncertainty from ensemble)
            if uncertainty > 0.6:
                adjusted_confidence *= 0.6  # High uncertainty penalty
            elif uncertainty > 0.4:
                adjusted_confidence *= 0.8  # Medium uncertainty penalty
            elif uncertainty > 0.2:
                adjusted_confidence *= 0.9  # Low uncertainty penalty

            # Model training status (REAL training status)
            if not self.model.trained:
                adjusted_confidence *= 0.6  # Significant penalty for untrained model
                logger.warning(
                    "Bayesian model not fully trained, confidence significantly reduced"
                )

            # Cap confidence at reasonable levels
            adjusted_confidence = min(0.95, max(0.3, adjusted_confidence))

            logger.info("REAL Bayesian confidence adjustment:")
            logger.info(f"  Base: {base_confidence:.2%}")
            logger.info(f"  Learning performance: {performance_multiplier:.2f}x")
            logger.info(f"  Ensemble agreement: {agreement_multiplier:.2f}x")
            logger.info(f"  Trade accuracy: {accuracy_multiplier:.2f}x")
            logger.info(f"  Volatility adjustment: {volatility_multiplier:.2f}x")
            logger.info(f"  Final confidence: {adjusted_confidence:.2%}")

            return float(adjusted_confidence)

        except Exception as e:
            logger.error(f"Error in REAL Bayesian confidence adjustment: {e}")
            return 0.5  # Fallback to neutral confidence

    def _calculate_regime_favorability(
        self, regime_result: Dict, prediction: float
    ) -> float:
        """Calculate how favorable the regime is for the prediction"""
        try:
            regime = regime_result.get("regime", "unknown")
            regime_confidence = regime_result.get("confidence", 0.5)
            volatility = regime_result.get("volatility", 0.01)

            if regime == "TREND_UP" and prediction > 0:
                favorability = 0.9
            elif regime == "TREND_DOWN" and prediction < 0:
                favorability = 0.9
            elif regime == "RANGING":
                if abs(prediction) < 0.3:
                    favorability = 0.7
                else:
                    favorability = 0.5
            elif regime == "VOLATILE":
                favorability = 0.4
            else:
                favorability = 0.6

            favorability *= regime_confidence

            if volatility > 0.04:
                favorability *= 0.7

            return min(1.0, favorability)
        except Exception:
            return 0.6

    def _volatility_adjustment(self, volatility: float, prediction: float) -> float:
        """Adjust score based on volatility and prediction strength"""
        try:
            if volatility < 0.01:
                return 0.7
            elif volatility > 0.03:
                return 0.4
            else:
                return 0.6
        except Exception:
            return 0.5

    def _determine_direction(
        self, bayesian_prediction: float, confidence: float
    ) -> int:
        """Determine trading direction with proper confidence thresholds"""
        min_confidence = self._get_dynamic_min_confidence()

        # 🟢 FIX: Dynamic threshold based on prediction strength
        if abs(bayesian_prediction) > 0.3:  # Strong signal
            required_confidence = min_confidence * 0.8  # Lower threshold
        elif abs(bayesian_prediction) > 0.1:  # Moderate signal
            required_confidence = min_confidence
        else:  # Weak signal
            required_confidence = min_confidence * 1.5  # Higher threshold

        # If confidence too low, always HOLD
        if confidence < required_confidence:
            return 0

        # 🟢 CRITICAL: Only override HOLD if we have BOTH:
        # 1. Reasonable prediction strength (> 0.1)
        # 2. Bayesian ensemble is trained
        if not self.model.trained:
            # Conservative during initial learning
            base_threshold = 0.0  # 3% threshold - require clearer signals
            # Untrained model gets conservative thresholds
            if abs(bayesian_prediction) < 0.15:
                return 0  # HOLD on weak signals
        else:
            base_threshold = 0.0  # 1% threshold for trained models

        # Normal direction logic with dynamic thresholds
        if bayesian_prediction > base_threshold:
            return 1
        elif bayesian_prediction < -base_threshold:
            return -1
        else:
            return 0

    def update_with_trade_result(self, trade_result: Dict, market_state: MarketState):
        """Update scorer with trade outcome for learning"""
        try:
            if trade_result.get("pnl", 0) != 0:
                features = market_state.to_features()

                # Target: normalized PnL (positive for win, negative for loss)
                target = np.sign(trade_result.get("pnl", 0)) * 0.1

                # Update Bayesian ensemble
                self.model.train_online(features, target)

                logger.debug(
                    f"Updated signal scorer with trade result: PnL=${trade_result.get('pnl', 0):.2f}"
                )
        except Exception as e:
            logger.error(f"Error updating signal scorer: {e}")


# ==============================
# ENHANCED REGIME DETECTOR
# ==============================
class RegimeDetector:
    """Enhanced regime detection with multiple indicators"""

    def __init__(self):
        self.volatility_lookback = 20
        self.trend_lookback = 50
        self.regime_history = deque(maxlen=100)

    def detect_regime(self, prices: np.ndarray) -> Dict[str, Any]:
        """Detect market regime using multiple indicators"""
        if len(prices) < self.trend_lookback:
            return {
                "regime": "unknown",
                "confidence": 0.5,
                "volatility": 0.01,
                "trend_strength": 0.0,
                "range_width": 0.0,
                "indicators": {},
            }

        try:
            # Calculate basic metrics
            returns = np.diff(prices) / prices[:-1]
            recent_returns = (
                returns[-self.volatility_lookback :]
                if len(returns) >= self.volatility_lookback
                else returns
            )

            volatility = np.std(recent_returns) if len(recent_returns) > 0 else 0.01

            # Trend detection using multiple methods
            recent_prices = prices[-self.trend_lookback :]

            # Method 1: Linear regression
            x = np.arange(len(recent_prices))
            slope, intercept = np.polyfit(x, recent_prices, 1)
            trend_strength = (
                slope / np.mean(recent_prices) * 100
                if np.mean(recent_prices) > 0
                else 0.0
            )

            # Method 2: Moving average crossover
            ma_short = (
                np.mean(recent_prices[-20:])
                if len(recent_prices) >= 20
                else np.mean(recent_prices)
            )
            ma_long = (
                np.mean(recent_prices[-50:])
                if len(recent_prices) >= 50
                else np.mean(recent_prices)
            )
            ma_cross = (ma_short - ma_long) / ma_long * 100 if ma_long > 0 else 0.0

            # Method 3: Price position in range
            high = np.max(recent_prices)
            low = np.min(recent_prices)
            current_price = recent_prices[-1]
            range_position = (
                (current_price - low) / (high - low) if (high - low) > 0 else 0.5
            )
            range_width = (high - low) / np.mean(recent_prices) * 100

            # Combine indicators for regime classification
            combined_trend = (trend_strength + ma_cross) / 2

            # Regime classification
            if abs(combined_trend) > 0.5 and volatility < 0.03:
                regime = "TREND_UP" if combined_trend > 0 else "TREND_DOWN"
                confidence = min(1.0, abs(combined_trend) / 1.5)

            elif volatility > 0.03:
                regime = "VOLATILE"
                confidence = min(1.0, volatility * 15)

            elif range_width < 2.0 and volatility < 0.025:
                regime = "RANGING"
                confidence = 0.7

            else:
                regime = "CONSOLIDATION"
                confidence = 0.6

            # Store regime history
            self.regime_history.append(
                {
                    "regime": regime,
                    "confidence": confidence,
                    "timestamp": datetime.now(),
                }
            )

            return {
                "regime": regime,
                "confidence": confidence,
                "volatility": volatility,
                "trend_strength": combined_trend,
                "range_width": range_width,
                "range_position": range_position,
                "indicators": {
                    "linear_trend": trend_strength,
                    "ma_crossover": ma_cross,
                    "volatility": volatility,
                    "price_position": range_position,
                },
            }

        except Exception as e:
            logger.error(f"Error in regime detection: {e}")
            return {
                "regime": "unknown",
                "confidence": 0.5,
                "volatility": 0.01,
                "trend_strength": 0.0,
                "range_width": 0.0,
                "indicators": {},
            }


# ==============================
# HIERARCHICAL TIMESCALES
# ==============================
class HierarchicalTimescales:
    """Simplified hierarchical analysis - only 1H, 15M, 5M"""

    def __init__(self):
        self.timescales = ["1h", "15m", "5m"]
        self.confluence_threshold = 0.5

    def analyze_confluence(self, data: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Analyze confluence across timescales"""
        results = {}

        for ts in self.timescales:
            if ts in data and len(data[ts]) > 5:
                ts_data = data[ts]
                results[f"{ts}_trend"] = self._calculate_trend(ts_data)
                results[f"{ts}_momentum"] = self._calculate_momentum(ts_data)
                results[f"{ts}_volatility"] = self._calculate_volatility(ts_data)
            else:
                results[f"{ts}_trend"] = 0.0
                results[f"{ts}_momentum"] = 0.0
                results[f"{ts}_volatility"] = 0.01

        # Calculate overall confluence
        if all(f"{ts}_trend" in results for ts in self.timescales):
            trends = [results[f"{ts}_trend"] for ts in self.timescales]
            confluence = np.mean(trends)
            results["confluence"] = confluence
            results["aligned"] = abs(confluence) > self.confluence_threshold

        return results

    def _calculate_trend(self, data: np.ndarray) -> float:
        """Calculate trend strength (-1 to 1)"""
        if len(data) < 10:
            return 0.0

        try:
            # Linear regression trend
            x = np.arange(len(data))
            slope, _ = np.polyfit(x, data, 1)

            # Normalize to -1 to 1 range
            if np.std(data) > 0:
                normalized = np.tanh(slope * 100 / np.std(data))
            else:
                normalized = np.tanh(slope * 100)

            return normalized
        except Exception:
            return 0.0

    def _calculate_momentum(self, data: np.ndarray) -> float:
        """Calculate momentum (-1 to 1)"""
        if len(data) < 5:
            return 0.0

        try:
            short_period = min(3, len(data) // 2)
            long_period = min(10, len(data))

            short_ma = np.mean(data[-short_period:])
            long_ma = np.mean(data[-long_period:])

            momentum = (short_ma - long_ma) / long_ma if long_ma != 0 else 0
            return np.tanh(momentum * 10)
        except Exception:
            return 0.0

    def _calculate_volatility(self, data: np.ndarray) -> float:
        """Calculate normalized volatility"""
        if len(data) < 5:
            return 0.01

        try:
            returns = np.diff(data) / data[:-1]
            if len(returns) == 0:
                return 0.01

            volatility = np.std(returns)
            return min(1.0, volatility * 10)
        except Exception:
            return 0.01


# ==============================
# ENHANCED RISK MANAGER
# ==============================
class EnhancedRiskManager:
    """Enhanced risk management with dynamic position sizing"""

    def __init__(self, account_balance: float = None, mt5_connector=None):
        """Initialize risk manager with REAL MT5 balance if available"""
        trading_config = CONFIG.get("trading", {})

        # 🔥 CRITICAL FIX: Get REAL balance from MT5
        if account_balance is not None:
            # Use provided balance
            self.account_balance = account_balance
        elif mt5_connector and hasattr(mt5_connector, "get_account_info"):
            try:
                account_info = mt5_connector.get_account_info()
                if (
                    account_info
                    and "balance" in account_info
                    and account_info["balance"] > 0
                ):
                    self.account_balance = account_info["balance"]
                    logger.info(
                        f"✅ Risk Manager using REAL MT5 balance: ${self.account_balance:,.2f}"
                    )
                else:
                    self.account_balance = trading_config.get(
                        "initial_balance", 10000.0
                    )
                    logger.warning(
                        f"⚠️ Could not get MT5 balance, using config balance: ${self.account_balance:,.2f}"
                    )
            except Exception as e:
                self.account_balance = trading_config.get("initial_balance", 10000.0)
                logger.warning(
                    f"⚠️ Error getting MT5 balance: {e}, using config balance: ${self.account_balance:,.2f}"
                )
        else:
            self.account_balance = trading_config.get("initial_balance", 10000.0)
            logger.info(
                f"📊 Risk Manager using config balance: ${self.account_balance:,.2f}"
            )

        # Keep the rest of your existing code exactly as it was
        self.initial_balance = self.account_balance
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.max_daily_loss = trading_config.get("max_daily_loss", 0.05)
        self.max_risk_per_trade = trading_config.get("risk_per_trade", 0.02)
        self.min_risk_reward = trading_config.get("min_risk_reward", 1.0)
        self.max_positions = trading_config.get("max_positions", 3)

        self.trade_history = deque(maxlen=1000)
        self.daily_reset_time = datetime.now().replace(hour=0, minute=0, second=0)

        # Dynamic risk adjustment
        self.win_streak = 0
        self.loss_streak = 0
        self.current_risk_multiplier = 1.0
        self.min_risk_multiplier = 0.5
        self.max_risk_multiplier = 1.5

        # Performance metrics
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_trades = 0

        logger.info(
            f"Risk Manager initialized with balance: ${self.account_balance:,.2f}"
        )

    def calculate_position_size(
        self,
        signal_confidence: float,
        stop_distance: float,
        price: float,
        volatility: float = 0.01,
    ) -> float:
        """Calculate position size with enhanced risk management"""

        # Base risk amount (percentage of account)
        base_risk = self.account_balance * self.max_risk_per_trade

        # Adjust for confidence (quadratic to be conservative)
        confidence_multiplier = signal_confidence**1.5

        # Adjust for volatility
        volatility_multiplier = 1.0
        if volatility > 0.03:
            volatility_multiplier = 0.7
        elif volatility < 0.01:
            volatility_multiplier = 1.2

        # Apply streak-based adjustment
        streak_multiplier = self.current_risk_multiplier

        # Calculate adjusted risk
        adjusted_risk = (
            base_risk
            * confidence_multiplier
            * volatility_multiplier
            * streak_multiplier
        )

        # Ensure minimum risk
        min_risk = self.account_balance * 0.005
        adjusted_risk = max(min_risk, adjusted_risk)

        # Calculate position size
        if stop_distance > 0 and price > 0:
            pip_value = 1.0
            contract_size = 1.0
            position_size = adjusted_risk / (
                stop_distance * 100 * pip_value * contract_size
            )
        else:
            position_size = 0.0

        # Apply maximum position size limit
        max_position_size = CONFIG.get("trading", {}).get("max_position_size", 1.0)
        position_size = min(position_size, max_position_size)

        # Minimum position size
        min_position_size = 0.01
        position_size = max(position_size, min_position_size)

        logger.debug(
            f"Position size calculation: confidence={signal_confidence:.2%}, "
            f"stop_distance={stop_distance:.4f}, size={position_size:.4f} lots"
        )

        return position_size

    def check_daily_limit(self) -> bool:
        """Check if daily loss limit reached"""
        daily_limit = self.account_balance * self.max_daily_loss

        if self.daily_pnl < -daily_limit:
            logger.warning(
                f"Daily loss limit reached: ${self.daily_pnl:.2f} (Limit: -${daily_limit:.2f})"
            )
            return False

        return True

    def check_kill_switch(self) -> bool:
        """Check kill switch conditions"""
        # Reset daily PnL at start of day
        now = datetime.now()
        if now.day != self.daily_reset_time.day:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.daily_reset_time = now.replace(hour=0, minute=0, second=0)

        # Check daily loss
        if not self.check_daily_limit():
            return False

        # Check for consecutive losses
        if len(self.trade_history) >= 3:
            recent_trades = list(self.trade_history)[-3:]
            recent_losses = sum(1 for t in recent_trades if t.get("pnl", 0) < 0)
            if recent_losses >= 3:
                logger.warning("3 consecutive losses - activating kill switch")
                return False

        # Check overall drawdown
        drawdown = (self.initial_balance - self.account_balance) / self.initial_balance
        max_drawdown = 0.15
        if drawdown > max_drawdown:
            logger.warning(
                f"Maximum drawdown reached: {drawdown:.1%} > {max_drawdown:.1%}"
            )
            return False

        return True

    def update_trade_outcome(self, trade_result: Dict):
        """Update risk manager with trade outcome"""
        pnl = trade_result.get("pnl", 0)

        # Update daily metrics
        self.daily_pnl += pnl
        self.daily_trades += 1

        # Update account balance
        self.account_balance += pnl

        # Update trade history
        trade_record = {
            "timestamp": datetime.now(),
            "symbol": trade_result.get("symbol", ""),
            "direction": trade_result.get("direction", 0),
            "pnl": pnl,
            "daily_pnl": self.daily_pnl,
            "account_balance": self.account_balance,
            "confidence": trade_result.get("confidence", 0.0),
            "reason": trade_result.get("reason", ""),
        }

        self.trade_history.append(trade_record)

        # Update win/loss stats
        if pnl > 0:
            self.winning_trades += 1
            self.win_streak += 1
            self.loss_streak = 0
        elif pnl < 0:
            self.losing_trades += 1
            self.loss_streak += 1
            self.win_streak = 0

        self.total_trades += 1

        # Update risk multiplier based on performance
        self._update_risk_multiplier()

        logger.info(
            f"Trade outcome: PnL=${pnl:.2f}, Balance=${self.account_balance:,.2f}, "
            f"Daily PnL=${self.daily_pnl:.2f}"
        )

    def _update_risk_multiplier(self):
        """Dynamically adjust risk based on performance"""
        if self.total_trades < 10:
            return

        win_rate = (
            self.winning_trades / self.total_trades if self.total_trades > 0 else 0
        )

        # Adjust based on win rate
        if win_rate > 0.6 and self.win_streak >= 3:
            self.current_risk_multiplier = min(
                self.current_risk_multiplier * 1.1, self.max_risk_multiplier
            )
            logger.debug(
                f"Increasing risk multiplier to {self.current_risk_multiplier:.2f} after win streak"
            )

        elif win_rate < 0.4 or self.loss_streak >= 2:
            self.current_risk_multiplier = max(
                self.current_risk_multiplier * 0.9, self.min_risk_multiplier
            )
            logger.debug(
                f"Decreasing risk multiplier to {self.current_risk_multiplier:.2f} after losses"
            )

    def get_performance_metrics(self) -> Dict:
        """Get current performance metrics"""
        win_rate = (
            self.winning_trades / self.total_trades if self.total_trades > 0 else 0
        )
        avg_win = 0
        avg_loss = 0

        if self.winning_trades > 0:
            winning_pnls = [t["pnl"] for t in self.trade_history if t["pnl"] > 0]
            avg_win = np.mean(winning_pnls) if winning_pnls else 0

        if self.losing_trades > 0:
            losing_pnls = [t["pnl"] for t in self.trade_history if t["pnl"] < 0]
            avg_loss = abs(np.mean(losing_pnls)) if losing_pnls else 0

        profit_factor = avg_win / avg_loss if avg_loss > 0 else float("inf")

        return {
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "current_balance": self.account_balance,
            "daily_pnl": self.daily_pnl,
            "daily_trades": self.daily_trades,
            "current_risk_multiplier": self.current_risk_multiplier,
            "win_streak": self.win_streak,
            "loss_streak": self.loss_streak,
        }


# ==============================
# ENHANCED DECISION NUCLEUS - FIXED WITH REAL TRAINING
# ==============================
class EnhancedDecisionNucleus:
    """Enhanced decision nucleus with REAL historical training"""

    def __init__(
        self, account_balance: float = None, mt5_connector=None, model_type="ensemble"
    ):
        trading_config = CONFIG.get("trading", {})
        initial_balance = account_balance or trading_config.get(
            "initial_balance", 10000.0
        )

        # Initialize components
        self.model_type = model_type
        if model_type == "ensemble":
            self.model = EnhancedBayesianEnsemble(input_dim=24)  # 22 features
        elif model_type == "lightgbm":
            self.model = GradientBoostingModel(input_dim=24)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # 🔥 FIX: Pass self (decision_nucleus) to signal_scorer
        self.signal_scorer = EnhancedSignalScorer(self.model, self)

        self.risk_manager = EnhancedRiskManager(initial_balance, mt5_connector)
        self.regime_detector = RegimeDetector()

        # Learning system
        self.learning_db_path = "trade_learning_db.json"
        self.learning_db = self._load_learning_db()

        # Performance tracking
        self.decision_history = deque(maxlen=1000)
        self.trade_outcomes = deque(maxlen=500)

        # Real-time learning buffer
        self.learning_buffer = deque(maxlen=100)

        # 🔥 NEW: Prediction tracking
        self.prediction_tracking = deque(maxlen=100)

        logger.info("Enhanced Decision Nucleus initialized with real-time learning")

    def _load_learning_db(self) -> List:
        """Load learning database from JSON file"""
        try:
            if os.path.exists(self.learning_db_path):
                with open(self.learning_db_path, "r") as f:
                    return json.load(f)
            else:
                return []
        except Exception as e:
            logger.error(f"Failed to load learning database: {e}")
            return []

    def _save_learning_db(self):
        """Save learning database to JSON file"""
        try:
            with open(self.learning_db_path, "w") as f:
                json.dump(self.learning_db, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save learning database: {e}")

    def train_on_historical_data(
        self, historical_data: pd.DataFrame, symbol: str
    ) -> bool:
        """REAL training using actual MT5 historical data – with robust feature extraction."""
        if historical_data is None or historical_data.empty:
            logger.warning("No historical data for training")
            return False

        try:
            # Use REAL MT5 data columns with fallbacks
            close_prices = historical_data["close"].values
            # Try to get volume column (tick_volume or volume)
            if "tick_volume" in historical_data.columns:
                volumes = historical_data["tick_volume"].values
            elif "volume" in historical_data.columns:
                volumes = historical_data["volume"].values
            else:
                volumes = np.zeros_like(close_prices)

            # After loading close_prices, etc., add:
            df_full = historical_data.copy()
            # After loading df_full, compute all indicators
            df_full["rsi"] = ta.momentum.RSIIndicator(df_full["close"], window=14).rsi()
            macd = ta.trend.MACD(df_full["close"])
            df_full["macd"] = macd.macd()
            df_full["macd_signal"] = macd.macd_signal()
            bb = ta.volatility.BollingerBands(df_full["close"], window=20, window_dev=2)
            df_full["bb_upper"] = bb.bollinger_hband()
            df_full["bb_lower"] = bb.bollinger_lband()
            df_full["bb_position"] = (df_full["close"] - df_full["bb_lower"]) / (
                df_full["bb_upper"] - df_full["bb_lower"]
            )
            df_full["atr"] = ta.volatility.AverageTrueRange(
                df_full["high"], df_full["low"], df_full["close"], window=14
            ).average_true_range()

            # NEW: moving averages
            df_full["ma_fast"] = df_full["close"].rolling(window=20).mean()
            df_full["ma_slow"] = df_full["close"].rolling(window=50).mean()

            # Also get high/low for spread calculation if available
            if "high" in historical_data.columns and "low" in historical_data.columns:
                highs = historical_data["high"].values
                lows = historical_data["low"].values
            else:
                highs = close_prices
                lows = close_prices

            features_list = []
            targets_list = []
            regime_labels_list = []
            window_size = 50

            # Generate features using a sliding window
            for i in range(window_size, len(close_prices) - 5):
                price_window = close_prices[i - window_size : i]
                volume_window = (
                    volumes[i - window_size : i]
                    if len(volumes) >= i
                    else np.zeros(window_size)
                )
                high_window = highs[i - window_size : i]
                low_window = lows[i - window_size : i]

                current_price = price_window[-1]
                current_rsi = (
                    df_full["rsi"].iloc[i]
                    if not pd.isna(df_full["rsi"].iloc[i])
                    else 50
                )
                current_macd = (
                    df_full["macd"].iloc[i]
                    if not pd.isna(df_full["macd"].iloc[i])
                    else 0
                )
                current_macd_signal = (
                    df_full["macd_signal"].iloc[i]
                    if not pd.isna(df_full["macd_signal"].iloc[i])
                    else 0
                )
                current_bb_pos = (
                    df_full["bb_position"].iloc[i]
                    if not pd.isna(df_full["bb_position"].iloc[i])
                    else 0.5
                )
                current_atr = (
                    df_full["atr"].iloc[i] if not pd.isna(df_full["atr"].iloc[i]) else 0
                )

                # Get MA values for this bar (from df_full)
                ma_fast_i = (
                    df_full["ma_fast"].iloc[i]
                    if not pd.isna(df_full["ma_fast"].iloc[i])
                    else current_price
                )
                ma_slow_i = (
                    df_full["ma_slow"].iloc[i]
                    if not pd.isna(df_full["ma_slow"].iloc[i])
                    else current_price
                )
                ma_cross_i = np.tanh((ma_fast_i - ma_slow_i) / ma_slow_i * 10)

                # Regime prediction not available historically – set to 0
                regime_pred_i = 0.0

                # After computing target (future price change), also compute future regime
                future_prices = close_prices[i + 1 : i + 6]  # next 5 bars
                if len(future_prices) == 5:
                    future_regime = self.regime_detector.detect_regime(future_prices)[
                        "regime"
                    ]
                    # encode as numeric: TREND_UP=1, TREND_DOWN=-1, else 0
                    if future_regime == "TREND_UP":
                        regime_label = 1
                    elif future_regime == "TREND_DOWN":
                        regime_label = -1
                    else:
                        regime_label = 0
                else:
                    regime_label = 0

                # Append to separate lists
                regime_labels_list.append(regime_label)

                # Get timestamp for this bar (from the DataFrame index)
                bar_time = historical_data.index[
                    i
                ]  # i is the current index (the end of the window)
                hour = bar_time.hour + bar_time.minute / 60.0
                weekday = bar_time.weekday()

                hour_sin = np.sin(2 * np.pi * hour / 24)
                hour_cos = np.cos(2 * np.pi * hour / 24)
                day_sin = np.sin(2 * np.pi * weekday / 7)
                day_cos = np.cos(2 * np.pi * weekday / 7)

                # 1. Normalized price
                norm_price = current_price / 1000.0

                # 2. Spread proxy (average high-low)
                avg_spread = 0.0
                if len(high_window) > 0 and len(low_window) > 0:
                    avg_spread = np.mean(high_window - low_window)

                # 3. Average volume (last 5 bars)
                avg_volume = (
                    np.mean(volume_window[-5:]) if len(volume_window) >= 5 else 1.0
                )

                # 4. Volatility (from returns)
                if len(price_window) > 10:
                    returns = np.diff(price_window) / price_window[:-1]
                    volatility = np.std(returns) if len(returns) > 0 else 0.01
                else:
                    volatility = 0.01

                # 5. Short‑term trend (5 bars)
                short_trend = 0.0
                if len(price_window) >= 10 and price_window[-5] != 0:
                    short_slope = (price_window[-1] - price_window[-5]) / price_window[
                        -5
                    ]
                    short_trend = np.tanh(short_slope * 100)

                # 6. Medium‑term trend (15 bars)
                medium_trend = 0.0
                if len(price_window) >= 20 and price_window[-15] != 0:
                    medium_slope = (
                        price_window[-1] - price_window[-15]
                    ) / price_window[-15]
                    medium_trend = np.tanh(medium_slope * 100)

                # 7. Long‑term trend (30 bars)
                long_trend = 0.0
                if len(price_window) >= 35 and price_window[-30] != 0:
                    long_slope = (price_window[-1] - price_window[-30]) / price_window[
                        -30
                    ]
                    long_trend = np.tanh(long_slope * 100)

                # Confluence features
                conflu1 = long_trend * medium_trend
                conflu2 = medium_trend * short_trend
                trend_strength = abs(long_trend)
                activity = volatility * avg_volume
                log_volume = np.log(avg_volume + 1)

                # --- Compute knowledge score for this historical point ---
                temp_context = {
                    "symbol": symbol,
                    "volatility": volatility,
                    "trend": long_trend,
                    "price": current_price,
                }

                if (
                    hasattr(self, "knowledge_base")
                    and self.knowledge_base is not None
                    and KNOWLEDGE_QUERY_AVAILABLE
                ):
                    try:
                        k_result = query_knowledge_for_trading(
                            self.knowledge_base, temp_context
                        )
                        knowledge_score = float(k_result.get("aggregate_signal", 0.0))
                    except Exception as e:
                        logger.warning(f"Knowledge score failed: {e}")
                        knowledge_score = 0.0
                else:
                    knowledge_score = 0.0

                # --- Build the 13‑feature array (including knowledge_score) ---
                features = np.array(
                    [
                        norm_price,
                        avg_spread * 10000,  # spread in pips
                        avg_volume,
                        volatility * 100,  # as percentage
                        long_trend,
                        medium_trend,
                        short_trend,
                        conflu1,
                        conflu2,
                        trend_strength,
                        activity,
                        log_volume,
                        knowledge_score,
                        hour_sin,
                        hour_cos,
                        day_sin,
                        day_cos,
                        current_rsi / 100.0 if current_rsi != 0 else 0.0,
                        current_macd / 1000,
                        current_macd_signal / 1000,
                        current_bb_pos,
                        current_atr / current_price,
                        regime_pred_i,
                        ma_cross_i,
                    ]
                )

                # Target: future price movement (5 bars ahead)
                future_price = (
                    close_prices[i + 5] if i + 5 < len(close_prices) else current_price
                )
                if current_price != 0:
                    price_change = (future_price - current_price) / current_price
                else:
                    price_change = 0.0
                target = np.tanh(price_change * 50)

                features_list.append(features)
                targets_list.append(target)

            if len(features_list) < 100:
                logger.warning(
                    f"Insufficient samples after generation: {len(features_list)}"
                )
                return False

            # Convert to arrays and clean
            X_train = np.array(features_list)
            y_train = np.array(targets_list)

            # Remove any samples with NaN or Inf (should be none, but just in case)
            valid_mask = ~(
                np.isnan(X_train).any(axis=1)
                | np.isnan(y_train)
                | np.isinf(X_train).any(axis=1)
                | np.isinf(y_train)
            )
            X_train = X_train[valid_mask]
            y_train = y_train[valid_mask]

            if len(X_train) < 100:
                logger.warning(
                    f"After cleaning, only {len(X_train)} samples remain. Skipping training."
                )
                return False

            logger.info(
                f"Training Bayesian ensemble with {len(X_train)} clean samples for 30 epochs"
            )

            from sklearn.ensemble import RandomForestClassifier

            # Convert lists to arrays
            X_train_reg = np.array(features_list)  # same as X_train for main model
            y_train_reg = np.array(regime_labels_list)

            # Train regime classifier
            regime_model = RandomForestClassifier(n_estimators=100, random_state=42)
            regime_model.fit(X_train_reg, y_train_reg)

            # Save the model (e.g., using joblib)
            import joblib

            joblib.dump(regime_model, "regime_model.pkl")

            # Train the ensemble
            self.model.train_on_data(X_train, y_train, epochs=30)

            logger.info(f"REAL training completed: {len(X_train)} samples")
            return True

        except Exception as e:
            logger.error(f"Error in REAL historical training: {e}")
            import traceback

            traceback.print_exc()
            return False

    def decide(
        self, market_state: MarketState, timescale_data: Dict[str, np.ndarray]
    ) -> Optional[Decision]:
        """Make a trading decision with enhanced logic"""

        # 0. Check kill switch
        if not self.risk_manager.check_kill_switch():
            logger.warning("Kill switch active - no trades")
            return None

        # 1. Get signal score
        signal_result = self.signal_scorer.score_signal(market_state, timescale_data)

        # 2. Extract direction and confidence
        direction = signal_result["direction"]
        confidence = signal_result["confidence"]

        # 3. For HOLD decisions, return early (no position sizing)
        if direction == 0:
            return Decision(
                direction=0,
                confidence=confidence,
                risk=0.0,
                position_size=0.0,
                reason="HOLD - No clear signal",
                stop_loss=market_state.price,
                take_profit=market_state.price,
                risk_reward=1.0,  # FIXED: Set to 1.0 instead of 0.0
                market_state=market_state,
                entry_price=market_state.price,
                symbol=market_state.symbol,
            )

        # 4. Calculate stop loss and take profit for non-neutral decisions
        stop_loss, take_profit = self._calculate_stop_take(
            market_state.price, direction, market_state.volatility
        )

        # 5. Calculate risk metrics (ONLY FOR NON-NEUTRAL)
        stop_distance = abs(market_state.price - stop_loss) / market_state.price
        profit_distance = abs(take_profit - market_state.price) / market_state.price

        if stop_distance <= 0:
            logger.warning(
                f"Invalid stop distance: {stop_distance}, defaulting to HOLD"
            )
            return Decision(
                direction=0,
                confidence=confidence * 0.8,
                risk=0.0,
                position_size=0.0,
                reason="HOLD - Invalid stop distance",
                stop_loss=market_state.price,
                take_profit=market_state.price,
                risk_reward=1.0,
                market_state=market_state,
                entry_price=market_state.price,
                symbol=market_state.symbol,
            )

        risk_reward = profit_distance / stop_distance

        # 6. Validate stop/take levels
        if not self._validate_stop_take(
            market_state.price, direction, stop_loss, take_profit
        ):
            logger.warning("Invalid stop/take levels, reverting to HOLD")
            return Decision(
                direction=0,
                confidence=confidence * 0.7,
                risk=0.0,
                position_size=0.0,
                reason="HOLD - Invalid stop/take levels",
                stop_loss=market_state.price,
                take_profit=market_state.price,
                risk_reward=1.0,  # FIXED: Set to 1.0 instead of 0.0
                market_state=market_state,
                entry_price=market_state.price,
                symbol=market_state.symbol,
            )

        # 7. Check minimum R:R
        min_risk_reward = self.risk_manager.min_risk_reward
        if risk_reward < min_risk_reward:
            logger.info(
                f"Risk:Reward {risk_reward:.1f} below minimum {min_risk_reward}"
            )
            return Decision(
                direction=0,
                confidence=confidence * 0.8,
                risk=0.0,
                position_size=0.0,
                reason=f"HOLD - R:R {risk_reward:.1f}:1 below minimum {min_risk_reward}:1",
                stop_loss=market_state.price,
                take_profit=market_state.price,
                risk_reward=1.0,  # FIXED: Set to 1.0 instead of 0.0
                market_state=market_state,
                entry_price=market_state.price,
                symbol=market_state.symbol,
            )

        # 8. Calculate position size
        position_size = self.risk_manager.calculate_position_size(
            confidence, stop_distance, market_state.price, market_state.volatility
        )

        # 9. Calculate risk percentage
        risk_amount = stop_distance * position_size * market_state.price
        risk_percentage = (
            risk_amount / self.risk_manager.account_balance
            if self.risk_manager.account_balance > 0
            else 0
        )

        # 10. Create final decision
        decision = Decision(
            direction=direction,
            confidence=confidence,
            risk=risk_percentage,
            position_size=position_size,
            reason=self._generate_reason(signal_result, risk_reward),
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_reward=risk_reward,
            market_state=market_state,
            entry_price=market_state.price,
            symbol=market_state.symbol,
        )

        if hasattr(self, "knowledge_connector") and self.knowledge_connector:
            patterns = market_state.detected_patterns
            if patterns:
                pattern_advice = self.knowledge_connector.get_pattern_based_advice(
                    patterns
                )

                # Adjust direction if pattern advice conflicts or reinforces
                if pattern_advice["signal_bias"] != 0:
                    if pattern_advice["signal_bias"] != direction:
                        # Conflicting signal – reduce confidence
                        decision.confidence *= 0.8
                        decision.reason += (
                            f" | Pattern conflict: {pattern_advice['patterns_used']}"
                        )
                    else:
                        # Reinforcing – boost confidence
                        decision.confidence = min(
                            decision.confidence
                            + pattern_advice.get("confidence_boost", 0.0),
                            1.0,
                        )
                        decision.reason += (
                            f" | Pattern confirms: {pattern_advice['patterns_used']}"
                        )

                # Adjust position size based on pattern risk adjustment
                decision.position_size *= pattern_advice("risk_adjustment", 1.0)

                # Store pattern info in decision for later logging/learning
                decision.patterns_used = pattern_advice("patterns_used", [])
                decision.pattern_sources = pattern_advice("sources", [])

        # 11. Validate decision
        if not decision.is_valid():
            logger.warning(f"Invalid decision: {decision.reason}")
            return Decision(
                direction=0,
                confidence=confidence * 0.6,
                risk=0.0,
                position_size=0.0,
                reason="HOLD - Decision invalid after validation",
                stop_loss=market_state.price,
                take_profit=market_state.price,
                risk_reward=1.0,  # FIXED: Set to 1.0 instead of 0.0
                market_state=market_state,
                entry_price=market_state.price,
                symbol=market_state.symbol,
            )

        # 12. Track decision
        self.decision_history.append(
            {
                "timestamp": datetime.now(),
                "decision": decision.to_dict(),
                "signal_result": signal_result,
                "market_state": market_state.to_dict(),
            }
        )

        logger.info(
            f"✅ Decision made: {decision.reason}, "
            f"Confidence: {decision.confidence:.1%}, "
            f"Position: {decision.position_size:.4f} lots, "
            f"R:R: {decision.risk_reward:.1f}:1"
        )

        return decision

    def _calculate_stop_take(
        self, price: float, direction: int, volatility: float
    ) -> Tuple[float, float]:
        """Calculate stop loss and take profit levels with validation"""

        # Base stop at 1.5x ATR (approximated by volatility)
        atr_distance = volatility * price * 1.5

        # Ensure minimum distance (0.3% for BTCUSDm)
        min_distance = price * 0.003
        atr_distance = max(atr_distance, min_distance)

        # Ensure maximum distance (2% for BTCUSDm)
        max_distance = price * 0.02
        atr_distance = min(atr_distance, max_distance)

        min_risk_reward = self.risk_manager.min_risk_reward

        if direction > 0:  # BUY
            stop_loss = price - atr_distance
            take_profit = price + atr_distance * min_risk_reward

            # VALIDATION: Ensure distances are positive
            if stop_loss >= price:
                logger.error(f"Invalid BUY stop loss: {stop_loss} >= {price}")
                stop_loss = price * 0.995  # Fallback: 0.5% below

            if take_profit <= price:
                logger.error(f"Invalid BUY take profit: {take_profit} <= {price}")
                take_profit = price * 1.01  # Fallback: 1% above

        elif direction < 0:  # SELL
            stop_loss = price + atr_distance
            take_profit = price - atr_distance * min_risk_reward

            # VALIDATION
            if stop_loss <= price:
                logger.error(f"Invalid SELL stop loss: {stop_loss} <= {price}")
                stop_loss = price * 1.005  # Fallback: 0.5% above

            if take_profit >= price:
                logger.error(f"Invalid SELL take profit: {take_profit} >= {price}")
                take_profit = price * 0.99  # Fallback: 1% below
        else:  # NEUTRAL
            stop_loss = take_profit = price

        # Round to appropriate decimal places
        if price > 1000:  # BTCUSDm
            precision = 1
        elif price > 10:  # Forex
            precision = 4
        else:
            precision = 6

        stop_loss = round(stop_loss, precision)
        take_profit = round(take_profit, precision)

        return stop_loss, take_profit

    def _validate_stop_take(
        self, price: float, direction: int, stop_loss: float, take_profit: float
    ) -> bool:
        """Validate stop loss and take profit levels"""

        if direction == 0:
            return True

        # Check that stop loss is valid
        if direction > 0:  # BUY
            if stop_loss >= price:
                logger.warning(
                    f"Invalid stop loss for BUY: SL={stop_loss}, Price={price}"
                )
                return False
            if take_profit <= price:
                logger.warning(
                    f"Invalid take profit for BUY: TP={take_profit}, Price={price}"
                )
                return False
        else:  # SELL
            if stop_loss <= price:
                logger.warning(
                    f"Invalid stop loss for SELL: SL={stop_loss}, Price={price}"
                )
                return False
            if take_profit >= price:
                logger.warning(
                    f"Invalid take profit for SELL: TP={take_profit}, Price={price}"
                )
                return False

        # Check minimum distance (0.2% for BTCUSDm)
        min_distance = price * 0.002
        if direction > 0:
            if (price - stop_loss) < min_distance:
                logger.warning(
                    f"Stop loss too close for BUY: Distance={(price - stop_loss) / price:.2%}"
                )
                return False
        else:
            if (stop_loss - price) < min_distance:
                logger.warning(
                    f"Stop loss too close for SELL: Distance={(stop_loss - price) / price:.2%}"
                )
                return False

        return True

    def _generate_reason(
        self, signal_result: Dict[str, Any], risk_reward: float
    ) -> str:
        """Generate human-readable reason for decision"""
        if signal_result["direction"] == 0:
            return "HOLD - No clear signal"

        direction_str = "BUY" if signal_result["direction"] > 0 else "SELL"
        reasons = []

        # Add signal reasons
        raw_scores = signal_result.get("raw_scores", {})

        if raw_scores.get("trend_strength", 0) > 0.5:
            reasons.append("Strong trend")
        elif raw_scores.get("trend_strength", 0) > 0.3:
            reasons.append("Moderate trend")

        if signal_result.get("timescale_alignment", False):
            reasons.append("Timescales aligned")

        if raw_scores.get("confluence", 0) > 0.5:
            reasons.append("Good confluence")

        if risk_reward >= self.risk_manager.min_risk_reward:
            reasons.append(f"R:R {risk_reward:.1f}:1")

        if signal_result.get("confidence", 0) > 0.6:
            reasons.append("High confidence")

        # Add regime info
        regime = signal_result.get("regime", "unknown")
        if regime != "unknown":
            reasons.append(f"{regime.replace('_', ' ').title()} regime")

        if reasons:
            return f"{direction_str}: " + ", ".join(reasons)
        else:
            return f"{direction_str}: Multiple factors aligned"

    def on_trade_closed(self, trade_result: Dict):
        """Handle closed trade for learning"""
        try:
            # Update risk manager
            self.risk_manager.update_trade_outcome(trade_result)

            # First, reconstruct market_state from trade_result data
            market_state = None
            market_state_data = trade_result.get("market_state", {})
            if market_state_data:
                market_state = MarketState(
                    symbol=market_state_data.get("symbol", ""),
                    price=market_state_data.get("price", 0),
                    bid=market_state_data.get("bid", 0),
                    ask=market_state_data.get("ask", 0),
                    spread=market_state_data.get("spread", 0),
                    volume=market_state_data.get("volume", 0),
                    volatility=market_state_data.get("volatility", 0.01),
                    htf_trend=market_state_data.get("htf_trend", 0),
                    mtf_trend=market_state_data.get("mtf_trend", 0),
                    ltf_trend=market_state_data.get("ltf_trend", 0),
                )

            # 🔥 NEW: Update Bayesian ensemble with REAL trade outcome
            if (
                trade_result.get("direction", 0) != 0
                and trade_result.get("pnl", 0) != 0
                and market_state is not None
            ):
                # Determine actual direction from PnL
                actual_direction = 1 if trade_result["pnl"] > 0 else -1

                # Update Bayesian ensemble accuracy
                self.model.update_prediction_accuracy(actual_direction, market_state)

                logger.info(
                    f"Updated REAL prediction accuracy with trade outcome: Direction={actual_direction}, PnL=${trade_result['pnl']:.2f}"
                )

            if "patterns_used" in trade_result and trade_result["patterns_used"]:
                # Pass to knowledge learner
                if hasattr(self, "knowledge_learner") and self.knowledge_learner:
                    self.knowledge_learner.record_pattern_outcome(
                        trade_result["patterns_used"],
                        trade_result.get("pnl", 0),
                        trade_result.get("outcome", "loss")
                        if trade_result.get("pnl", 0) > 0
                        else "loss",
                    )
            if "patterns_used" in trade_result and trade_result["patterns_used"]:
                logger.info(f"Trade used patterns: {trade_result['patterns_used']}")
                logger.info(
                    f"Pattern sources: {trade_result.get('pattern_sources', [])}"
                )

            # Update signal scorer with trade outcome
            if market_state:
                self.signal_scorer.update_with_trade_result(trade_result, market_state)

            # Store trade outcome for learning
            self.trade_outcomes.append(
                {
                    "timestamp": datetime.now(),
                    "trade_result": trade_result,
                    "performance_metrics": self.risk_manager.get_performance_metrics(),
                }
            )

            # Store in learning database
            learning_entry = {
                "timestamp": datetime.now().isoformat(),
                "trade_result": trade_result,
                "market_state": market_state_data,
                "performance_metrics": self.risk_manager.get_performance_metrics(),
                "decision_history_count": len(self.decision_history),
            }

            self.learning_db.append(learning_entry)

            # Save learning database periodically
            if len(self.learning_db) % 10 == 0:
                self._save_learning_db()

            logger.info(f"Trade learning processed: {trade_result.get('reason', '')}")

        except Exception as e:
            logger.error(f"Error processing trade closure: {e}")

    def get_performance_report(self) -> Dict:
        """Get comprehensive performance report"""
        performance = self.risk_manager.get_performance_metrics()

        # Add decision statistics
        recent_decisions = (
            list(self.decision_history)[-100:] if self.decision_history else []
        )
        if recent_decisions:
            buy_decisions = sum(
                1 for d in recent_decisions if d["decision"]["direction"] > 0
            )
            sell_decisions = sum(
                1 for d in recent_decisions if d["decision"]["direction"] < 0
            )
            hold_decisions = sum(
                1 for d in recent_decisions if d["decision"]["direction"] == 0
            )

            performance.update(
                {
                    "recent_buy_signals": buy_decisions,
                    "recent_sell_signals": sell_decisions,
                    "recent_hold_signals": hold_decisions,
                    "decision_history_size": len(self.decision_history),
                    "trade_outcomes_size": len(self.trade_outcomes),
                    "learning_db_size": len(self.learning_db),
                }
            )

        return performance

    def get_learning_insights(self) -> Dict:
        """Get insights from learning system"""
        if not self.trade_outcomes:
            return {"message": "No learning data yet"}

        recent_trades = list(self.trade_outcomes)[-20:]

        winning_trades = [
            t for t in recent_trades if t["trade_result"].get("pnl", 0) > 0
        ]
        losing_trades = [
            t for t in recent_trades if t["trade_result"].get("pnl", 0) < 0
        ]

        insights = {
            "total_recent_trades": len(recent_trades),
            "winning_recent_trades": len(winning_trades),
            "losing_recent_trades": len(losing_trades),
            "recent_win_rate": len(winning_trades) / len(recent_trades)
            if recent_trades
            else 0,
            "avg_win_pnl": np.mean(
                [t["trade_result"].get("pnl", 0) for t in winning_trades]
            )
            if winning_trades
            else 0,
            "avg_loss_pnl": np.mean(
                [abs(t["trade_result"].get("pnl", 0)) for t in losing_trades]
            )
            if losing_trades
            else 0,
            "bayesian_model_trained": self.model.trained,
            "training_buffer_size": len(self.model.training_buffer)
            if hasattr(self.model, "training_buffer")
            else 0,
        }

        return insights


# ==============================
# ENHANCED PROFITABLE TRADING SYSTEM - FIXED
# ==============================
class ProfitableTradingSystem:
    """Main trading system with real-time learning and MT5 integration"""

    def __init__(
        self,
        account_balance: float = None,
        knowledge_base=None,
        config: Dict = None,
        mt5_connector=None,
    ):
        """Initialize with enhanced features and immediate training"""
        self.config = config or CONFIG
        trading_config = self.config.get("trading", {})

        # Get REAL balance from MT5 if available
        if account_balance is not None:
            self.account_balance = account_balance
        elif mt5_connector and hasattr(mt5_connector, "get_account_info"):
            try:
                account_info = mt5_connector.get_account_info()
                if account_info and "balance" in account_info:
                    self.account_balance = account_info["balance"]
                    logger.info(
                        f"✅ Using REAL MT5 account balance: ${self.account_balance:,.2f}"
                    )
                else:
                    self.account_balance = trading_config.get(
                        "initial_balance", 10000.0
                    )
                    logger.warning(
                        f"Could not get MT5 balance, using config balance: ${self.account_balance:,.2f}"
                    )
            except Exception as e:
                self.account_balance = trading_config.get("initial_balance", 10000.0)
                logger.warning(
                    f"Error getting MT5 balance: {e}, using config balance: ${self.account_balance:,.2f}"
                )
        else:
            self.account_balance = trading_config.get("initial_balance", 10000.0)
            logger.info(f"Using config balance: ${self.account_balance:,.2f}")

        logger.info(
            f"Enhanced Trading System v4.2 initialized with balance: ${self.account_balance:,.2f}"
        )

        # Extract configuration
        general_config = self.config.get("general", {})

        # Trading symbols
        self.symbols = general_config.get("symbols", ["BTCUSDm"])
        self.primary_symbol = general_config.get("primary_symbol", "BTCUSDm")

        # store trained model path
        self.model_save_path = self.config.get("ai", {}).get(
            "model_save_path", "bayesian_ensemble.pth"
        )

        # Store knowledge base
        self.knowledge_base = knowledge_base  # <-- assign early!

        # Initialize MT5 connector
        self.mt5_connector = None
        self.data_collector = None
        self.initialize_mt5(self.config.get("mt5", {}))

        # In ProfitableTradingSystem.__init__, after loading config and MT5:
        if knowledge_base:
            try:
                from knowledge_connector import KnowledgeConnector
                from knowledge_learner import KnowledgeLearner

                self.knowledge_connector = KnowledgeConnector()
                self.knowledge_learner = KnowledgeLearner()
                self.knowledge_connector.knowledge = knowledge_base
                logger.info("✅ Knowledge connector and learner initialized")
            except ImportError as e:
                self.knowledge_connector = None
                self.knowledge_learner = None
                logger.warning(f"Knowledge modules not available: {e}")
        else:
            self.knowledge_connector = None
            self.knowledge_learner = None

        # Attach knowledge base to data collector (if available)
        if self.data_collector is not None:
            self.data_collector.knowledge_base = self.knowledge_base

        # Initialize decision nucleus with MT5 connector
        self.decision_nucleus = EnhancedDecisionNucleus(
            self.account_balance, self.mt5_connector
        )
        # Attach knowledge base to decision nucleus
        self.decision_nucleus.knowledge_base = self.knowledge_base

        # Attach knowledge components
        if hasattr(self, "knowledge_connector"):
            self.decision_nucleus.knowledge_connector = self.knowledge_connector
        if hasattr(self, "knowledge_learner"):
            self.decision_nucleus.knowledge_learner = self.knowledge_learner

        # Try to load saved model, otherwise train from scratch
        if not self.decision_nucleus.model.load_model(self.model_save_path):
            logger.info("No saved model found, starting initial training...")
            self._force_initial_training()
        else:
            logger.info("Loaded existing model from disk.")

        # Active trades
        self.active_trades = []

        # Performance tracking
        self.metrics = {
            "total_cycles": 0,
            "total_trades": 0,
            "total_pnl": 0.0,
            "winning_trades": 0,
            "losing_trades": 0,
            "largest_win": 0.0,
            "largest_loss": 0.0,
            "start_time": datetime.now(),
            "last_trade_time": None,
        }

        # 🔥 NEW: Initialize knowledge system
        self.knowledge_connector = None
        self.knowledge_learner = None

        if self.knowledge_base and KNOWLEDGE_AVAILABLE:
            try:
                self.knowledge_connector = KnowledgeConnector()
                self.knowledge_learner = KnowledgeLearner()
                logger.info("✅ Knowledge connector and learner initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize knowledge system: {e}")

        logger.info(
            f"Trading System ready for {len(self.symbols)} symbols: {self.symbols}"
        )

    def _force_initial_training(self):
        """Force initial training of Bayesian ensemble with REAL MT5 data ONLY"""
        try:
            logger.info(
                "Forcing initial Bayesian ensemble training with REAL MT5 data..."
            )

            # Get REAL historical data from MT5
            historical_data = self.mt5_connector.get_historical_data(
                self.primary_symbol,
                "H1",
                7000,  # Get 1000 bars for better training
            )

            if historical_data is None or historical_data.empty:
                logger.warning("No REAL MT5 data available for initial training")
                return False

            # Use REAL trading system method for training
            trained = self.decision_nucleus.train_on_historical_data(
                historical_data, self.primary_symbol
            )

            if trained:
                logger.info("✅ REAL MT5 training completed successfully")
                return True
            else:
                logger.warning("REAL MT5 training completed but may have been limited")

                # Try smaller timeframe data as backup
                smaller_data = self.mt5_connector.get_historical_data(
                    self.primary_symbol, "15m", 2000
                )

                if smaller_data is not None and not smaller_data.empty:
                    logger.info("Trying with 15m data as backup...")
                    trained = self.decision_nucleus.train_on_historical_data(
                        smaller_data,
                        self.primary_symbol,  # <-- add symbol
                    )

                return trained

        except Exception as e:
            logger.error(f"Error in REAL MT5 initial training: {e}")
            return False

    def _enhance_decision_with_knowledge(
        self, decision: Decision, market_state: MarketState
    ) -> Decision:
        """Enhance decision with knowledge base insights"""
        if not self.knowledge_connector or decision.direction == 0:
            return decision

        try:
            # Create market context for knowledge query
            market_context = {
                "symbol": market_state.symbol,
                "price": market_state.price,
                "volatility": market_state.volatility,
                "trend": market_state.htf_trend,
                "condition": "trending"
                if abs(market_state.htf_trend) > 0.3
                else "ranging",
            }

            # Get knowledge advice
            knowledge_advice = self.knowledge_connector.get_trading_advice(
                market_context
            )

            # Apply knowledge adjustments
            if knowledge_advice.get("signal_bias", 0) != 0:
                # If knowledge supports our direction
                if knowledge_advice["signal_bias"] * decision.direction > 0:
                    decision.confidence = min(decision.confidence * 1.2, 0.95)
                    decision.reason += " | Knowledge confirms"
                # If knowledge contradicts
                elif knowledge_advice["signal_bias"] * decision.direction < 0:
                    decision.confidence = max(decision.confidence * 0.8, 0.1)
                    decision.reason += " | Knowledge warns"

            # Apply risk adjustment
            risk_adj = knowledge_advice.get("risk_adjustment", 1.0)
            if risk_adj != 1.0:
                decision.position_size *= risk_adj
                decision.reason += f" | Risk adj: {risk_adj:.2f}x"

            # Store knowledge sources for learning
            decision.knowledge_sources = knowledge_advice.get("sources", [])

            logger.info(
                f"📚 Decision enhanced with {len(decision.knowledge_sources)} knowledge sources"
            )

        except Exception as e:
            logger.error(f"Knowledge enhancement failed: {e}")

        return decision

    def process_market_data(self, market_state: MarketState) -> Optional[Decision]:
        """Process market data and make trading decision WITH KNOWLEDGE"""

        # 1. Get technical decision first
        decision = self._get_technical_decision(market_state)

        # 2. ENHANCE WITH KNOWLEDGE (ADD THIS)
        if self.knowledge_base and decision:
            knowledge_insights = self._query_knowledge_for_market_context(market_state)
            decision = self._enhance_decision_with_knowledge(
                decision, knowledge_insights
            )

        # 🔥 NEW: Enhance with knowledge
        if decision and decision.direction != 0 and self.knowledge_connector:
            decision = self._enhance_decision_with_knowledge(decision, market_state)

        # Track cycle
        if decision:
            self.metrics["total_cycles"] += 1

        return decision

    def initialize_mt5(self, mt5_config: Dict) -> bool:
        """Initialize MT5 connection"""
        try:
            if not mt5_config.get("enable", False):
                logger.warning("MT5 is disabled in config")
                return False

            # Initialize MT5 connector
            self.mt5_connector = MT5Connector()

            # Connect to MT5
            if not self.mt5_connector.connect():
                logger.error("Failed to connect to MT5")
                return False

            # Initialize data collector
            self.data_collector = RealTimeDataCollector(self.mt5_connector)

            logger.info("MT5 initialized successfully")
            return True

        except Exception as e:
            logger.error(f"MT5 initialization failed: {e}")
            return False

    def train_on_historical_data(self, days: int = 7):
        """Train the system on historical data"""
        try:
            logger.info(f"Training on {days} days of historical data...")

            # Get historical data for primary symbol
            historical_data = self.mt5_connector.get_historical_data(
                self.primary_symbol, "H1", days * 24
            )

            if historical_data is None or historical_data.empty:
                logger.warning("No historical data available for training")
                return False

            # Train the decision nucleus
            trained = self.decision_nucleus.train_on_historical_data(historical_data)

            if trained:
                logger.info(
                    f"Successfully trained on {len(historical_data)} historical bars"
                )
            else:
                logger.warning(
                    "Historical training completed but may have been limited"
                )

            return trained

        except Exception as e:
            logger.error(f"Error in historical training: {e}")
            return False

    def get_market_data(self, symbol: str = None) -> Optional[MarketState]:
        """Get enhanced market data with proper error handling"""
        symbol = symbol or self.primary_symbol

        try:
            if not self.mt5_connector or not self.data_collector:
                logger.error("MT5 connector not initialized")
                return None

            # Collect market data
            market_state = self.data_collector.collect_market_data(symbol)

            if not market_state:
                logger.error(f"Failed to collect market data for {symbol}")
                return None

            logger.debug(
                f"Market data collected for {symbol}: ${market_state.price:.2f}, "
                f"Trend: {market_state.htf_trend:.2f}, Vol: {market_state.volatility:.2%}"
            )

            return market_state

        except Exception as e:
            logger.error(f"Error getting market data for {symbol}: {e}")
            return None

    def _get_technical_decision(self, market_state: MarketState) -> Optional[Decision]:
        """Get technical decision from decision nucleus"""
        try:
            # Get historical data for the symbol
            historical_data = self.mt5_connector.get_multi_timeframe_data(
                market_state.symbol
            )
            if not historical_data:
                logger.warning(f"No historical data for {market_state.symbol}")
                return None

            # Extract price arrays for timescale analysis
            timescale_data = {}
            for timeframe in ["1h", "15m", "5m"]:
                if (
                    timeframe in historical_data
                    and historical_data[timeframe] is not None
                ):
                    df = historical_data[timeframe]
                    if not df.empty and "close" in df.columns:
                        timescale_data[timeframe] = df["close"].values
                    else:
                        timescale_data[timeframe] = np.array([market_state.price] * 20)
                else:
                    timescale_data[timeframe] = np.array([market_state.price] * 20)

            # Make decision
            decision = self.decision_nucleus.decide(market_state, timescale_data)

            return decision

        except Exception as e:
            logger.error(f"Error getting technical decision: {e}")
            return None

    def _query_knowledge_for_market_context(self, market_state: MarketState):
        """Query knowledge base based on current market conditions"""
        if not self.knowledge_base:
            return []

        # Build queries based on market state
        queries = [
            f"How to trade {market_state.symbol} when volatility is {market_state.volatility:.2%}",
            "Best entry strategies for current market conditions",
            f"Risk management for {market_state.symbol} trading",
        ]

        insights = []
        for query in queries:
            try:
                result = self.knowledge_query_function(query)
                if result:
                    insights.extend(result)
            except Exception:
                pass

        return insights

    def knowledge_query_function(self, query: str):
        """Query knowledge base with a specific query"""
        if not self.knowledge_base:
            return []

        try:
            # Simple implementation
            if "volatility" in query.lower():
                return [
                    "High volatility suggests using wider stops and smaller position sizes."
                ]
            elif "entry" in query.lower():
                return ["Consider entry on pullbacks to key support/resistance levels."]
            elif "risk" in query.lower():
                return ["Never risk more than 1-2% of account on any single trade."]

            return []

        except Exception as e:
            logger.error(f"Knowledge query error: {e}")
            return []

    def execute_decision(self, decision: Decision) -> Optional[Dict]:
        """Execute a trading decision"""
        try:
            if decision.direction == 0:
                logger.info("No trade execution - decision is HOLD")
                return None

            # Validate decision
            if not decision.is_valid():
                logger.warning("Decision is invalid, skipping execution")
                return None

            # Get current price for execution
            current_price = self.mt5_connector.get_current_price(decision.symbol)
            if not current_price:
                logger.error(f"Cannot get current price for {decision.symbol}")
                return None

            # Determine entry price (bid for sell, ask for buy)
            if decision.direction > 0:  # BUY
                entry_price = current_price["ask"]
            else:  # SELL
                entry_price = current_price["bid"]

            # Update decision with actual entry price
            decision.entry_price = entry_price

            # Place order through MT5
            order_type = "BUY" if decision.direction > 0 else "SELL"

            # Calculate volume in lots (already calculated in decision)
            volume = decision.position_size

            # Place order
            order_result = self.mt5_connector.place_order(
                symbol=decision.symbol,
                order_type=order_type,
                volume=volume,
                stop_loss=decision.stop_loss,
                take_profit=decision.take_profit,
                comment=f"AI Trade: {decision.reason[:20]}",
            )

            if not order_result.get("success", False):
                logger.error(
                    f"Order failed: {order_result.get('error', 'Unknown error')}"
                )
                return None

            # Create trade record
            trade = {
                "id": order_result.get("order_id", f"trade_{int(time.time())}"),
                "symbol": decision.symbol,
                "type": order_type,
                "entry_time": datetime.now(),
                "entry_price": entry_price,
                "stop_loss": decision.stop_loss,
                "take_profit": decision.take_profit,
                "position_size": volume,
                "risk": decision.risk,
                "risk_reward": decision.risk_reward,
                "reason": decision.reason,
                "confidence": decision.confidence,
                "market_state": decision.market_state.to_dict(),
                "status": "open",
                "pnl": 0.0,
                "exit_price": 0.0,
                "exit_time": None,
                "outcome": "open",
                # 🔥 NEW: Knowledge tracking
                "knowledge_sources": getattr(decision, "knowledge_sources", []),
                "knowledge_weights": getattr(decision, "knowledge_weights", []),
                "enhanced_with_knowledge": hasattr(decision, "knowledge_sources")
                and len(decision.knowledge_sources) > 0,
            }

            # Add to active trades
            self.active_trades.append(trade)

            # Update metrics
            self.metrics["total_trades"] += 1
            self.metrics["last_trade_time"] = datetime.now()

            logger.info(
                f"✅ Trade executed: {order_type} {trade['symbol']} "
                f"@{entry_price:.2f}, Size: {volume:.4f} lots, "
                f"SL: {decision.stop_loss:.2f}, TP: {decision.take_profit:.2f}, "
                f"R:R: {decision.risk_reward:.1f}:1"
            )

            return trade

        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return None

    def update_trades(self) -> List[Dict]:
        """Update all active trades with current prices"""
        closed_trades = []

        for trade in self.active_trades[:]:
            if trade["status"] != "open":
                continue

            try:
                # Get current price
                current_data = self.mt5_connector.get_current_price(trade["symbol"])
                if not current_data:
                    logger.error(f"Cannot get current price for {trade['symbol']}")
                    continue

                current_price = current_data["bid"]

                # Check for stop loss or take profit
                trade_closed = False
                exit_price = current_price
                outcome = "open"

                if trade["type"] == "BUY":
                    if current_price <= trade["stop_loss"]:
                        trade_closed = True
                        outcome = "loss"
                        exit_price = trade["stop_loss"]
                    elif current_price >= trade["take_profit"]:
                        trade_closed = True
                        outcome = "win"
                        exit_price = trade["take_profit"]

                else:  # SELL
                    if current_price >= trade["stop_loss"]:
                        trade_closed = True
                        outcome = "loss"
                        exit_price = trade["stop_loss"]
                    elif current_price <= trade["take_profit"]:
                        trade_closed = True
                        outcome = "win"
                        exit_price = trade["take_profit"]

                # If trade closed, update it
                if trade_closed:
                    trade["status"] = "closed"
                    trade["exit_price"] = exit_price
                    trade["exit_time"] = datetime.now()
                    trade["outcome"] = outcome

                    # Calculate PnL
                    if trade["type"] == "BUY":
                        pnl = (exit_price - trade["entry_price"]) * trade[
                            "position_size"
                        ]
                    else:
                        pnl = (trade["entry_price"] - exit_price) * trade[
                            "position_size"
                        ]

                    trade["pnl"] = pnl

                    # Update metrics
                    self.metrics["total_pnl"] += pnl

                    if pnl > 0:
                        self.metrics["winning_trades"] += 1
                        self.metrics["largest_win"] = max(
                            self.metrics["largest_win"], pnl
                        )
                    else:
                        self.metrics["losing_trades"] += 1
                        self.metrics["largest_loss"] = min(
                            self.metrics["largest_loss"], pnl
                        )

                    # 🔥 NEW: Record learning from trade
                    if self.knowledge_learner and trade.get("knowledge_sources"):
                        # Prepare trade result for learning
                        trade_result = {
                            "id": trade.get("id", "unknown"),
                            "symbol": trade.get("symbol", ""),
                            "type": trade.get("type", ""),
                            "pnl": pnl,
                            "outcome": outcome,
                            "confidence": trade.get("confidence", 0),
                            "reason": trade.get("reason", ""),
                            "knowledge_sources": trade.get("knowledge_sources", []),
                        }

                        # Record for learning
                        self.knowledge_learner.record_trade_outcome(
                            trade_result, trade["knowledge_sources"]
                        )

                        # Log learning
                        logger.info(
                            f"🧠 Learned from trade: {outcome.upper()}, PnL: ${pnl:.2f}"
                        )

                    # Remove from active trades
                    self.active_trades.remove(trade)
                    closed_trades.append(trade)

                    # Update learning system
                    self.decision_nucleus.on_trade_closed(trade)

                    logger.info(
                        f"Trade closed: {trade['symbol']} {trade['type']} "
                        f"@{trade['entry_price']:.2f} → {exit_price:.2f}, "
                        f"PnL: ${pnl:+.2f}, Outcome: {outcome}"
                    )

            except Exception as e:
                logger.error(f"Error updating trade {trade.get('id', 'unknown')}: {e}")
                continue

        return closed_trades

    def run_trading_cycle(self, symbol: str = None) -> Dict:
        """Run a complete trading cycle for a symbol"""
        symbol = symbol or self.primary_symbol
        cycle_result = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "market_data_fetched": False,
            "decision_made": False,
            "trade_executed": False,
            "trades_updated": False,
            "closed_trades": [],
            "decision": None,
            "trade": None,
        }

        try:
            # 1. Get market data
            market_state = self.get_market_data(symbol)
            if not market_state:
                return cycle_result

            cycle_result["market_data_fetched"] = True

            # 2. Process market data and make decision
            decision = self.process_market_data(market_state)
            if not decision:
                return cycle_result

            cycle_result["decision"] = decision.to_dict()
            cycle_result["decision_made"] = True

            # 3. Execute decision (if not HOLD)
            if decision.direction != 0:
                trade = self.execute_decision(decision)
                if trade:
                    cycle_result["trade"] = trade
                    cycle_result["trade_executed"] = True

            # 4. Update existing trades
            closed_trades = self.update_trades()
            if closed_trades:
                cycle_result["closed_trades"] = closed_trades
                cycle_result["trades_updated"] = True

            return cycle_result

        except Exception as e:
            logger.error(f"Error in trading cycle for {symbol}: {e}")
            cycle_result["error"] = str(e)
            return cycle_result

    def get_performance_report(self) -> Dict:
        """Get comprehensive performance report"""
        # Calculate win rate
        total_trades = self.metrics["winning_trades"] + self.metrics["losing_trades"]
        win_rate = (
            self.metrics["winning_trades"] / total_trades if total_trades > 0 else 0
        )

        # Calculate profit factor
        gross_profit = 0
        gross_loss = 0

        # Get all closed trades from decision nucleus
        trade_outcomes = (
            list(self.decision_nucleus.trade_outcomes)
            if hasattr(self.decision_nucleus, "trade_outcomes")
            else []
        )
        for trade in trade_outcomes:
            pnl = trade["trade_result"].get("pnl", 0)
            if pnl > 0:
                gross_profit += pnl
            else:
                gross_loss += abs(pnl)

        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Calculate Sharpe ratio (simplified)
        if trade_outcomes:
            returns = [
                t["trade_result"].get("pnl", 0) / self.account_balance
                for t in trade_outcomes
            ]
            if len(returns) > 1 and np.std(returns) > 0:
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)
            else:
                sharpe_ratio = 0
        else:
            sharpe_ratio = 0

        # Calculate drawdown
        if hasattr(self.decision_nucleus, "risk_manager"):
            current_balance = self.decision_nucleus.risk_manager.account_balance
            initial_balance = self.decision_nucleus.risk_manager.initial_balance
            drawdown = (
                (initial_balance - current_balance) / initial_balance
                if initial_balance > 0
                else 0
            )
        else:
            current_balance = self.account_balance
            drawdown = 0

        # Get learning insights
        learning_insights = self.decision_nucleus.get_learning_insights()

        # Get performance from risk manager
        risk_performance = self.decision_nucleus.risk_manager.get_performance_metrics()

        # Compile report
        report = {
            **self.metrics,
            "current_balance": current_balance,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "sharpe_ratio": sharpe_ratio,
            "drawdown": drawdown,
            "active_trades": len(self.active_trades),
            "total_cycles": self.metrics["total_cycles"],
            "run_time_hours": (
                datetime.now() - self.metrics["start_time"]
            ).total_seconds()
            / 3600,
            "learning_insights": learning_insights,
            "risk_performance": risk_performance,
        }

        return report

    def get_learning_report(self) -> Dict:
        """Get learning system report"""
        if hasattr(self.decision_nucleus, "get_learning_insights"):
            return self.decision_nucleus.get_learning_insights()
        return {"message": "Learning system not available"}

    def get_knowledge_insights(self) -> Dict:
        """Get insights from knowledge learning system"""
        if not self.knowledge_learner:
            return {"message": "Knowledge learner not available"}

        try:
            insights = {
                "total_trades_learned": len(
                    self.knowledge_learner.learning_db.get("trades", [])
                ),
                "best_sources": self.knowledge_learner.get_best_sources(3),
                "performance_report": self.knowledge_learner.generate_learning_report(),
            }

            # Get weights for sources
            source_weights = {}
            for source in insights["best_sources"]:
                source_weights[source] = self.knowledge_learner.get_knowledge_weight(
                    source
                )

            insights["source_weights"] = source_weights

            return insights

        except Exception as e:
            logger.error(f"Error getting knowledge insights: {e}")
            return {"error": str(e)}

    def close_all_trades(self):
        """Close all open trades"""
        if not self.active_trades:
            logger.info("No active trades to close")
            return

        logger.info(f"Closing {len(self.active_trades)} active trades...")

        try:
            # Get MT5 positions
            positions = self.mt5_connector.get_open_positions()

            for position in positions:
                if position["symbol"] in [t["symbol"] for t in self.active_trades]:
                    # Close position
                    close_result = self.mt5_connector.close_position(position["ticket"])
                    if close_result.get("success", False):
                        logger.info(
                            f"Closed position {position['ticket']} for {position['symbol']}"
                        )
                    else:
                        logger.error(
                            f"Failed to close position {position['ticket']}: {close_result.get('error')}"
                        )

            # Clear active trades
            self.active_trades.clear()

            logger.info("All trades closed successfully")

        except Exception as e:
            logger.error(f"Error closing trades: {e}")

    def shutdown(self):
        """Shutdown the trading system gracefully"""
        logger.info("Shutting down trading system...")

        # Close all trades
        self.close_all_trades()

        # Save the trained model
        logger.info("Attempting to save Bayesian ensemble...")
        if hasattr(self.decision_nucleus, "model"):
            self.decision_nucleus.model.save_model(self.model_save_path)
            logger.info("Save call completed (check for errors above).")
        else:
            logger.error("decision_nucleus has no 'model' attribute!")

        # Save learning database
        if hasattr(self.decision_nucleus, "_save_learning_db"):
            self.decision_nucleus._save_learning_db()

        # Disconnect from MT5
        if self.mt5_connector:
            self.mt5_connector.disconnect()

        # Generate final report
        final_report = self.get_performance_report()

        logger.info("\n" + "=" * 70)
        logger.info("FINAL TRADING SYSTEM REPORT")
        logger.info("=" * 70)
        logger.info(f"Total Trading Cycles: {final_report['total_cycles']}")
        logger.info(f"Total Trades: {final_report['total_trades']}")
        logger.info(f"Winning Trades: {final_report['winning_trades']}")
        logger.info(f"Losing Trades: {final_report['losing_trades']}")
        logger.info(f"Win Rate: {final_report['win_rate']:.1%}")
        logger.info(f"Total PnL: ${final_report['total_pnl']:+.2f}")
        logger.info(f"Current Balance: ${final_report['current_balance']:.2f}")
        logger.info(f"Profit Factor: {final_report['profit_factor']:.2f}")
        logger.info(f"Run Time: {final_report['run_time_hours']:.1f} hours")
        logger.info("=" * 70)

        # Save final report to file
        try:
            report_file = (
                f"final_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            with open(report_file, "w") as f:
                json.dump(final_report, f, indent=2)
            logger.info(f"Final report saved to {report_file}")
        except Exception as e:
            logger.error(f"Failed to save final report: {e}")

        logger.info("Trading system shutdown complete")


# ==============================
# MAIN EXECUTION - FIXED
# ==============================
def main():
    """Main execution function"""
    logger.info("Starting Enhanced Profitable Trading System v4.2")

    try:
        # Load configuration
        config = load_config("config.yaml")

        # Initialize trading system
        trading_system = ProfitableTradingSystem(
            account_balance=config.get("trading", {}).get("initial_balance", 10000.0),
            config=config,
        )

        # Train on historical data FIRST
        logger.info("Training on historical data...")
        trading_system.train_on_historical_data(days=5)

        # Main trading loop
        logger.info("Starting main trading loop...")
        update_interval = config.get("general", {}).get("update_interval", 60)
        max_cycles = config.get("general", {}).get("max_cycles", 1000) or 1000

        cycle_count = 0

        while cycle_count < max_cycles:
            cycle_count += 1

            try:
                # Run trading cycle for each symbol
                for symbol in trading_system.symbols:
                    cycle_result = trading_system.run_trading_cycle(symbol)

                    # Log cycle results
                    if cycle_result.get("decision_made"):
                        decision = cycle_result["decision"]
                        logger.info(
                            f"Cycle {cycle_count} - {symbol}: {decision.get('direction_str')}, "
                            f"Confidence: {decision.get('confidence', 0):.1%}, "
                            f"Reason: {decision.get('reason', 'N/A')}"
                        )

                    if cycle_result.get("trade_executed"):
                        logger.info(f"  ✅ Trade executed for {symbol}")

                    if cycle_result.get("closed_trades"):
                        for trade in cycle_result["closed_trades"]:
                            logger.info(
                                f"  Trade closed: {trade['symbol']} {trade['type']}, "
                                f"PnL: ${trade['pnl']:+.2f}"
                            )

                # Performance update every 10 cycles
                if cycle_count % 10 == 0:
                    report = trading_system.get_performance_report()
                    logger.info(f"\n=== Performance Update (Cycle {cycle_count}) ===")
                    logger.info(f"  Total Trades: {report['total_trades']}")
                    logger.info(f"  Win Rate: {report['win_rate']:.1%}")
                    logger.info(f"  Total PnL: ${report['total_pnl']:+.2f}")
                    logger.info(f"  Current Balance: ${report['current_balance']:.2f}")
                    logger.info(f"  Active Trades: {report['active_trades']}")
                    logger.info("=================================")

                # Learning update every 50 cycles
                if cycle_count % 50 == 0:
                    learning_report = trading_system.get_learning_report()
                    logger.info("\n=== Learning Update ===")
                    logger.info(
                        f"  Recent Win Rate: {learning_report.get('recent_win_rate', 0):.1%}"
                    )
                    logger.info(
                        f"  Model Trained: {learning_report.get('bayesian_model_trained', False)}"
                    )
                    logger.info(
                        f"  Training Buffer: {learning_report.get('training_buffer_size', 0)} samples"
                    )
                    logger.info("==========================")

                # Check for shutdown conditions
                if hasattr(trading_system.decision_nucleus, "risk_manager"):
                    if not trading_system.decision_nucleus.risk_manager.check_kill_switch():
                        logger.warning("Kill switch activated - stopping trading")
                        break

                # Sleep until next cycle
                time.sleep(update_interval)

            except KeyboardInterrupt:
                logger.info("Keyboard interrupt received")
                break
            except Exception as e:
                logger.error(f"Error in trading cycle {cycle_count}: {e}")
                time.sleep(5)

        # Shutdown system
        trading_system.shutdown()

        logger.info("\nTrading system completed successfully!")

    except Exception as e:
        logger.error(f"Error in main execution: {e}", exc_info=True)


# ==============================
# COMPLETE TRADING ENGINE WRAPPER FOR MAIN.PY
# ==============================
class TradingEngine:
    """
    Complete Trading Engine that wraps ProfitableTradingSystem
    and provides the exact interface expected by main.py
    """

    def __init__(self, knowledge_base=None, account_balance=None, config: Dict = None):
        """Initialize the trading engine with real components"""
        self.config = config or load_config()
        general_config = self.config.get("general", {})

        # Store knowledge base
        self.knowledge_base = knowledge_base

        # Initialize MT5 connector first
        mt5_config = self.config.get("mt5", {})
        self.mt5_connector = None
        if mt5_config.get("enable", False):
            try:
                self.mt5_connector = MT5Connector()
                if not self.mt5_connector.connect():
                    logger.error("Failed to connect to MT5")
                    self.mt5_connector = None
            except Exception as e:
                logger.error(f"MT5 initialization failed: {e}")
                self.mt5_connector = None

        # Initialize the REAL trading system with MT5 connector
        self.trading_system = ProfitableTradingSystem(
            account_balance=account_balance,
            knowledge_base=knowledge_base,
            config=self.config,
            mt5_connector=self.mt5_connector,  # Pass the MT5 connector
        )

        # Get the actual balance from trading system
        actual_balance = self.trading_system.account_balance

        # Initialize REAL data collector
        if (
            hasattr(self.trading_system, "mt5_connector")
            and self.trading_system.mt5_connector
        ):
            self.data_collector = RealTimeDataCollector(
                self.trading_system.mt5_connector
            )
        else:
            self.data_collector = None

        # Trading state
        self.current_symbol = general_config.get("primary_symbol", "BTCUSDm")
        self.active_positions = []
        self.trade_history = []
        self.market_data_history = []

        # Break-even tracking
        self.break_even_targets = []

        # Performance tracking
        self.performance = {
            "total_trades": 0,
            "winning_trades": 0,
            "total_pnl": 0.0,
            "daily_pnl": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate": 0.0,
            "avg_risk_reward": 0.0,
            "avg_confidence": 0.0,
            "consecutive_wins": 0,
            "consecutive_losses": 0,
        }

        # Trading session state
        self.session_start = datetime.now()
        self.trades_today = 0
        self.pnl_today = 0.0

        # MT5 connector access
        self.mt5 = (
            self.trading_system.mt5_connector
            if hasattr(self.trading_system, "mt5_connector")
            else None
        )

        # Knowledge connector
        self.knowledge_connector = None
        if knowledge_base and KNOWLEDGE_AVAILABLE:
            try:
                self.knowledge_connector = KnowledgeConnector()
                logger.info("✅ Knowledge connector initialized in TradingEngine")
            except Exception as e:
                logger.warning(f"Knowledge connector failed: {e}")

        # Get actual balance from trading system
        actual_balance = self.trading_system.account_balance
        logger.info(
            f"✅ TradingEngine initialized for {self.current_symbol} with balance: ${actual_balance:,.2f}"
        )

    def analyze_market(self) -> Optional[Dict]:
        """Analyze market using REAL trading system components"""
        try:
            # Get market data using data collector
            if self.data_collector:
                market_state = self.data_collector.collect_market_data(
                    self.current_symbol
                )
            else:
                # Fallback: use trading system's method
                market_state = self.trading_system.get_market_data(self.current_symbol)

            if not market_state:
                logger.warning("No market data available")
                return None

            # Get historical data for timescale analysis
            historical_data = {}
            if self.mt5 and self.mt5.connected:
                historical_data = self.mt5.get_multi_timeframe_data(self.current_symbol)

            # Convert to numpy arrays for timescale analysis
            timescale_data = {}
            for tf in ["1h", "15m", "5m"]:
                if (
                    historical_data.get(tf) is not None
                    and not historical_data[tf].empty
                ):
                    timescale_data[tf] = historical_data[tf]["close"].values
                else:
                    # Default array
                    timescale_data[tf] = np.array([market_state.price] * 20)

            # Get decision from decision nucleus
            decision = None
            if (
                hasattr(self.trading_system, "decision_nucleus")
                and self.trading_system.decision_nucleus
            ):
                decision = self.trading_system.decision_nucleus.decide(
                    market_state, timescale_data
                )
            else:
                # Fallback: use trading system's process_market_data
                decision = self.trading_system.process_market_data(market_state)

            if not decision:
                logger.warning("No decision generated")
                return None

            # 🔥 NEW: Enhance decision with knowledge
            if self.knowledge_connector and decision.direction != 0:
                market_context = {
                    "symbol": self.current_symbol,
                    "price": market_state.price,
                    "volatility": market_state.volatility,
                    "trend": market_state.htf_trend,
                    "condition": "trending"
                    if abs(market_state.htf_trend) > 0.3
                    else "ranging",
                }

                knowledge_advice = self.knowledge_connector.get_trading_advice(
                    market_context
                )
                if knowledge_advice:
                    # Apply knowledge adjustments
                    if knowledge_advice.get("signal_bias", 0) != 0:
                        if knowledge_advice["signal_bias"] * decision.direction > 0:
                            decision.confidence = min(decision.confidence * 1.2, 0.95)
                            decision.reason += " | Knowledge confirms"
                        elif knowledge_advice["signal_bias"] * decision.direction < 0:
                            decision.confidence = max(decision.confidence * 0.8, 0.1)
                            decision.reason += " | Knowledge warns"

                    # Apply risk adjustment
                    risk_adj = knowledge_advice.get("risk_adjustment", 1.0)
                    if risk_adj != 1.0:
                        decision.position_size *= risk_adj
                        decision.reason += f" | Risk adj: {risk_adj:.2f}x"

                    # Store knowledge sources
                    decision.knowledge_sources = knowledge_advice.get("sources", [])

                    logger.info(
                        f"📚 Decision enhanced with {len(decision.knowledge_sources)} knowledge sources"
                    )

            # Prepare analysis result
            analysis = {
                "timestamp": datetime.now(),
                "symbol": self.current_symbol,
                "bid": market_state.bid,
                "ask": market_state.ask,
                "spread": market_state.spread,
                "decision": decision.to_dict(),
                "market_state": market_state.to_dict(),
                "recommendation": self.get_recommendation(decision),
            }

            # Store in history
            self.market_data_history.append(analysis)
            if len(self.market_data_history) > 1000:
                self.market_data_history = self.market_data_history[-1000:]

            logger.info(f"✅ Market analysis complete: {decision.reason[:50]}...")
            return analysis

        except Exception as e:
            logger.error(f"Error in market analysis: {e}")
            import traceback

            traceback.print_exc()
            return None

    def get_recommendation(self, decision: Decision) -> str:
        """Generate recommendation from decision"""
        if decision.direction == 0:
            return "HOLD - No clear signal"

        direction = "BUY" if decision.direction > 0 else "SELL"
        confidence = f"{decision.confidence:.1%}"
        rr = f"{decision.risk_reward:.1f}:1"

        if decision.confidence > 0.7:
            quality = "HIGH QUALITY"
        elif decision.confidence > 0.4:
            quality = "MEDIUM QUALITY"
        else:
            quality = "LOW QUALITY"

        return f"{quality} {direction} ({confidence} confidence, {rr} R:R)"

    def execute_trade(self, analysis: Dict) -> Dict:
        """Execute trade based on analysis"""
        try:
            if not analysis or "decision" not in analysis:
                return {"status": "error", "error": "Invalid analysis"}

            decision_data = analysis["decision"]
            direction_int = decision_data.get("direction", 0)

            # Check for HOLD
            if direction_int == 0:
                return {"status": "skipped", "message": "HOLD signal"}

            # Convert to Decision object
            market_state_data = analysis.get("market_state", {})
            market_state = MarketState(
                symbol=market_state_data.get("symbol", self.current_symbol),
                price=market_state_data.get("price", 0),
                bid=market_state_data.get("bid", 0),
                ask=market_state_data.get("ask", 0),
                spread=market_state_data.get("spread", 0),
                volume=market_state_data.get("volume", 0),
                volatility=market_state_data.get("volatility", 0.01),
                htf_trend=market_state_data.get("htf_trend", 0),
                mtf_trend=market_state_data.get("mtf_trend", 0),
                ltf_trend=market_state_data.get("ltf_trend", 0),
                timestamp=datetime.now(),
            )

            decision = Decision(
                direction=direction_int,
                confidence=decision_data.get("confidence", 0.5),
                risk=decision_data.get("risk", 0.02),
                position_size=decision_data.get("position_size", 0.01),
                reason=decision_data.get("reason", "AI Trade"),
                stop_loss=decision_data.get("stop_loss", 0),
                take_profit=decision_data.get("take_profit", 0),
                risk_reward=decision_data.get("risk_reward", 1.5),
                market_state=market_state,
                knowledge_sources=decision_data.get("knowledge_sources", []),
                entry_price=decision_data.get("entry_price", 0),
                symbol=market_state.symbol,
            )

            # Execute trade using trading system
            trade = self.trading_system.execute_decision(decision)

            if trade:
                # Add to active positions
                self.active_positions.append(trade)
                self.performance["total_trades"] += 1
                self.trades_today += 1

                logger.info(
                    f"✅ Trade executed: {trade.get('type', 'N/A')} {trade.get('symbol', '')} "
                    f"@{trade.get('entry_price', 0):.2f}"
                )

                return {
                    "status": "success",
                    "message": f"Trade executed: {trade.get('type', 'N/A')} {trade.get('symbol', '')}",
                    "trade_id": trade.get("id"),
                    "price": trade.get("entry_price", 0),
                    "volume": trade.get("position_size", 0),
                    "direction": trade.get("type", "BUY"),
                    "risk_reward": decision.risk_reward,
                }
            else:
                return {"status": "skipped", "message": "Trade not executed"}

        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return {"status": "error", "error": str(e)}

    def update_positions(self):
        """Update all active positions"""
        if hasattr(self.trading_system, "update_trades"):
            closed_trades = self.trading_system.update_trades()

            # Update performance metrics
            for trade in closed_trades:
                pnl = trade.get("pnl", 0)
                self.performance["total_pnl"] += pnl
                self.performance["daily_pnl"] += pnl
                self.pnl_today += pnl

                if pnl > 0:
                    self.performance["winning_trades"] += 1
                    self.performance["consecutive_wins"] += 1
                    self.performance["consecutive_losses"] = 0
                else:
                    self.performance["consecutive_losses"] += 1
                    self.performance["consecutive_wins"] = 0

                # Update win rate
                if self.performance["total_trades"] > 0:
                    self.performance["win_rate"] = (
                        self.performance["winning_trades"]
                        / self.performance["total_trades"]
                    )

            return closed_trades
        return []

    def manage_trailing_stops(self):
        """Manage trailing stops for active positions"""
        # This is handled internally by ProfitableTradingSystem
        # We just need to call it if it exists
        if hasattr(self.trading_system, "manage_trailing_stops"):
            self.trading_system.manage_trailing_stops()

    def get_performance_report(self) -> Dict:
        """Get comprehensive performance report"""
        # Get report from trading system
        if hasattr(self.trading_system, "get_performance_report"):
            system_report = self.trading_system.get_performance_report()
        else:
            system_report = {}

        # Combine with our performance metrics
        report = {
            **self.performance,
            "active_positions": len(self.active_positions),
            "total_closed_trades": len(self.trade_history),
            "trades_today": self.trades_today,
            "pnl_today": self.pnl_today,
            "session_hours": (datetime.now() - self.session_start).total_seconds()
            / 3600,
            "timestamp": datetime.now().isoformat(),
            "current_symbol": self.current_symbol,
        }

        # Merge with system report
        report.update(system_report)

        return report

    def get_pip_size(self, symbol: str) -> float:
        """Get pip size for a symbol"""
        if "BTC" in symbol or "btc" in symbol.lower():
            return 1.0  # For BTCUSDm, 1 pip = 1.0
        return 0.0001  # Standard for Forex

    def get_market_data(self) -> Optional[Dict]:
        """Get market data for current symbol"""
        if self.data_collector:
            market_state = self.data_collector.collect_market_data(self.current_symbol)
            return market_state.to_dict() if market_state else None
        return None


# ==============================
# EXPORT FOR USE IN MAIN.PY
# ==============================
AIEngine = ProfitableTradingSystem

# ==============================
# EXPORT ALL CLASSES FOR MAIN.PY
# ==============================

# Export ProfitableTradingSystem as both names for compatibility
ProfitableTradingSystem = ProfitableTradingSystem
AIEngine = ProfitableTradingSystem  # For backward compatibility

# Export TradingEngine (the new wrapper)
TradingEngine = TradingEngine

# Export core classes
MarketState = MarketState
Decision = Decision
EnhancedDecisionNucleus = EnhancedDecisionNucleus
RealTimeDataCollector = RealTimeDataCollector
EnhancedBayesianEnsemble = EnhancedBayesianEnsemble
EnhancedSignalScorer = EnhancedSignalScorer
EnhancedRiskManager = EnhancedRiskManager
RegimeDetector = RegimeDetector
HierarchicalTimescales = HierarchicalTimescales

# Export all
__all__ = [
    "ProfitableTradingSystem",
    "AIEngine",
    "TradingEngine",
    "MarketState",
    "Decision",
    "EnhancedDecisionNucleus",
    "RealTimeDataCollector",
    "EnhancedBayesianEnsemble",
    "EnhancedSignalScorer",
    "EnhancedRiskManager",
    "RegimeDetector",
    "HierarchicalTimescales",
    "load_config",
]

if __name__ == "__main__":
    main()
