"""
MT5 Trading Connector - Full Integration with MetaTrader 5
BTCUSDn Compatible Version
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import yaml
import pytz
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class MT5Connector:
    """Handles all MT5 connection and operations using real MT5 data only"""

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize MT5 connection from config.yaml

        Args:
            config_path: Path to config.yaml file
        """
        self.config = self._load_config(config_path)
        self.connected = False
        self.symbols = []
        self.timezone = pytz.UTC  # MT5 uses UTC timezone

        # Extract configuration from YAML
        self.mt5_config = self.config.get("mt5", {})
        self.general_config = self.config.get("general", {})
        self.trading_config = self.config.get("trading", {})

        # Load environment variables from .env file (if present)
        load_dotenv()

        # Override config values with environment variables if they exist
        self.login = os.getenv("MT5_LOGIN") or self.mt5_config.get("login")
        self.password = os.getenv("MT5_PASSWORD") or self.mt5_config.get("password")
        self.server = os.getenv("MT5_SERVER") or self.mt5_config.get("server")

        # MT5 connection parameters
        self.login = self.mt5_config.get("login")
        self.password = self.mt5_config.get("password")
        self.server = self.mt5_config.get("server")
        self.path = self.mt5_config.get("path")
        self.enable_mt5 = self.mt5_config.get("enable", False)

        # Trading parameters
        self.trading_symbols = self.general_config.get("symbols", ["BTCUSDm"])
        self.primary_symbol = self.general_config.get("primary_symbol", "BTCUSDm")

        # Risk management parameters
        self.initial_balance = self.trading_config.get("initial_balance", 10000.0)
        self.risk_per_trade = self.trading_config.get("risk_per_trade", 0.02)
        self.max_daily_loss = self.trading_config.get("max_daily_loss", 0.05)
        self.max_positions = self.trading_config.get("max_positions", 3)
        self.min_confidence = self.trading_config.get("min_confidence", 0.25)
        self.min_risk_reward = self.trading_config.get("min_risk_reward", 1.5)
        self.enable_stop_loss = self.trading_config.get("enable_stop_loss", True)
        self.enable_take_profit = self.trading_config.get("enable_take_profit", True)
        self.trailing_stop = self.trading_config.get("trailing_stop", False)
        self.paper_trading = self.general_config.get("paper_trading", True)

        # Default MT5 paths for different brokers
        self.default_paths = [
            r"C:\Program Files\MetaTrader 5\terminal64.exe",
            r"C:\Program Files (x86)\MetaTrader 5\terminal64.exe",
            r"C:\Program Files\MetaQuotes\Terminal\terminal64.exe",
        ]

        logger.info(
            f"MT5 Connector initialized. Trading Mode: {'Paper' if self.paper_trading else 'Live'}"
        )
        logger.info(f"Trading symbols: {self.trading_symbols}")
        logger.info(f"Primary symbol set to: {self.primary_symbol}")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            config_file = Path(config_path)
            if not config_file.exists():
                logger.warning(f"Config file not found: {config_path}")
                return {}

            with open(config_file, "r") as f:
                # Load all YAML documents and merge them
                documents = list(yaml.safe_load_all(f))
                config = {}
                for doc in documents:
                    if isinstance(doc, dict):
                        config.update(doc)

                logger.info(f"Config loaded successfully from {config_path}")
                return config

        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def connect(self) -> bool:
        """Connect to MT5 terminal using real connection"""
        if not self.enable_mt5:
            logger.warning("MT5 is disabled in config (mt5.enable: false).")
            return False

        try:
            # Initialize MT5
            if self.path and Path(self.path).exists():
                initialized = mt5.initialize(path=self.path)
            else:
                # Try to auto-initialize
                initialized = mt5.initialize()

                if not initialized:
                    # Try default paths
                    for path in self.default_paths:
                        if Path(path).exists() and mt5.initialize(path=path):
                            logger.info(f"MT5 initialized with path: {path}")
                            self.path = path
                            initialized = True
                            break

            if not initialized:
                error = mt5.last_error()
                logger.error(f"MT5 initialize failed: {error}")
                return False

            # Login to account if credentials are provided
            if self.login and self.password and self.server:
                authorized = mt5.login(
                    login=self.login, password=self.password, server=self.server
                )
                if not authorized:
                    error = mt5.last_error()
                    logger.error(f"MT5 login failed: {error}")
                    logger.error(
                        f"Login details: login={self.login}, server={self.server}"
                    )
                    mt5.shutdown()
                    return False
                logger.info(
                    f"Logged in to account {self.login} on server {self.server}"
                )
            else:
                logger.info("Connected to MT5 terminal (no login)")

            # Get account info
            account_info = mt5.account_info()
            if account_info:
                logger.info(
                    f"Account: {account_info.login}, "
                    f"Balance: {account_info.balance:.2f}, "
                    f"Equity: {account_info.equity:.2f}, "
                    f"Leverage: 1:{account_info.leverage}"
                )
            else:
                logger.warning("Could not retrieve account info")

            # Get available symbols
            all_symbols = mt5.symbols_get()
            if all_symbols:
                self.symbols = [s.name for s in all_symbols]
                logger.info(f"Available symbols from MT5: {len(self.symbols)}")

                # Verify config symbols are available
                for symbol in self.trading_symbols:
                    if symbol not in self.symbols:
                        logger.warning(f"Config symbol '{symbol}' not found in MT5")
                        # Try to select it
                        if not mt5.symbol_select(symbol, True):
                            logger.error(f"Failed to select symbol '{symbol}'")
            else:
                logger.warning("Could not retrieve symbols list")

            self.connected = True
            logger.info("MT5 connected successfully")
            return True

        except Exception as e:
            logger.error(f"MT5 connection error: {e}")
            return False

    def disconnect(self):
        """Disconnect from MT5"""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("MT5 disconnected")

    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        """Get real symbol information from MT5"""
        if not self.connected:
            logger.error("Not connected to MT5")
            return None

        # Ensure symbol is selected
        mt5.symbol_select(symbol, True)

        info = mt5.symbol_info(symbol)
        if info is None:
            logger.error(f"Symbol {symbol} not found")
            return None

        # Extract stop levels properly (they are methods, not attributes)
        stops_level_value = 0
        freeze_level_value = 0
        try:
            stops_level_value = info.stops_level()
        except Exception:
            stops_level_value = 0

        try:
            freeze_level_value = info.freeze_level()
        except Exception:
            freeze_level_value = 0

        return {
            "symbol": symbol,
            "bid": info.bid,
            "ask": info.ask,
            "spread": info.ask - info.bid,
            "point": info.point,
            "digits": info.digits,
            "trade_mode": info.trade_mode,
            "trade_contract_size": info.trade_contract_size,
            "trade_tick_size": info.trade_tick_size,
            "trade_tick_value": info.trade_tick_value,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "margin_initial": info.margin_initial,
            "margin_maintenance": info.margin_maintenance,
            "stops_level": stops_level_value,
            "freeze_level": freeze_level_value,
        }

    def get_pip_size(self, symbol: str) -> float:
        """Get pip size for a symbol"""
        symbol_info = self.get_symbol_info(symbol)
        if not symbol_info:
            # Default values
            if "BTC" in symbol:
                return 1.0  # BTCUSDm: 1 pip = $1.00
            elif "XAU" in symbol:  # Gold
                return 0.01  # XAUUSD: 1 pip = $0.01
            else:
                return 0.00010  # Forex default

        digits = symbol_info.get("digits", 2)

        if digits == 2:  # BTCUSDm, XAUUSDm
            return 1.0  # 1 pip = 1.00
        elif digits == 5:  # Forex pairs
            return 0.00010  # 1 pip = 0.00010
        elif digits == 3:  # JPY pairs
            return 0.001  # 1 pip = 0.001
        else:
            return 0.00010  # Safe default

    def get_current_price(self, symbol: str) -> Optional[Dict]:
        """Get real current price data from MT5"""
        if not self.connected:
            logger.error("Not connected to MT5")
            return None

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"Cannot get tick for {symbol}")
            return None

        # Convert timestamp to UTC datetime
        tick_time = pd.to_datetime(tick.time, unit="s", utc=True)

        return {
            "time": tick_time,
            "bid": tick.bid,
            "ask": tick.ask,
            "last": tick.last,
            "volume": tick.volume,
            "spread": tick.ask - tick.bid,
        }

    def get_historical_data(
        self, symbol: str, timeframe: str, count: int = 500
    ) -> Optional[pd.DataFrame]:
        """
        Get real historical data from MT5 – with abbreviation support.
        """
        if not self.connected:
            logger.error("Not connected to MT5")
            return None

        # Map common abbreviations to MT5 constants
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
            "W1": mt5.TIMEFRAME_W1,
            "MN1": mt5.TIMEFRAME_MN1,
        }

        # Normalize common lowercase inputs
        normalized = timeframe.upper()
        # Convert "1H" -> "H1", "5M" -> "M5", etc.
        if normalized == "1H":
            normalized = "H1"
        elif normalized == "5M":
            normalized = "M5"
        elif normalized == "15M":
            normalized = "M15"
        elif normalized == "30M":
            normalized = "M30"
        # Add others if needed

        if normalized not in tf_map:
            logger.error(
                f"Unsupported timeframe: {timeframe} (normalized to {normalized})"
            )
            return None

        mt5_timeframe = tf_map[normalized]
        rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, count)
        if rates is None or len(rates) == 0:
            logger.error(f"No data for {symbol} {timeframe}")
            return None

        df = pd.DataFrame(rates)
        # Convert time to UTC datetime
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)

        # Calculate additional features
        df["returns"] = df["close"].pct_change()
        df["volatility"] = df["returns"].rolling(20).std()
        df["volume_ma"] = df["tick_volume"].rolling(20).mean()

        return df

    def get_multi_timeframe_data(self, symbol: str = None) -> Dict[str, pd.DataFrame]:
        """Get real data for multiple timeframes"""
        symbol = symbol or self.primary_symbol
        return {
            "1h": self.get_historical_data(symbol, "H1", 200),
            "15m": self.get_historical_data(symbol, "M15", 200),
            "5m": self.get_historical_data(symbol, "M5", 200),
            "1m": self.get_historical_data(symbol, "M1", 100),
        }

    def calculate_market_state(self, symbol: str = None) -> Optional[Dict[str, Any]]:
        """Calculate comprehensive market state using real MT5 data"""
        symbol = symbol or self.primary_symbol

        # Get current price
        price_data = self.get_current_price(symbol)
        if not price_data:
            return None

        # Get historical data
        historical = self.get_multi_timeframe_data(symbol)

        # Calculate trends from real data
        trends = {}
        for tf, data in historical.items():
            if data is not None and len(data) > 20:
                close = data["close"].values
                # Linear regression trend
                x = np.arange(len(close))
                slope, _ = np.polyfit(x, close, 1)
                trends[f"{tf}_trend"] = np.tanh(slope * 100)  # Normalized

        # Calculate volatility from 5m data
        volatility = 0.01  # Default
        if historical.get("5m") is not None and not historical["5m"].empty:
            volatility = historical["5m"]["volatility"].iloc[-1]

        return {
            "symbol": symbol,
            "price": price_data["bid"],
            "bid": price_data["bid"],
            "ask": price_data["ask"],
            "spread": price_data["spread"],
            "volume": price_data.get("volume", 0),
            "volatility": volatility,
            **trends,
            "timestamp": datetime.now(self.timezone),
        }

    def place_order(
        self,
        symbol: str,
        order_type: str,
        volume: float,
        stop_loss: float = None,
        take_profit: float = None,
        comment: str = "AI Trade",
    ) -> Dict:
        """
        Place a real order in MT5 - BTCUSDm Compatible

        Args:
            symbol: Trading symbol (BTCUSDm)
            order_type: 'BUY' or 'SELL'
            volume: Order volume in lots
            stop_loss: Stop loss price
            take_profit: Take profit price
            comment: Order comment

        Returns:
            Order result dictionary
        """
        if not self.connected:
            return {"error": "Not connected to MT5"}

        # Ensure symbol is selected
        if not mt5.symbol_select(symbol, True):
            return {
                "error": f"Cannot select symbol {symbol}. Error: {mt5.last_error()}"
            }

        # Get symbol info for validation
        symbol_info = self.get_symbol_info(symbol)
        if not symbol_info:
            return {"error": f"Invalid symbol: {symbol}"}

        # Validate volume
        volume_step = symbol_info["volume_step"]
        volume = round(volume / volume_step) * volume_step
        volume = max(symbol_info["volume_min"], min(volume, symbol_info["volume_max"]))

        # Get current price for order
        current_tick = mt5.symbol_info_tick(symbol)
        if current_tick is None:
            return {"error": f"Cannot get current price for {symbol}"}

        price = current_tick.ask if order_type.upper() == "BUY" else current_tick.bid

        # Get pip size for proper validation
        digits = symbol_info.get("digits", 2)
        if digits == 2:  # BTCUSDm
            min_stop_distance = 100  # Minimum 100 pips = $100 for BTC
        elif digits == 5:  # Forex
            min_stop_distance = 10  # Minimum 10 pips
        else:
            min_stop_distance = 20  # Default

        # Calculate stop loss distance in pips
        if stop_loss is not None:
            if order_type.upper() == "BUY":
                sl_pips = (price - stop_loss) / self.get_pip_size(symbol)
                if sl_pips < min_stop_distance:
                    # Adjust to minimum
                    stop_loss = price - (min_stop_distance * self.get_pip_size(symbol))
                    logger.warning(
                        f"Stop loss too close ({sl_pips:.1f} pips). Adjusted to {min_stop_distance} pips"
                    )
            else:  # SELL
                sl_pips = (stop_loss - price) / self.get_pip_size(symbol)
                if sl_pips < min_stop_distance:
                    stop_loss = price + (min_stop_distance * self.get_pip_size(symbol))
                    logger.warning(
                        f"Stop loss too close ({sl_pips:.1f} pips). Adjusted to {min_stop_distance} pips"
                    )

        # Validate take profit distance (minimum 1:1.5 risk:reward)
        if take_profit is not None and stop_loss is not None:
            risk_distance = abs(price - stop_loss)
            reward_distance = abs(take_profit - price)

            if reward_distance < risk_distance * 1.5:
                # Adjust to minimum 1:1.5 R:R
                if order_type.upper() == "BUY":
                    take_profit = price + (risk_distance * 1.5)
                else:
                    take_profit = price - (risk_distance * 1.5)
                logger.warning(
                    "Take profit too close. Adjusted to maintain 1:1.5 risk:reward ratio"
                )
        if take_profit is not None:
            # For BTCUSD, ensure reasonable distance from current price
            if order_type.upper() == "BUY":
                if take_profit <= price + min_stop_distance:
                    take_profit = price + (
                        min_stop_distance * 200
                    )  # 200x minimum distance
            else:  # SELL
                if take_profit >= price - min_stop_distance:
                    take_profit = price - (min_stop_distance * 200)

        # Prepare order request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": mt5.ORDER_TYPE_BUY
            if order_type.upper() == "BUY"
            else mt5.ORDER_TYPE_SELL,
            "price": price,
            "deviation": 50,  # Increased for BTCUSD volatility
            "magic": 234000,
            "comment": str(comment)[:31],  # Limit to 31 characters(MT5 limit)
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        # Add stop loss and take profit if provided
        if stop_loss is not None:
            request["sl"] = float(stop_loss)
        if take_profit is not None:
            request["tp"] = float(take_profit)

        # Send order
        result = mt5.order_send(request)

        # ADD THIS CHECK
        if result is None:
            error = mt5.last_error()
            return {
                "success": False,
                "error": f"Order failed: {error}",
                "retcode": None,
                "order_id": None,
            }

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {
                "success": False,
                "error": f"Order failed (retcode {result.retcode}): {result.comment}",
                "retcode": result.retcode,
                "order_id": result.order,
            }

        return {
            "success": True,
            "order_id": result.order,
            "deal_id": result.deal,
            "price": result.price,
            "volume": result.volume,
            "comment": result.comment,
        }

    def close_position(self, ticket: int, volume: float = None) -> Dict:
        """Close a position by ticket using real MT5"""
        if not self.connected:
            return {"error": "Not connected to MT5"}

        position = mt5.positions_get(ticket=ticket)
        if not position or len(position) == 0:
            return {"error": f"Position {ticket} not found"}

        position = position[0]

        # Determine close type (opposite of open)
        order_type = (
            mt5.ORDER_TYPE_SELL
            if position.type == mt5.POSITION_TYPE_BUY
            else mt5.ORDER_TYPE_BUY
        )

        # Use provided volume or full position volume
        close_volume = volume if volume else position.volume

        # Get current price
        current_tick = mt5.symbol_info_tick(position.symbol)
        if current_tick is None:
            return {"error": f"Cannot get current price for {position.symbol}"}

        price = (
            current_tick.bid if order_type == mt5.ORDER_TYPE_SELL else current_tick.ask
        )

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": position.ticket,
            "symbol": position.symbol,
            "volume": close_volume,
            "type": order_type,
            "price": price,
            "deviation": 50,
            "magic": 234000,
            "comment": "AI Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {
                "success": False,
                "error": f"Close failed (retcode {result.retcode}): {result.comment}",
                "retcode": result.retcode,
            }

        return {
            "success": True,
            "order_id": result.order,
            "deal_id": result.deal,
            "price": result.price,
            "volume": result.volume,
        }

    def get_open_positions(self, symbol: str = None) -> List[Dict]:
        """Get all open positions from MT5"""
        if not self.connected:
            return []

        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        if positions is None:
            return []

        return [
            {
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "BUY" if pos.type == mt5.POSITION_TYPE_BUY else "SELL",
                "volume": pos.volume,
                "open_price": pos.price_open,
                "current_price": pos.price_current,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": pos.profit,
                "swap": pos.swap,
                "comment": pos.comment,
                "time": pd.to_datetime(pos.time, unit="s", utc=True),
            }
            for pos in positions
        ]

    def get_account_info(self) -> Dict:
        """Get account information from MT5"""
        if not self.connected:
            return {}

        info = mt5.account_info()
        if info is None:
            return {}

        return {
            "login": info.login,
            "name": info.name,
            "server": info.server,
            "currency": info.currency,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "margin_level": info.margin_level,
            "leverage": info.leverage,
            "profit": info.profit,
        }

    def get_order_history(self, days: int = 1) -> List[Dict]:
        """Get order history from MT5"""
        if not self.connected:
            return []

        from_date = datetime.now(self.timezone) - timedelta(days=days)
        from_timestamp = int(from_date.timestamp())
        to_timestamp = int(datetime.now(self.timezone).timestamp())

        history = mt5.history_deals_get(from_timestamp, to_timestamp)
        if history is None:
            return []

        return [
            {
                "ticket": deal.ticket,
                "order": deal.order,
                "symbol": deal.symbol,
                "type": "BUY" if deal.type == 0 else "SELL",
                "volume": deal.volume,
                "price": deal.price,
                "profit": deal.profit,
                "commission": deal.commission,
                "swap": deal.swap,
                "time": pd.to_datetime(deal.time, unit="s", utc=True),
                "comment": deal.comment,
            }
            for deal in history
        ]

    def calculate_position_size(
        self, symbol: str, risk_amount: float = None, stop_loss_pips: float = None
    ) -> float:
        """
        Calculate position size based on risk management - BTCUSD Compatible

        Args:
            symbol: Trading symbol (BTCUSDm)
            risk_amount: Amount to risk in account currency (optional, uses percentage if None)
            stop_loss_pips: Stop loss in pips

        Returns:
            Position size in lots
        """
        if not self.connected or stop_loss_pips is None or stop_loss_pips <= 0:
            return 0.0

        symbol_info = self.get_symbol_info(symbol)
        if not symbol_info:
            return 0.0

        # Get account info
        account_info = self.get_account_info()
        account_balance = account_info.get("balance", self.initial_balance)

        # Calculate risk amount
        if risk_amount is None or risk_amount <= 0:
            risk_money = account_balance * self.risk_per_trade
        else:
            risk_money = risk_amount

        # For BTCUSD, we need to handle the large price values
        point = symbol_info["point"]
        digits = symbol_info.get("digits", 2)  # BTCUSD typically has 2 decimal places

        # Convert pips to price distance
        # For BTCUSD at ~77,450, 1 pip = 1.0 (since it's quoted to 2 decimals)
        # But we need to handle it properly based on digits
        if digits == 2:
            # BTCUSD: price like 77450.01, 1 pip = 0.01
            price_distance = stop_loss_pips * 0.01
        elif digits == 5:
            # EURUSD: price like 1.08500, 1 pip = 0.00010
            price_distance = stop_loss_pips * 0.00010
        else:
            # Default
            price_distance = stop_loss_pips * point * 10

        # Calculate pip value for BTCUSD
        # For BTCUSD, pip value is typically $X per 1.0 price movement
        contract_size = symbol_info["trade_contract_size"]
        tick_value = symbol_info["trade_tick_value"]

        # Calculate position size
        if price_distance > 0:
            # For BTCUSD, we need to adjust calculation
            position_size = risk_money / (price_distance * contract_size * tick_value)

            # Apply symbol constraints
            min_lot = symbol_info["volume_min"]
            max_lot = symbol_info["volume_max"]
            step = symbol_info["volume_step"]

            # Clamp to min/max
            position_size = max(min_lot, min(position_size, max_lot))

            # Round to nearest step
            if step > 0:
                position_size = round(position_size / step) * step

            return position_size

        return 0.0

    def calculate_optimal_position_size(
        self,
        symbol: str,
        risk_amount: float,
        stop_loss_pips: float,
        risk_percentage: float = 0.02,
    ) -> Dict:
        """FIXED: Proper position sizing for BTCUSDm and all symbols"""
        # Get account info
        account_info = self.get_account_info()
        account_balance = account_info.get("balance", self.initial_balance)

        # EMERGENCY FIX: Validate account balance
        if account_balance <= 0:
            return {
                "valid": False,
                "error": f"Invalid account balance: ${account_balance:.2f}",
                "size": 0.0,
            }

        # CRITICAL: Don't risk more than 5% of account in ANY circumstance
        if risk_percentage > 0.05:  # Maximum 5% risk
            logger.critical(
                f"⚠️ DANGER: Risk percent {risk_percentage:.1%} exceeds 5% maximum!"
            )
            # Recalculate with maximum 5% risk
            risk_amount = account_balance * 0.05
            logger.critical(f"  Adjusted risk amount to: ${risk_amount:.2f}")

        try:
            symbol_info = self.get_symbol_info(symbol)
            if not symbol_info:
                return {"valid": False, "error": "Cannot get symbol info", "size": 0.0}

            account_info = self.get_account_info()
            account_balance = account_info.get("balance", self.initial_balance)

            # 1. Get pip size CORRECTLY
            digits = symbol_info.get("digits", 2)
            if digits == 2:  # BTCUSDm, XAUUSDm
                pip_size = 1.0  # 1 pip = $1.00
            elif digits == 5:  # Forex
                pip_size = 0.00010  # 1 pip = 0.00010
            else:
                pip_size = 10 ** -(digits - 1)  # Calculate based on digits

            # 2. Validate inputs
            if stop_loss_pips <= 0:
                return {
                    "valid": False,
                    "error": "Stop loss must be > 0 pips",
                    "size": 0.0,
                }

            if risk_amount <= 0:
                risk_amount = account_balance * risk_percentage

            # 3. Get current price for calculation
            current_price = symbol_info["bid"]
            if current_price <= 0:
                return {"valid": False, "error": "Invalid price", "size": 0.0}

            # 4. SIMPLE AND CORRECT FORMULA:
            # Position Size (lots) = Risk Amount / (Stop Loss in Pips × Value per Pip per Lot)

            # For BTCUSDm: 1 lot = 1 BTC, 1 pip = $1.00 per lot
            # For Forex: 1 lot = 100,000 units, 1 pip = $10.00 per lot (for USD pairs)

            # Get contract size (typically 1.0 for BTCUSD, 100000 for Forex)
            contract_size = symbol_info.get("trade_contract_size", 1.0)

            # Calculate pip value per lot
            # For BTCUSDm at ~70,000: 1 lot = 1 BTC, 1 pip = $1.00
            # For Forex: pip_value = (0.00010 × 100,000) = $10.00 for USD pairs
            pip_value_per_lot = pip_size * contract_size

            # 5. CALCULATE POSITION SIZE
            position_size = risk_amount / (stop_loss_pips * pip_value_per_lot)

            # 6. Apply symbol constraints
            min_lot = symbol_info["volume_min"]
            max_lot = symbol_info["volume_max"]
            lot_step = symbol_info["volume_step"]

            # Clamp to min/max
            position_size = max(min_lot, min(position_size, max_lot))

            # Round to nearest step
            if lot_step > 0:
                position_size = round(position_size / lot_step) * lot_step

            # 7. Calculate actual risk for verification
            actual_risk = position_size * stop_loss_pips * pip_value_per_lot
            risk_percent = actual_risk / account_balance if account_balance > 0 else 0

            # 8. LOG FOR DEBUGGING
            logger.info(f"🔧 RISK CALCULATION FOR {symbol}:")
            logger.info(f"   Account Balance: ${account_balance:.2f}")
            logger.info(f"   Target Risk: ${risk_amount:.2f} ({risk_percentage:.1%})")
            logger.info(f"   Stop Loss: {stop_loss_pips:.1f} pips")
            logger.info(f"   Pip Size: {pip_size}")
            logger.info(f"   Contract Size: {contract_size}")
            logger.info(f"   Pip Value per Lot: ${pip_value_per_lot:.2f}")
            logger.info(f"   Calculated Size: {position_size:.4f} lots")
            logger.info(f"   Actual Risk: ${actual_risk:.2f} ({risk_percent:.2%})")

            return {
                "size": float(position_size),
                "risk_amount": float(actual_risk),
                "risk_percent": float(risk_percent),
                "pip_size": pip_size,
                "pip_value_per_lot": pip_value_per_lot,
                "contract_size": contract_size,
                "stop_loss_pips": stop_loss_pips,
                "valid": True,
            }

        except Exception as e:
            logger.error(f"❌ Position sizing error: {e}")
            import traceback

            traceback.print_exc()
            return {"valid": False, "error": str(e), "size": 0.0}

    def calculate_margin_required(self, symbol: str, volume: float) -> float:
        """Calculate margin required for position"""
        try:
            symbol_info = self.get_symbol_info(symbol)
            if not symbol_info:
                return 0.0

            # Simple margin calculation
            price = symbol_info.get("bid", 0)
            margin_rate = symbol_info.get(
                "margin_initial", 0.01
            )  # Default 1:100 leverage

            if margin_rate > 0:
                return (
                    price * volume * symbol_info["trade_contract_size"]
                ) / margin_rate
            return volume * 1000  # Fallback

        except Exception as e:
            logger.error(f"Error calculating margin: {e}")
            return 0.0


# Utility function for quick testing
def test_mt5_connection(config_path: str = "config.yaml"):
    """Test the MT5 connection"""
    print("Testing MT5 Connection...")

    connector = MT5Connector(config_path)

    if connector.connect():
        print("✓ MT5 Connected Successfully")

        # Test getting account info
        account_info = connector.get_account_info()
        print(
            f"✓ Account Info: {account_info.get('login')} Balance: {account_info.get('balance')}"
        )

        # Test getting symbol info for primary symbol
        symbol = connector.primary_symbol
        symbol_info = connector.get_symbol_info(symbol)
        if symbol_info:
            print(f"✓ Symbol Info for {symbol}:")
            print(f"  Bid={symbol_info['bid']}, Ask={symbol_info['ask']}")
            print(
                f"  Point={symbol_info['point']}, Stops Level={symbol_info['stops_level']}"
            )
            print(
                f"  Min Lot={symbol_info['volume_min']}, Max Lot={symbol_info['volume_max']}"
            )

        # Test getting current price
        price = connector.get_current_price(symbol)
        if price:
            print(f"✓ Current Price: Bid={price['bid']}, Ask={price['ask']}")
            print(f"  Spread={price['spread']}")

        connector.disconnect()
        print("✓ Test completed successfully")
        return True
    else:
        print("✗ MT5 Connection Failed")
        return False


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Run connection test
    test_mt5_connection()
