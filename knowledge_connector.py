"""
CONNECTS KNOWLEDGE BASE TO TRADING DECISIONS WITH LEARNING CAPABILITIES
"""

import logging
from typing import Dict, List
import pickle
import os
from datetime import datetime
import numpy as np

# 🔥 NEW: Import KnowledgeLearner
from knowledge_learner import KnowledgeLearner

logger = logging.getLogger(__name__)


class KnowledgeConnector:
    def __init__(self, knowledge_store_path: str = "knowledge_engine/store.pkl"):
        self.knowledge = self.load_knowledge(knowledge_store_path)
        self.used_insights = []
        self.learner = KnowledgeLearner()  # 🔥 NEW: Add learner

    def load_knowledge(self, path: str):
        """Load knowledge base"""
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def get_pattern_advice(
        self, pattern_name: str, rule_type: str = None
    ) -> List[Dict]:
        """
        Retrieve knowledge chunks for a specific pattern.
        rule_type can be 'entry', 'exit', 'risk', 'probability', or None.
        Returns list of chunk dicts with 'text', 'source', 'score'.
        """
        # Build query that includes pattern name
        query = pattern_name
        if rule_type:
            query += f" {rule_type}"

        result = self.query_knowledge(query, top_k=5)
        if not result or "results" not in result:
            return []

        # Filter results that contain the pattern name (case‑insensitive)
        filtered = []
        for item in result["results"]:
            text = item.get("text", "")
            if pattern_name.lower() in text.lower():
                # Optionally further filter by rule_type if metadata present
                if rule_type:
                    rule_tag = f"RULES: {rule_type}=True"
                    if rule_tag not in text:
                        continue
                filtered.append(item)
        return filtered

    def get_pattern_based_advice(self, patterns: List[str]) -> Dict:
        """
        For each detected pattern, query knowledge base for entry/exit/risk.
        Aggregate results.
        Returns dict with keys: signal_bias, confidence_boost, risk_adjustment, sources, patterns_used.
        """
        advice = {
            "signal_bias": 0,
            "confidence_boost": 0.0,
            "risk_adjustment": 1.0,
            "sources": [],
            "patterns_used": [],
        }

        for pattern in patterns:
            # Get entry advice
            entry_chunks = self.get_pattern_advice(pattern, "entry")
            exit_chunks = self.get_pattern_advice(pattern, "exit")
            risk_chunks = self.get_pattern_advice(pattern, "risk")

            # Extract signals from entry chunks
            for chunk in entry_chunks:
                text_lower = chunk["text"].lower()
                if "buy" in text_lower or "long" in text_lower:
                    advice["signal_bias"] += 1
                    advice["confidence_boost"] += 0.1
                    advice["sources"].append(chunk.get("source", "unknown"))
                    advice["patterns_used"].append(pattern)
                elif "sell" in text_lower or "short" in text_lower:
                    advice["signal_bias"] -= 1
                    advice["confidence_boost"] += 0.1
                    advice["sources"].append(chunk.get("source", "unknown"))
                    advice["patterns_used"].append(pattern)

            # Risk adjustments
            for chunk in risk_chunks:
                text_lower = chunk["text"].lower()
                if (
                    "reduce" in text_lower
                    or "tight" in text_lower
                    or "small" in text_lower
                ):
                    advice["risk_adjustment"] *= 0.7
                elif (
                    "increase" in text_lower
                    or "add" in text_lower
                    or "larger" in text_lower
                ):
                    advice["risk_adjustment"] *= 1.3
                # If multiple chunks, multiplicative effect

        # Normalise signal bias
        if len(patterns) > 0:
            if advice["signal_bias"] > 0:
                advice["signal_bias"] = 1
            elif advice["signal_bias"] < 0:
                advice["signal_bias"] = -1
            else:
                advice["signal_bias"] = 0

        # Cap confidence boost
        advice["confidence_boost"] = min(advice["confidence_boost"], 0.5)

        return advice

    def get_trading_advice(self, market_condition: Dict) -> Dict:
        """
        Get specific trading advice based on market conditions WITH LEARNING
        """
        if not self.knowledge:
            return {"advice": "No knowledge base", "confidence": 0.0}

        # Build queries based on market condition
        queries = self.build_queries(market_condition)

        advice = {
            "signal_bias": 0,  # -1, 0, 1
            "confidence_boost": 0.0,
            "risk_adjustment": 1.0,
            "specific_advice": [],
            "sources": [],
            "source_weights": [],  # 🔥 NEW: Track weights
        }

        # Query each category
        for query in queries[:3]:  # Limit to 3 queries
            result = self.query_knowledge(query, top_k=2)
            if result and result.get("raw_results"):
                for item in result["raw_results"]:
                    source = item["source"]
                    # 🔥 NEW: Get weight from learner
                    weight = self.learner.get_knowledge_weight(source)

                    # Extract actionable advice
                    action = self.extract_action(item["text"])

                    # Apply weight to the advice
                    if action["signal"] != 0:
                        weighted_signal = action["signal"] * weight
                        advice["signal_bias"] += weighted_signal
                        advice["confidence_boost"] += 0.05 * weight

                    if action["risk_adjustment"] != 1.0:
                        # Risk adjustment also weighted
                        advice["risk_adjustment"] *= (
                            action["risk_adjustment"] ** (1 / weight)
                            if weight > 0
                            else 1.0
                        )

                    advice["specific_advice"].append(f"{item['text'][:100]}...")
                    advice["sources"].append(source)
                    advice["source_weights"].append(weight)  # 🔥 NEW

        # Normalize signal bias
        if len(advice["source_weights"]) > 0:
            avg_weight = np.mean(advice["source_weights"])
            if abs(advice["signal_bias"]) > 0:
                advice["signal_bias"] = 1 if advice["signal_bias"] > 0 else -1
                # Confidence boost scaled by average weight
                advice["confidence_boost"] *= avg_weight

        return advice

    def record_knowledge_usage(self, trade_result: dict, advice: dict):
        """Record which knowledge was used in a trade"""
        if not advice.get("sources"):
            return

        # Tell learner about this trade
        self.learner.record_trade_outcome(trade_result, advice["sources"])

        # Also store in our own history
        self.used_insights.append(
            {
                "timestamp": datetime.now().isoformat(),
                "trade_id": trade_result.get("id", "unknown"),
                "sources": advice["sources"],
                "weights": advice.get("source_weights", []),
                "advice_summary": advice.get("specific_advice", [])[:2],
            }
        )

        # Keep only recent history
        if len(self.used_insights) > 100:
            self.used_insights = self.used_insights[-100:]

    def build_queries(self, market_condition: Dict) -> List[str]:
        """Build intelligent queries"""
        symbol = market_condition.get("symbol", "BTCUSDm")
        trend = market_condition.get("trend", "neutral")
        volatility = market_condition.get("volatility", "medium")

        queries = []

        # Trend-based queries
        if trend != "neutral":
            queries.append(f"best entry strategies for {trend} trend in {symbol}")
            queries.append(f"risk management during {trend} trend")

        # Volatility queries
        queries.append(f"trading {symbol} during {volatility} volatility")

        # Always include these
        queries.append(f"stop loss placement for {symbol}")
        queries.append("position sizing techniques")
        queries.append("profit taking strategies")

        return queries

    def query_knowledge(self, query: str, top_k: int = 3):
        """Query knowledge base"""
        if not self.knowledge:
            return None

        try:
            # Use the existing query function
            from knowledge_engine.query import query_knowledge as qk

            return qk(self.knowledge, query, top_k=top_k)
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return None

    def extract_action(self, text: str) -> Dict:
        """Extract actionable advice from text"""
        text_lower = text.lower()

        action = {
            "signal": 0,  # -1, 0, 1
            "risk_adjustment": 1.0,
            "reason": "",
        }

        # Buy signals
        buy_indicators = ["buy", "long", "bullish", "support", "oversold", "accumulate"]
        for word in buy_indicators:
            if word in text_lower:
                action["signal"] = 1
                action["reason"] += f"Found '{word}' in knowledge. "
                break

        # Sell signals
        sell_indicators = [
            "sell",
            "short",
            "bearish",
            "resistance",
            "overbought",
            "distribute",
        ]
        for word in sell_indicators:
            if word in text_lower:
                action["signal"] = -1
                action["reason"] += f"Found '{word}' in knowledge. "
                break

        # Risk adjustments
        if "high risk" in text_lower or "dangerous" in text_lower:
            action["risk_adjustment"] = 0.5  # Cut risk in half
        elif "low risk" in text_lower or "safe" in text_lower:
            action["risk_adjustment"] = 1.5  # Increase risk

        return action

    def log_usage(self, decision: Dict, advice: Dict):
        """Log how knowledge was used"""
        if advice["specific_advice"]:
            logger.info("📚 KNOWLEDGE USED IN DECISION:")
            logger.info(f"   Signal bias: {advice['signal_bias']}")
            logger.info(f"   Confidence boost: {advice['confidence_boost']:.0%}")
            logger.info(f"   Risk adjustment: {advice['risk_adjustment']:.2f}x")

            for i, source in enumerate(advice.get("sources", [])[:2]):
                logger.info(f"   Source {i + 1}: {source}")
