# knowledge_learner.py
"""
TEACHES THE AI WHAT KNOWLEDGE WORKS AND WHAT DOESN'T
"""

import json
import os
import logging
from datetime import datetime
from collections import defaultdict
from typing import List

logger = logging.getLogger(__name__)


class KnowledgeLearner:
    def __init__(self, learning_db_path: str = "knowledge_learning.json"):
        self.learning_db_path = learning_db_path
        self.pattern_performance = {}  # renamed from patternperformance
        self.learning_db = self.load_learning_db()

        # Track knowledge source performance
        self.knowledge_performance = defaultdict(
            lambda: {
                "wins": 0,
                "losses": 0,
                "total_pnl": 0.0,
                "confidence_adjustment": 1.0,
            }
        )

    def load_learning_db(self):
        """Load learning database"""
        if os.path.exists(self.learning_db_path):
            try:
                with open(self.learning_db_path, "r") as f:
                    data = json.load(f)
                # If pattern_performance exists in the file, load it
                if "pattern_performance" in data:
                    self.pattern_performance = data["pattern_performance"]
                return data
            except Exception as e:
                print(
                    f"❌ Failed to load learning db, starting fresh: {self.learning_db_path}, error: {e}"
                )
                return {"trades": [], "knowledge_impact": []}
        return {"trades": [], "knowledge_impact": []}

    def save_learning_db(self):
        """Save learning database"""
        try:
            self.learning_db["pattern_performance"] = self.pattern_performance
            with open(self.learning_db_path, "w") as f:
                json.dump(self.learning_db, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save learning db: {e}")

    def record_pattern_outcome(
        self, patterns_used: List[str], pnl: float, outcome: str
    ):
        """Update pattern statistics based on trade result."""
        for pattern in patterns_used:
            if pattern not in self.pattern_performance:
                self.pattern_performance[pattern] = {
                    "wins": 0,
                    "losses": 0,
                    "total_pnl": 0.0,
                    "weight": 1.0,
                }
            perf = self.pattern_performance[pattern]
            if outcome == "win":
                perf["wins"] += 1
            else:
                perf["losses"] += 1
            perf["total_pnl"] += pnl

            # Adjust weight based on win rate (after at least 5 trades)
            total = perf["wins"] + perf["losses"]
            if total >= 5:
                win_rate = perf["wins"] / total
                if win_rate > 0.6:
                    perf["weight"] = min(2.0, perf["weight"] * 1.1)
                elif win_rate < 0.4:
                    perf["weight"] = max(0.3, perf["weight"] * 0.9)
                else:
                    # revert slowly toward 1.0
                    perf["weight"] = perf["weight"] * 0.99 + 1.0 * 0.01

    def get_pattern_weight(self, pattern: str) -> float:
        """Return weight (multiplier) for this pattern."""
        if pattern in self.pattern_performance:
            return self.pattern_performance[pattern]["weight"]
        return 1.0

    def get_best_patterns(self, count: int = 3) -> List[str]:
        """Return top patterns by win rate (minimum 5 trades)."""
        candidates = []
        for pattern, perf in self.pattern_performance.items():
            total = perf["wins"] + perf["losses"]
            if total >= 5:
                win_rate = perf["wins"] / total
                candidates.append((pattern, win_rate, total))
        candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return [p[0] for p in candidates[:count]]

    def log_pattern_performance(self):
        """Print pattern performance summary."""
        logger.info("📊 PATTERN PERFORMANCE:")
        best = self.get_best_patterns(5)
        if best:
            for pattern in best:
                perf = self.pattern_performance[pattern]
                total = perf["wins"] + perf["losses"]
                win_rate = perf["wins"] / total
                logger.info(
                    f"  {pattern}: win rate {win_rate:.1%} ({total} trades), weight {perf['weight']:.2f}x"
                )
        else:
            logger.info("  No patterns with enough data yet.")

    def record_trade_outcome(self, trade_result: dict, knowledge_used: list):
        """
        Record which knowledge was used and whether it helped
        """
        trade_entry = {
            "timestamp": datetime.now().isoformat(),
            "trade_id": trade_result.get("id", "unknown"),
            "symbol": trade_result.get("symbol", ""),
            "direction": trade_result.get("type", ""),
            "pnl": trade_result.get("pnl", 0),
            "outcome": "win" if trade_result.get("pnl", 0) > 0 else "loss",
            "knowledge_sources": knowledge_used,
            "confidence": trade_result.get("confidence", 0),
            "reason": trade_result.get("reason", "")[:200],
        }

        # Add to trades list
        self.learning_db.setdefault("trades", []).append(trade_entry)

        # Update knowledge source performance
        for source in knowledge_used:
            if source:  # Skip empty sources
                perf = self.knowledge_performance[source]
                if trade_entry["outcome"] == "win":
                    perf["wins"] += 1
                else:
                    perf["losses"] += 1
                perf["total_pnl"] += trade_entry["pnl"]

                # Calculate win rate for this source
                total_trades = perf["wins"] + perf["losses"]
                if total_trades >= 5:  # Wait for enough data
                    win_rate = perf["wins"] / total_trades
                    # Adjust confidence based on performance
                    if win_rate > 0.6:
                        perf["confidence_adjustment"] = min(
                            1.5, perf["confidence_adjustment"] * 1.1
                        )
                    elif win_rate < 0.4:
                        perf["confidence_adjustment"] = max(
                            0.5, perf["confidence_adjustment"] * 0.9
                        )

        # Save periodically
        if len(self.learning_db.get("trades", [])) % 10 == 0:
            self.save_learning_db()
            self.log_performance()

    def get_knowledge_weight(self, source: str) -> float:
        """Get weight for a knowledge source based on past performance"""
        if source in self.knowledge_performance:
            perf = self.knowledge_performance[source]
            total_trades = perf["wins"] + perf["losses"]

            if total_trades >= 3:  # Need some data
                win_rate = perf["wins"] / total_trades
                # Sources with >60% win rate get more weight
                if win_rate > 0.6:
                    return min(2.0, 1.0 + (win_rate - 0.6) * 2)
                # Sources with <40% win rate get less weight
                elif win_rate < 0.4:
                    return max(0.3, win_rate)

        # Default weight for new/unproven sources
        return 1.0

    def get_best_sources(self, count: int = 3) -> list:
        """Get best performing knowledge sources"""
        if not self.knowledge_performance:
            return []

        # Calculate score for each source
        scored_sources = []
        for source, perf in self.knowledge_performance.items():
            total_trades = perf["wins"] + perf["losses"]
            if total_trades >= 3:
                win_rate = perf["wins"] / total_trades
                # Simple scoring: win rate * total trades (for confidence)
                score = win_rate * min(total_trades, 20)  # Cap at 20 trades
                scored_sources.append((source, score, perf))

        # Sort by score
        scored_sources.sort(key=lambda x: x[1], reverse=True)

        return [source for source, score, perf in scored_sources[:count]]

    def log_performance(self):
        """Log knowledge performance"""
        if not self.knowledge_performance:
            return

        logger.info("📊 KNOWLEDGE PERFORMANCE REPORT:")
        logger.info("-" * 50)

        best_sources = self.get_best_sources(5)
        if best_sources:
            logger.info("Top Performing Knowledge Sources:")
            for i, source in enumerate(best_sources[:3]):
                perf = self.knowledge_performance[source]
                total = perf["wins"] + perf["losses"]
                win_rate = perf["wins"] / total if total > 0 else 0
                logger.info(f"  {i + 1}. {source[:40]}...")
                logger.info(f"     Win Rate: {win_rate:.1%} ({total} trades)")
                logger.info(f"     Total PnL: ${perf['total_pnl']:.2f}")
                logger.info(f"     Weight: {self.get_knowledge_weight(source):.2f}x")

        # Also log worst performers (for learning)
        if len(self.knowledge_performance) > 5:
            all_sources = list(self.knowledge_performance.items())
            all_sources.sort(key=lambda x: x[1]["wins"] + x[1]["losses"], reverse=True)

            if len(all_sources) >= 5:
                worst = all_sources[-1]
                source, perf = worst
                total = perf["wins"] + perf["losses"]
                if total >= 5:
                    win_rate = perf["wins"] / total
                    if win_rate < 0.4:
                        logger.info(f"⚠️  Low performing source: {source[:30]}...")
                        logger.info(f"    Win Rate: {win_rate:.1%} - Consider removing")

    def generate_learning_report(self) -> dict:
        """Generate comprehensive learning report"""
        total_trades = len(self.learning_db.get("trades", []))
        winning_trades = [
            t for t in self.learning_db.get("trades", []) if t.get("outcome") == "win"
        ]

        report = {
            "total_trades": total_trades,
            "winning_trades": len(winning_trades),
            "win_rate": len(winning_trades) / total_trades if total_trades > 0 else 0,
            "knowledge_sources_tracked": len(self.knowledge_performance),
            "best_sources": self.get_best_sources(5),
            "worst_sources": self.get_worst_sources(3),
            "total_learning_entries": len(self.learning_db.get("knowledge_impact", [])),
            "timestamp": datetime.now().isoformat(),
        }

        return report

    def get_worst_sources(self, count: int = 3) -> list:
        """Get worst performing knowledge sources"""
        if not self.knowledge_performance:
            return []

        scored_sources = []
        for source, perf in self.knowledge_performance.items():
            total_trades = perf["wins"] + perf["losses"]
            if total_trades >= 5:  # Need enough data
                win_rate = perf["wins"] / total_trades
                scored_sources.append((source, win_rate, perf))

        scored_sources.sort(key=lambda x: x[1])  # Sort by win rate (lowest first)

        return [
            source
            for source, win_rate, perf in scored_sources[:count]
            if win_rate < 0.4
        ]
