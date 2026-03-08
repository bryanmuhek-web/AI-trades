# pattern_detector.py
import numpy as np
import pandas as pd
import ta as ta
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class PatternDetector:
    def __init__(self):
        # Chart pattern templates (normalised price sequences)
        self.chart_patterns = self._load_chart_patterns()
        # Candlestick pattern names from pandas_ta (for filtering)
        self.candle_pattern_names = self._get_candle_pattern_names()

    def _load_chart_patterns(self):
        """
        Return dict of pattern_name -> normalised template array.
        Templates are manually defined based on classic descriptions.
        """
        return {
            "head_and_shoulders": np.array([0.0, 0.5, 0.8, 1.0, 0.8, 0.5, 0.0]),
            "inverse_head_and_shoulders": np.array([1.0, 0.5, 0.2, 0.0, 0.2, 0.5, 1.0]),
            "double_top": np.array([0.0, 1.0, 0.5, 1.0, 0.0]),
            "double_bottom": np.array([1.0, 0.0, 0.5, 0.0, 1.0]),
            "ascending_triangle": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
            "descending_triangle": np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0]),
            "flag": np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),  # simplified
            "pennant": np.array([0.0, 0.1, 0.0, 0.1, 0.0, 0.1]),  # contracting range
            "wedge": np.array([0.0, 0.2, 0.3, 0.5, 0.6, 0.8, 1.0]),  # rising wedge
            "falling_wedge": np.array([1.0, 0.8, 0.6, 0.5, 0.3, 0.2, 0.0]),
        }

    def _get_candle_pattern_names(self):
        """Return list of all candlestick pattern names from pandas_ta."""
        # These are the pattern names that pandas_ta can output
        return [
            "cdl_doji",
            "cdl_hammer",
            "cdl_shooting_star",
            "cdl_engulfing",
            "cdl_morning_star",
            "cdl_evening_star",
            "cdl_harami",
            "cdl_piercing",
            "cdl_dark_cloud_cover",
            "cdl_three_white_soldiers",
            "cdl_three_black_crows",
            "cdl_abandoned_baby",
            "cdl_belt_hold",
            "cdl_kicker",
            "cdl_hanging_man",
            "cdl_inverted_hammer",
            "cdl_spinning_top",
            "cdl_marubozu",
        ]

    def detect_candlestick_patterns(self, df: pd.DataFrame) -> List[str]:
        """
        Return list of candlestick pattern names that occurred on the last candle.
        df must have columns: open, high, low, close.
        """
        if df.empty or len(df) < 2:
            return []
        # Use pandas_ta to compute all patterns
        patterns_df = ta.cdl_pattern(
            df["open"], df["high"], df["low"], df["close"], name="all"
        )
        detected = []
        for col in patterns_df.columns:
            if col in self.candle_pattern_names and patterns_df[col].iloc[-1] != 0:
                # Convert to readable name (remove 'cdl_' prefix)
                name = col.replace("cdl_", "")
                detected.append(name)
        return detected

    def detect_chart_patterns(
        self, prices: np.ndarray, window: int = 30, threshold: float = 0.8
    ) -> List[Dict]:
        """
        Slide a window over prices, compare each window to known templates using DTW.
        Returns list of dicts: {'pattern': name, 'position': index, 'confidence': similarity}
        """
        detected = []
        if len(prices) < window:
            return detected

        for i in range(len(prices) - window):
            segment = prices[i : i + window]
            # Normalize segment to [0,1]
            seg_min = segment.min()
            seg_max = segment.max()
            if seg_max - seg_min < 1e-8:  # flat line
                continue
            seg_norm = (segment - seg_min) / (seg_max - seg_min)

            for pattern_name, template in self.chart_patterns.items():
                # Resample template to match window length
                x_old = np.linspace(0, 1, len(template))
                x_new = np.linspace(0, 1, window)
                temp_resampled = np.interp(x_new, x_old, template)

                # DTW distance
                distance, _ = fastdtw(seg_norm, temp_resampled, dist=euclidean)
                # Convert to similarity (inverse of normalised distance)
                similarity = 1.0 / (1.0 + distance / window)

                if similarity > threshold:
                    detected.append(
                        {
                            "pattern": pattern_name,
                            "position": i,
                            "confidence": similarity,
                        }
                    )
        return detected

    def detect_all(self, df_1h: pd.DataFrame) -> List[str]:
        """
        Convenience method: return list of unique pattern names detected in the last hour.
        """
        patterns = []
        # Candlestick
        patterns.extend(self.detect_candlestick_patterns(df_1h))
        # Chart patterns on close prices (using last 100 bars)
        if len(df_1h) >= 30:
            prices = df_1h["close"].values[-100:]  # last 100 bars
            chart_matches = self.detect_chart_patterns(prices, window=30, threshold=0.8)
            patterns.extend([m["pattern"] for m in chart_matches])
        # Remove duplicates
        return list(set(patterns))
