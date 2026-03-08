#!/usr/bin/env python3
"""
test_model_final.py
Diagnostic script for Bayesian ensemble:
- Loads the trading system using your config
- Forces a retrain on REAL MT5 historical data (if you want, but we'll keep existing)
- Saves the model to the exact path used by the main system
- Tests the model on current market data and prints raw predictions
"""

import sys
import yaml
import logging
import numpy as np
import torch
from pathlib import Path

# Setup basic console logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("test_model")

# === Load config to get model save path ===
CONFIG_FILE = "config.yaml"
try:
    with open(CONFIG_FILE, "r") as f:
        docs = list(yaml.safe_load_all(f))
        config = {}
        for doc in docs:
            if isinstance(doc, dict):
                config.update(doc)
    model_save_path = config.get("ai", {}).get(
        "model_save_path", "bayesian_ensemble.pth"
    )
    logger.info(f"Model will be saved to: {model_save_path}")
except Exception as e:
    logger.error(f"Could not load config: {e}")
    sys.exit(1)

# === Import the trading system ===
try:
    from ai_trade_engine import ProfitableTradingSystem, DEVICE
except ImportError as e:
    logger.error(f"Failed to import ProfitableTradingSystem: {e}")
    sys.exit(1)

# === 1. Initialize the system ===
logger.info("Initializing trading system...")
system = ProfitableTradingSystem()  # This will load existing model if present
model = system.decision_nucleus.model

# === 2. Ensure the model is trained (optional retrain) ===
if not model.trained:
    logger.warning("Model not trained – forcing initial training on REAL MT5 data.")
    system._force_initial_training()
else:
    logger.info("Model already trained (trained=True).")

# === 3. Save the model explicitly to the config path ===
logger.info(f"Saving model to {model_save_path} ...")
model.save_model(model_save_path)  # This will overwrite the old file

# === 4. Get a current market state (or dummy) ===
market_state = system.get_market_data(system.primary_symbol)
if market_state is None:
    logger.warning("Could not fetch market data, using dummy features.")
    features = np.zeros(24)  # 24 is the feature dimension
else:
    features = market_state.to_features()
    logger.info(
        f"Market data obtained: {market_state.symbol} @ {market_state.price:.2f}"
    )

# === 5. Run ensemble predictions and print details ===
X = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
predictions = []
for i, m in enumerate(model.models):
    m.eval()
    with torch.no_grad():
        pred = m(X).item()
        predictions.append(pred)

print("\n" + "=" * 60)
print("ENSEMBLE PREDICTIONS")
print("=" * 60)
print(f"Raw predictions: {[f'{p:.6f}' for p in predictions]}")
mean_pred = np.mean(predictions)
std_pred = np.std(predictions)
print(f"Mean: {mean_pred:.6f}, Std: {std_pred:.6f}")

# === 6. Show feature scaling parameters if available ===
if hasattr(model, "feature_mean") and model.feature_mean is not None:
    print("\nFeature scaling (first 5 dimensions):")
    print("Mean:", [f"{x:.4f}" for x in model.feature_mean[:5]])
    print("Std :", [f"{x:.4f}" for x in model.feature_std[:5]])
else:
    print("\nNo feature scaling – model uses raw features.")

print("=" * 60)
print("If predictions are non‑zero, the model is working correctly.")
print("The main system should now load this model and generate BUY/SELL signals.")
