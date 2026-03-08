# query.py - WORKING VERSION
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

# Global model instance
_model = None


def get_model():
    """Get or load the embedding model"""
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:  # replaced bare except
            # Fallback model
            _model = SentenceTransformer("paraphrase-MiniLM-L3-v2")
    return _model


def cosine_similarity(a, b):
    """Calculate cosine similarity"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def query_knowledge(knowledge_store, question: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Query knowledge base with a question

    Args:
        knowledge_store: Loaded knowledge store
        question: The question to ask
        top_k: Number of results to return

    Returns:
        Dict with results
    """
    model = get_model()

    # Encode question
    q_embed = model.encode(question)

    # Calculate similarities
    scores = []
    for emb in knowledge_store["embeddings"]:
        score = cosine_similarity(q_embed, emb)
        scores.append(score)

    # Get top-k indices
    scores = np.array(scores)
    top_indices = np.argsort(scores)[-top_k:][::-1]

    # Collect results
    results = []
    for idx in top_indices:
        if scores[idx] > 0.3:  # Minimum similarity threshold
            results.append(
                {
                    "text": knowledge_store["chunks"][idx],
                    "source": knowledge_store["sources"][idx],
                    "score": float(scores[idx]),
                    "index": idx,
                }
            )

    return {"question": question, "results": results, "total_matches": len(results)}


def get_trading_advice_from_context(market_context: Dict) -> List[str]:
    """Generate trading queries based on market context"""
    queries = []

    # Extract context
    symbol = market_context.get("symbol", "BTCUSD")
    volatility = market_context.get("volatility", 0.01)
    trend = market_context.get("trend", 0)

    # Basic queries
    queries.append(f"trading strategies for {symbol}")
    queries.append("position sizing techniques")
    queries.append("stop loss placement")

    # Context-specific queries
    if volatility > 0.02:
        queries.append("high volatility trading strategies")
        queries.append("risk management during high volatility")

    if abs(trend) > 0.3:
        direction = "bullish" if trend > 0 else "bearish"
        queries.append(f"{direction} trend trading strategies")
        queries.append(f"how to trade in {direction} markets")

    return queries[:5]  # Limit to 5 queries


def extract_actionable_insight(text: str) -> Dict[str, Any]:
    """Extract actionable trading insight from text"""
    text_lower = text.lower()

    insight = {
        "signal": 0,  # -1=SELL, 0=NEUTRAL, 1=BUY
        "confidence_boost": 0.0,
        "risk_adjustment": 1.0,
        "key_phrases": [],
    }

    # Check for buy signals
    buy_words = ["buy", "long", "bullish", "support", "oversold", "accumulate", "entry"]
    for word in buy_words:
        if word in text_lower:
            insight["signal"] = 1
            insight["key_phrases"].append(word)
            insight["confidence_boost"] = 0.1
            break

    # Check for sell signals
    sell_words = [
        "sell",
        "short",
        "bearish",
        "resistance",
        "overbought",
        "distribute",
        "exit",
    ]
    for word in sell_words:
        if word in text_lower:
            insight["signal"] = -1
            insight["key_phrases"].append(word)
            insight["confidence_boost"] = 0.1
            break

    # Risk adjustments
    if "high risk" in text_lower or "dangerous" in text_lower:
        insight["risk_adjustment"] = 0.5
    elif "low risk" in text_lower or "safe" in text_lower:
        insight["risk_adjustment"] = 1.5

    # Confidence boosters
    if "high probability" in text_lower or "strong signal" in text_lower:
        insight["confidence_boost"] = 0.2

    return insight


def query_knowledge_for_trading(
    knowledge_store, market_context: Dict
) -> Dict[str, Any]:
    """
    Get trading insights from knowledge base

    Args:
        knowledge_store: Loaded knowledge
        market_context: Dict with market conditions

    Returns:
        Dict with insights
    """
    # Generate relevant queries
    queries = get_trading_advice_from_context(market_context)

    all_insights = []
    total_confidence_boost = 0.0
    total_risk_adjustment = 1.0
    signal_votes = []  # Collect signal votes

    for query in queries:
        result = query_knowledge(knowledge_store, query, top_k=2)

        for item in result.get("results", []):
            # Extract actionable insight
            insight = extract_actionable_insight(item["text"])

            # Weight by similarity score
            weight = item["score"]
            insight["weighted_signal"] = insight["signal"] * weight
            insight["weighted_confidence"] = insight["confidence_boost"] * weight
            insight["weighted_risk"] = (
                insight["risk_adjustment"] ** weight
            )  # Exponential weighting

            insight.update(
                {
                    "source": item["source"],
                    "score": item["score"],
                    "text_preview": item["text"][:150] + "...",
                }
            )

            all_insights.append(insight)

            # Aggregate
            signal_votes.append(insight["weighted_signal"])
            total_confidence_boost += insight["weighted_confidence"]
            total_risk_adjustment *= insight["weighted_risk"]

    # Calculate aggregate signal
    final_signal = 0
    if signal_votes:
        avg_signal = sum(signal_votes) / len(signal_votes)
        if avg_signal > 0.1:
            final_signal = 1
        elif avg_signal < -0.1:
            final_signal = -1

    return {
        "insights": all_insights,
        "aggregate_signal": final_signal,
        "confidence_boost": min(total_confidence_boost, 0.3),  # Cap at 30%
        "risk_adjustment": total_risk_adjustment,
        "total_insights": len(all_insights),
        "market_context": market_context,
    }
