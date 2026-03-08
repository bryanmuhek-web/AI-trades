# monitor_system.py
"""
MONITORS THE AI TRADING SYSTEM IN REAL-TIME
"""
import json
import time
import os
from datetime import datetime
import pickle

def monitor_logs():
    """Monitor system logs"""
    log_file = "trading_system.log"
    if os.path.exists(log_file):
        print("📋 SYSTEM LOGS (last 5 lines):")
        print("-" * 60)
        with open(log_file, 'r') as f:
            lines = f.readlines()
            for line in lines[-5:]:
                print(f"  {line.strip()}")
        print()

def monitor_knowledge():
    """Monitor knowledge base"""
    kb_file = "knowledge_engine/store.pkl"
    if os.path.exists(kb_file):
        with open(kb_file, 'rb') as f:
            kb = pickle.load(f)
        
        print("📚 KNOWLEDGE BASE:")
        print("-" * 60)
        print(f"  Total chunks: {len(kb.get('chunks', []))}")
        print(f"  Unique sources: {len(set(kb.get('sources', [])))}")
        
        # Count by category
        categories = {}
        for source in kb.get('sources', []):
            if '01_core_strategies' in source:
                categories['strategies'] = categories.get('strategies', 0) + 1
            elif '02_risk_psychology' in source:
                categories['psychology'] = categories.get('psychology', 0) + 1
            elif '03_quantitative_models' in source:
                categories['models'] = categories.get('models', 0) + 1
            elif '04_trade_journals' in source:
                categories['journals'] = categories.get('journals', 0) + 1
        
        for cat, count in categories.items():
            print(f"  {cat}: {count} chunks")
        print()

def monitor_learning():
    """Monitor learning progress"""
    learn_file = "trade_learning_db.json"
    if os.path.exists(learn_file):
        with open(learn_file, 'r') as f:
            data = json.load(f)
        
        print("🧠 LEARNING SYSTEM:")
        print("-" * 60)
        print(f"  Total trades recorded: {len(data.get('trades', []))}")
        print(f"  Learning entries: {len(data.get('learning_entries', []))}")
        
        # Calculate win rate
        trades = data.get('trades', [])
        if trades:
            wins = sum(1 for t in trades if t.get('outcome') == 'win')
            total = len(trades)
            print(f"  Win rate: {wins/total:.1%} ({wins}/{total})")
            
            # Last trade
            last = trades[-1]
            print(f"  Last trade: {last.get('symbol')} {last.get('type')}")
            print(f"    PnL: ${last.get('pnl', 0):.2f}")
            print(f"    Knowledge used: {len(last.get('knowledge_sources', []))} sources")
        print()

def monitor_performance():
    """Monitor trading performance"""
    perf_file = "performance_log.json"
    if os.path.exists(perf_file):
        with open(perf_file, 'r') as f:
            data = json.load(f)
        
        if data:
            print("💰 PERFORMANCE:")
            print("-" * 60)
            last = data[-1]
            print(f"  Total cycles: {last.get('cycle', 0)}")
            print(f"  Total PnL: ${last.get('total_pnl', 0):.2f}")
            print(f"  Win rate: {last.get('win_rate', 0):.1%}")
            print(f"  Active trades: {last.get('active_trades', 0)}")
            print()

def main():
    """Main monitoring loop"""
    print("👁️  AI TRADING SYSTEM MONITOR")
    print("=" * 60)
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            # Clear screen (optional)
            os.system('cls' if os.name == 'nt' else 'clear')
            
            print(f"🕒 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 60)
            
            monitor_logs()
            monitor_knowledge()
            monitor_learning()
            monitor_performance()
            
            print("=" * 60)
            print("Refreshing in 10 seconds...")
            
            time.sleep(10)
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped")

if __name__ == "__main__":
    main()