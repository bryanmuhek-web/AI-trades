# inspect_knowledge.py
import pickle
import os
from collections import Counter

print("🔍 INSPECTING KNOWLEDGE BASE")
print("=" * 60)

store_path = "knowledge_engine/store.pkl"
if not os.path.exists(store_path):
    print("❌ No knowledge base found!")
    print("Run: python build_knowledge.py")
    exit(1)

with open(store_path, "rb") as f:
    kb = pickle.load(f)

print(f"📊 Total chunks: {len(kb.get('chunks', []))}")
print(f"📊 Unique sources: {len(set(kb.get('sources', [])))}")

print("\n📚 Sources:")
source_counts = Counter(kb.get('sources', []))
for source, count in source_counts.most_common():
    print(f"  {source}: {count} chunks")

print("\n📄 Sample chunks:")
for i, chunk in enumerate(kb.get('chunks', [])[:3]):
    print(f"\n[{i+1}] Source: {kb['sources'][i]}")
    print(f"    {chunk[:150]}...")

print("\n" + "=" * 60)
print("🎯 ACTION REQUIRED:")
print("1. Add your trading PDFs/DOCs to knowledge_engine/documents/")
print("2. Run: python build_knowledge.py")
print("3. Run this again to verify")