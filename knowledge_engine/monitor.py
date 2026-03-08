# monitor.py
from collections import Counter

def show_knowledge_stats(knowledge_store):
    """
    Display statistics about the loaded knowledge.
    
    Args:
        knowledge_store: Loaded knowledge store dict
    """
    if knowledge_store is None:
        print("[WARN] No knowledge store loaded")
        return
    
    print("\n" + "="*50)
    print("KNOWLEDGE BASE STATISTICS")
    print("="*50)
    print(f"Total chunks: {len(knowledge_store['chunks'])}")
    print(f"Total unique sources: {len(set(knowledge_store['sources']))}")
    
    # Count sources
    source_counts = Counter(knowledge_store['sources'])
    print("\nTop 5 Sources:")
    for source, count in source_counts.most_common(5):
        print(f"  - {source}: {count} chunks")
    
    # Embedding info
    if 'embeddings' in knowledge_store:
        print(f"\nEmbedding shape: {knowledge_store['embeddings'].shape}")
    
    print("="*50)