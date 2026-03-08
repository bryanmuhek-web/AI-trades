# build_knowledge.py – Corrected version
import os
from knowledge_engine.ingest import build_knowledge_base

print("🔨 Building Knowledge Base...")
print("=" * 60)

# Set your document folder
DOCUMENTS_PATH = "knowledge_engine/documents"

# Ensure output paths are inside knowledge_engine folder
base_dir = "knowledge_engine"
store_path = os.path.join(base_dir, "store.pkl")
faiss_path = os.path.join(base_dir, "knowledge_index.faiss")
sources_path = os.path.join(base_dir, "sources_mapping.pkl")

# Call the integrated function
build_knowledge_base(
    folder_path=DOCUMENTS_PATH,
    model_name="all-MiniLM-L6-v2",
    store_path=store_path,
    faiss_index_path=faiss_path,
    sources_path=sources_path,
    batch_size=32,
    save_compatibility_store=True,
)

print("\n" + "=" * 60)
print("✅ Knowledge base built successfully!")
