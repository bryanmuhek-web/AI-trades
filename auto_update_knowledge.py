# auto_update_knowledge.py
"""
Automatically updates knowledge base when new documents are added
"""
import os
import time
import pickle
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from knowledge_engine.ingest import ingest_folder
from knowledge_engine.embed import embed_chunks
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KnowledgeUpdateHandler(FileSystemEventHandler):
    def __init__(self, docs_path="knowledge_engine/documents", store_path="knowledge_engine/store.pkl"):
        self.docs_path = docs_path
        self.store_path = store_path
        self.last_update = time.time()
    
    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(('.txt', '.pdf', '.docx')):
            logger.info(f"New document detected: {event.src_path}")
            self.update_knowledge()
    
    def on_modified(self, event):
        if not event.is_directory and event.src_path.endswith(('.txt', '.pdf', '.docx')):
            # Throttle updates (max once per 30 seconds)
            if time.time() - self.last_update > 30:
                logger.info(f"Document modified: {event.src_path}")
                self.update_knowledge()
    
    def update_knowledge(self):
        try:
            logger.info("Updating knowledge base...")
            
            # Re-ingest all documents
            documents = ingest_folder(self.docs_path)
            
            # Re-embed everything
            knowledge_store = embed_chunks(documents)
            
            # Save updated store
            with open(self.store_path, 'wb') as f:
                pickle.dump(knowledge_store, f)
            
            self.last_update = time.time()
            logger.info(f"✅ Knowledge base updated! {len(knowledge_store['chunks'])} chunks")
            
        except Exception as e:
            logger.error(f"Failed to update knowledge: {e}")

def main():
    docs_path = "knowledge_engine/documents"
    store_path = "knowledge_engine/store.pkl"
    
    # Ensure directories exist
    os.makedirs(docs_path, exist_ok=True)
    
    event_handler = KnowledgeUpdateHandler(docs_path, store_path)
    observer = Observer()
    observer.schedule(event_handler, docs_path, recursive=True)
    
    logger.info(f"👁️  Watching for new documents in: {docs_path}")
    logger.info("Press Ctrl+C to stop")
    
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    main()