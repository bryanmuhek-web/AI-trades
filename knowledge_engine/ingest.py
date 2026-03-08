# knowledge_engine/ingest.py - FULL TEXT + IMAGE CAPTIONING (CPU-FALLBACK) with standalone image support
import os
import json
import hashlib
import pickle
import logging
from typing import List

import docx
import PyPDF2
import numpy as np
import faiss
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Optional libraries
try:
    import pdfplumber

    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    import fitz  # PyMuPDF
    from PIL import Image
    from transformers import BlipProcessor, BlipForConditionalGeneration

    HAS_VISION = True
except ImportError:
    HAS_VISION = False
    print(
        "[WARN] Vision-based image extraction unavailable. Install: pymupdf pillow transformers torch"
    )

# Supported image file extensions
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".bmp")

# ----------------------------
# Duplicate processing prevention
# ----------------------------
PROCESSED_FILES_PATH = "processed_files.json"

# ==================== PATTERN EXTRACTION ====================
PATTERN_KEYWORDS = [
    "head and shoulders",
    "inverse head and shoulders",
    "double top",
    "double bottom",
    "triple top",
    "triple bottom",
    "ascending triangle",
    "descending triangle",
    "symmetrical triangle",
    "wedge",
    "flag",
    "pennant",
    "cup and handle",
    "rounding bottom",
    "saucer",
    "doji",
    "hammer",
    "shooting star",
    "engulfing",
    "morning star",
    "evening star",
    "harami",
    "piercing line",
    "dark cloud cover",
    "three white soldiers",
    "three black crows",
    "abandoned baby",
    "belt hold",
    "kicker",
    "hanging man",
    "inverted hammer",
    "spinning top",
    "marubozu",
]


def extract_pattern_names(text):
    """Return list of pattern names found in text."""
    text_lower = text.lower()
    found = []
    for pattern in PATTERN_KEYWORDS:
        if pattern in text_lower:
            found.append(pattern)
    return found


def tag_chunk_with_rules(chunk):
    """Return dict of rule types present in chunk."""
    tags = {"entry": False, "exit": False, "risk": False, "probability": False}
    chunk_lower = chunk.lower()
    entry_words = ["enter", "entry", "buy when", "sell when", "go long", "go short"]
    exit_words = ["exit", "take profit", "target", "close position"]
    risk_words = ["stop loss", "risk", "position size", "money management"]
    prob_words = ["probability", "success rate", "win rate", "reliability"]
    if any(w in chunk_lower for w in entry_words):
        tags["entry"] = True
    if any(w in chunk_lower for w in exit_words):
        tags["exit"] = True
    if any(w in chunk_lower for w in risk_words):
        tags["risk"] = True
    if any(w in chunk_lower for w in prob_words):
        tags["probability"] = True
    return tags


def load_processed_files():
    if os.path.exists(PROCESSED_FILES_PATH):
        with open(PROCESSED_FILES_PATH, "r") as f:
            return json.load(f)
    return {}


def save_processed_files(data):
    with open(PROCESSED_FILES_PATH, "w") as f:
        json.dump(data, f, indent=2)


def get_file_hash(filepath):
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


# ----------------------------
# Resume after crash helpers (embedding progress per file)
# ----------------------------
IN_PROGRESS_PATH = "in_progress.json"


def load_in_progress():
    if os.path.exists(IN_PROGRESS_PATH):
        with open(IN_PROGRESS_PATH, "r") as f:
            return json.load(f)
    return {}


def save_in_progress(data):
    with open(IN_PROGRESS_PATH, "w") as f:
        json.dump(data, f, indent=2)


# ----------------------------
# BLIP caption model / CPU fallback
# ----------------------------
_caption_processor = None
_caption_model = None


def get_caption_model():
    global _caption_processor, _caption_model
    if _caption_model is not None:
        return _caption_processor, _caption_model
    if not HAS_VISION:
        return None, None
    try:
        _caption_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _caption_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        return _caption_processor, _caption_model
    except Exception as e:
        print(f"[WARN] Failed to load BLIP model: {e}")
        return None, None


def caption_image_fallback(image_path: str) -> str:
    try:
        img = Image.open(image_path)
        width, height = img.size
        return f"Diagram image (size {width}x{height}) - visual information."
    except Exception:
        return "Diagram image - could not read."


def load_image(path: str) -> str:
    """Generate caption for a standalone image file."""
    filename = os.path.basename(path)
    try:
        if HAS_VISION:
            processor, model = get_caption_model()
            if processor and model:
                image = Image.open(path).convert("RGB")
                inputs = processor(image, return_tensors="pt")
                out = model.generate(**inputs)
                caption = processor.decode(out[0], skip_special_tokens=True)
            else:
                caption = caption_image_fallback(path)
        else:
            caption = caption_image_fallback(path)
    except Exception as e:
        logger.warning(f"Failed to caption image {path}: {e}")
        caption = caption_image_fallback(path)

    # Trading‑specific enhancements
    caption_lower = caption.lower()
    if "head" in caption_lower and "shoulder" in caption_lower:
        caption += " | Pattern Type: Reversal | Confirmation: Neckline break"
    elif "double top" in caption_lower:
        caption += " | Pattern Type: Bearish Reversal"
    elif "double bottom" in caption_lower:
        caption += " | Pattern Type: Bullish Reversal"
    patterns = extract_pattern_names(caption)
    if patterns:
        caption += f"\nPATTERNS: {', '.join(patterns)}"

    # Include filename for reference
    return f"[Image: {filename}] {caption}"


# ----------------------------
# File loaders (unchanged for txt/docx/pdf)
# ----------------------------
def load_txt(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        logger.warning(f"Failed to load TXT {path}: {e}")
        return ""


def load_docx(path: str) -> str:
    try:
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        logger.warning(f"Failed to load DOCX {path}: {e}")
        return ""


def load_pdf(path: str) -> str:
    """Load PDF text + optional image captions"""
    text = ""

    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.warning(f"pdfplumber failed for {path}: {e}")

    if not text.strip():
        try:
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.warning(f"PyPDF2 failed for {path}: {e}")

    if HAS_VISION:
        try:
            processor, model = get_caption_model()
            doc = fitz.open(path)
            for page_index in range(len(doc)):
                page = doc[page_index]
                image_list = page.get_images(full=True)

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]

                    temp_image_path = f"temp_{page_index}_{img_index}.png"
                    with open(temp_image_path, "wb") as f:
                        f.write(image_bytes)

                    if processor and model:
                        try:
                            raw_image = Image.open(temp_image_path).convert("RGB")
                            inputs = processor(raw_image, return_tensors="pt")
                            out = model.generate(**inputs)
                            caption = processor.decode(out[0], skip_special_tokens=True)
                        except Exception:
                            caption = caption_image_fallback(temp_image_path)
                    else:
                        caption = caption_image_fallback(temp_image_path)
                    caption = ...  # from BLIP or fallback
                    patterns = extract_pattern_names(caption)
                    if patterns:
                        caption += f"\nPATTERNS: {', '.join(patterns)}"
                    text += f"\n[TRADING DIAGRAM]: {caption}\n"

                    # Trading‑specific enhancements
                    caption_lower = caption.lower()
                    if "head" in caption_lower and "shoulder" in caption_lower:
                        caption += (
                            " | Pattern Type: Reversal | Confirmation: Neckline break"
                        )
                    elif "double top" in caption_lower:
                        caption += " | Pattern Type: Bearish Reversal"
                    elif "double bottom" in caption_lower:
                        caption += " | Pattern Type: Bullish Reversal"

                    text += f"\n[TRADING DIAGRAM]: {caption}\n"
                    os.remove(temp_image_path)
        except Exception as e:
            logger.warning(f"Vision extraction failed for {path}: {e}")

    return text


# ----------------------------
# Chunking helper (customise as needed)
# ----------------------------
def chunk_text(text: str, max_chunk_words: int = 300) -> List[str]:
    """Simple paragraph‑based chunking with rule tagging."""
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_word_count = 0

    for para in paragraphs:
        para_words = len(para.split())
        if para_words == 0:
            continue
        if current_word_count + para_words <= max_chunk_words:
            current_chunk.append(para)
            current_word_count += para_words
        else:
            if current_chunk:
                chunk = "\n\n".join(current_chunk)
                # <-- INSERT THIS
                rules = tag_chunk_with_rules(chunk)
                chunk += f"\nRULES: entry={rules['entry']}, exit={rules['exit']}, risk={rules['risk']}, prob={rules['probability']}"
                # -->
                chunks.append(chunk)
            # start new chunk
            current_chunk = [para]
            current_word_count = para_words

    if current_chunk:
        chunk = "\n\n".join(current_chunk)
        # <-- INSERT THIS
        rules = tag_chunk_with_rules(chunk)
        chunk += f"\nRULES: entry={rules['entry']}, exit={rules['exit']}, risk={rules['risk']}, prob={rules['probability']}"
        # -->
        chunks.append(chunk)

    return chunks


# ----------------------------
# Main pipeline
# ----------------------------
def build_knowledge_base(
    folder_path: str,
    model_name: str = "all-MiniLM-L6-v2",
    store_path: str = "knowledge_engine/store.pkl",  # compatibility file
    faiss_index_path: str = "knowledge_index.faiss",  # new fast index
    sources_path: str = "sources_mapping.pkl",  # new detailed metadata
    batch_size: int = 32,
    save_compatibility_store: bool = True,
):
    """
    Walk folder, extract text, chunk, embed.
    - Always builds FAISS index + detailed sources (for future use)
    - Optionally saves store.pkl (chunks, embeddings, sources) for backward compatibility
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()

    # Load state
    processed_files = load_processed_files()
    in_progress = load_in_progress()

    # Create or load FAISS index (always build fresh for now, but we can resume later)
    index = faiss.IndexFlatL2(dim)
    detailed_sources = []  # list of dicts with full metadata

    # For compatibility store, we'll collect everything
    all_chunks = []
    all_embeddings_list = []  # will vstack at end
    source_filenames = []  # flat list of source filenames (parallel to chunks)

    # Collect all files for progress bar
    all_files = []
    for root, _, files in os.walk(folder_path):
        for filename in files:
            file_path = os.path.join(root, filename)
            all_files.append((root, filename, file_path))

    # Main loop over files
    for root, filename, file_path in tqdm(all_files, desc="Processing files"):
        ext = filename.lower()
        # Supported file types: .txt, .docx, .pdf, and images
        if not (
            ext.endswith(".txt")
            or ext.endswith(".docx")
            or ext.endswith(".pdf")
            or ext.endswith(IMAGE_EXTS)
        ):
            continue

        file_hash = get_file_hash(file_path)

        if file_hash in processed_files:
            tqdm.write(f"[SKIP] Already processed: {filename}")
            continue

        # Load text based on file type
        if ext.endswith(".txt"):
            text = load_txt(file_path)
        elif ext.endswith(".docx"):
            text = load_docx(file_path)
        elif ext.endswith(".pdf"):
            text = load_pdf(file_path)
        elif ext.endswith(IMAGE_EXTS):
            text = load_image(file_path)
        else:
            continue  # shouldn't happen

        if not text.strip():
            logger.warning(f"⚠️ Empty or failed: {filename}")
            continue

        # Determine category
        category = "unknown"
        folder_name = os.path.basename(root).lower()
        if "01_core_strategies" in folder_name or "core" in folder_name:
            category = "core_strategies"
        elif "02_risk_psychology" in folder_name or "risk" in folder_name:
            category = "risk_psychology"
        elif "03_quantitative_models" in folder_name or "quant" in folder_name:
            category = "quantitative_models"
        elif "04_trade_journals" in folder_name or "journal" in folder_name:
            category = "trade_journals"

        # Chunk the text (for images, this will usually produce a single chunk)
        chunks = chunk_text(text)
        if not chunks:
            logger.warning(f"⚠️ No chunks generated for {filename}")
            continue

        # Prepare metadata for each chunk
        chunk_sources = [
            {
                "source": filename,
                "path": os.path.relpath(file_path, folder_path),
                "category": category,
                "file_hash": file_hash,
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ]

        # Resume: where did we leave off for this file?
        start_idx = in_progress.get(file_hash, 0)

        if start_idx >= len(chunks):
            # Already fully processed (should not happen, but handle)
            processed_files[file_hash] = filename
            save_processed_files(processed_files)
            if file_hash in in_progress:
                del in_progress[file_hash]
                save_in_progress(in_progress)
            continue

        remaining_chunks = chunks[start_idx:]
        remaining_sources = chunk_sources[start_idx:]

        tqdm.write(
            f"[PROCESSING] {filename} ({len(remaining_chunks)} chunks remaining)"
        )

        # Process remaining chunks in batches
        for batch_start in range(0, len(remaining_chunks), batch_size):
            batch_end = batch_start + batch_size
            batch_chunks = remaining_chunks[batch_start:batch_end]
            batch_sources = remaining_sources[batch_start:batch_end]

            # Embed batch
            batch_embeddings = model.encode(batch_chunks, show_progress_bar=False)

            # Add to FAISS
            index.add(batch_embeddings.astype(np.float32))

            # Store detailed sources
            detailed_sources.extend(batch_sources)

            # For compatibility store, collect texts, embeddings, and source filenames
            all_chunks.extend(batch_chunks)
            all_embeddings_list.append(batch_embeddings)
            source_filenames.extend([s["source"] for s in batch_sources])

            # Update progress
            current_global_chunk = start_idx + batch_end
            in_progress[file_hash] = current_global_chunk
            save_in_progress(in_progress)

            # Optionally save FAISS incrementally
            faiss.write_index(index, faiss_index_path)
            with open(sources_path, "wb") as f:
                pickle.dump(detailed_sources, f)

        # File fully processed
        processed_files[file_hash] = filename
        save_processed_files(processed_files)
        if file_hash in in_progress:
            del in_progress[file_hash]
            save_in_progress(in_progress)

        tqdm.write(f"✅ Completed: {filename}")

    # Final saves
    faiss.write_index(index, faiss_index_path)
    with open(sources_path, "wb") as f:
        pickle.dump(detailed_sources, f)

    if save_compatibility_store:
        # Combine all embeddings
        all_embeddings = np.vstack(all_embeddings_list)
        store = {
            "chunks": all_chunks,
            "embeddings": all_embeddings,
            "sources": source_filenames,  # flat list of filenames
        }
        with open(store_path, "wb") as f:
            pickle.dump(store, f)
        print(f"💾 Compatibility store saved to {store_path}")

    print(f"\n🎉 Done! FAISS index contains {index.ntotal} vectors.")
    print(f"Index saved to {faiss_index_path}")
    print(f"Detailed sources saved to {sources_path}")


# ----------------------------
# Entry point
# ----------------------------
if __name__ == "__main__":
    # Use your actual data folder
    DATA_FOLDER = r"C:\Users\DELL\Lean\AITrades\knowledge_engine\documents"

    # Ensure output paths point to the knowledge_engine folder
    base_dir = r"C:\Users\DELL\Lean\AITrades\knowledge_engine"
    store_path = os.path.join(base_dir, "store.pkl")
    faiss_path = os.path.join(base_dir, "knowledge_index.faiss")
    sources_path = os.path.join(base_dir, "sources_mapping.pkl")

    build_knowledge_base(
        folder_path=DATA_FOLDER,
        model_name="all-MiniLM-L6-v2",
        store_path=store_path,
        faiss_index_path=faiss_path,
        sources_path=sources_path,
        batch_size=32,
        save_compatibility_store=True,
    )
