import base64
import json
import requests
from pathlib import Path
import time
import os

# ===== OLLAMA CONFIGURATION =====
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llava"  # or "bakllava", "moondream"
PROCESSED_LOG = "processed_images.json"  # file to track processed images
# ================================


def load_processed():
    """Load set of already processed image filenames."""
    if os.path.exists(PROCESSED_LOG):
        with open(PROCESSED_LOG, "r") as f:
            return set(json.load(f))
    return set()


def save_processed(processed):
    """Save processed image filenames."""
    with open(PROCESSED_LOG, "w") as f:
        json.dump(list(processed), f, indent=2)


def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_pattern_from_image(image_path):
    """Send image to local Ollama vision model and get pattern JSON."""
    base64_image = encode_image(image_path)

    prompt = (
        "You are an expert in technical analysis and price action trading. "
        "Analyze this trading chart image. Identify any price patterns shown. "
        "For each pattern, provide a JSON object with the following fields:\n"
        "- name: pattern name (e.g., 'qm_quick_retest', 'double_ssr', '3_drive')\n"
        "- structure: list of steps, each with type (swing_high, swing_low, pullback, retest, confirmation) "
        "and relevant parameters (max_retrace, tolerance, candlestick, etc.)\n"
        "- entry: entry rule description\n"
        "- exit: exit rule description\n"
        "- stop_loss: where to place stop loss\n"
        "- success_rate: if mentioned (as percentage string)\n"
        "- risk_adjustment: number (default 1.0)\n"
        "Output only valid JSON, no extra text."
    )

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "images": [base64_image],
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        result = response.json()
        content = result["response"]

        # Remove markdown code fences if present
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]

        return json.loads(content.strip())
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return None


def main():
    # Change this to your image folder if needed
    images_folder = Path("knowledge_engine/documents/04_trade_journals")
    pattern_file = Path("patterns.json")

    # Load already processed images
    processed = load_processed()
    print(f"Previously processed images: {len(processed)}")

    # Load existing patterns
    if pattern_file.exists():
        with open(pattern_file, "r") as f:
            patterns = json.load(f)
        print(f"Loaded {len(patterns)} existing patterns")
    else:
        patterns = {}

    # Find all image files
    image_extensions = ("*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp")
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_folder.glob(ext))

    print(f"Found {len(image_files)} total images in folder")
    # Filter out already processed images (by filename)
    to_process = [img for img in image_files if img.name not in processed]
    print(f"New images to process: {len(to_process)}")

    for img_path in to_process:
        print(f"\nProcessing {img_path.name}...")

        try:
            new_patterns = extract_pattern_from_image(str(img_path))

            if new_patterns:
                if isinstance(new_patterns, dict):
                    if "name" in new_patterns:
                        pattern_name = new_patterns["name"]
                        patterns[pattern_name] = new_patterns
                        print(f"  ✅ Added pattern: {pattern_name}")
                    else:
                        patterns.update(new_patterns)
                        print(f"  ✅ Added {len(new_patterns)} patterns")
                elif isinstance(new_patterns, list):
                    for p in new_patterns:
                        if "name" in p:
                            patterns[p["name"]] = p
                    print(f"  ✅ Added {len(new_patterns)} patterns")

            # Save patterns after each image
            with open(pattern_file, "w") as f:
                json.dump(patterns, f, indent=2)

            # Mark image as processed
            processed.add(img_path.name)
            save_processed(processed)
            print(f"  💾 Saved patterns and marked {img_path.name} as done.")

            time.sleep(0.5)  # small delay to avoid overloading the local server

        except Exception as e:
            print(f"  ❌ Failed: {e}")

    print(f"\n✅ Done! Total patterns: {len(patterns)}")


if __name__ == "__main__":
    main()
