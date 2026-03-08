# organize_documents.py
import shutil
from pathlib import Path

def organize_documents():
    """Organize existing documents into categorized folders"""
    base_path = Path("knowledge_engine/documents")
    
    # Create category folders
    categories = {
        '01_core_strategies': ['strategy', 'trading', 'system', 'method'],
        '02_risk_psychology': ['psychology', 'risk', 'mindset', 'discipline'],
        '03_quantitative_models': ['quant', 'statistical', 'algorithm', 'model'],
        '04_trade_journals': ['journal', 'log', 'notes', 'diary']
    }
    
    # Move existing files
    for file in base_path.glob("*"):
        if file.is_file():
            moved = False
            file_lower = file.name.lower()
            
            for category, keywords in categories.items():
                if any(keyword in file_lower for keyword in keywords):
                    dest = base_path / category / file.name
                    shutil.move(str(file), str(dest))
                    print(f"Moved {file.name} to {category}/")
                    moved = True
                    break
            
            if not moved:
                # Move to core strategies by default
                dest = base_path / "01_core_strategies" / file.name
                shutil.move(str(file), str(dest))
                print(f"Moved {file.name} to 01_core_strategies/ (default)")

if __name__ == "__main__":
    organize_documents()