import os
import shutil

# Files and folders to remove
unwanted_files = [
    'app.py',
    'improved_app.py', 
    'train_model.py',
    'monitor_sentiment.py',
    'preprocess_data.py',
    'preprocessed_sentiment_dataset.csv',
    'templates/index.html',
    'templates/improved_index.html',
    'setup.py',
    'run_app.bat',
    '__pycache__',
    '.pytest_cache',
    'venv' if input("Remove venv folder? (y/n): ").lower() == 'y' else None
]

print("🗑️ Cleaning up project...")
for item in unwanted_files:
    if item and os.path.exists(item):
        try:
            if os.path.isdir(item):
                shutil.rmtree(item)
                print(f"Removed folder: {item}")
            else:
                os.remove(item)
                print(f"Removed file: {item}")
        except Exception as e:
            print(f"Could not remove {item}: {e}")

print("✅ Cleanup complete!")