import os
import zipfile

def unzip_file(zip_path, extract_to):
    """Helper to safely unzip datasets."""
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"✅ Extracted: {zip_path} → {extract_to}")

# Ensure data folder exists
os.makedirs("data", exist_ok=True)

# === 1️⃣ Yawn-Eye Dataset ===
print("\n=== Downloading yawn-eye-dataset-new ===")
os.system("kaggle datasets download -d dheerajperumandla/yawn-eye-dataset-new -p data/")
if os.path.exists("data/yawn-eye-dataset-new.zip"):
    unzip_file("data/yawn-eye-dataset-new.zip", "data/yawn-eye-dataset-new")

# === 2️⃣ Yawn Dataset ===
print("\n=== Downloading yawn-dataset ===")
os.system("kaggle datasets download -d dheerajperumandla/yawn-dataset -p data/")
if os.path.exists("data/yawn-dataset.zip"):
    unzip_file("data/yawn-dataset.zip", "data/yawn-dataset")

# === 3️⃣ Eye State Dataset (Open/Closed Eyes) ===
print("\n=== Downloading Eye State Dataset ===")
os.system("kaggle datasets download -d talhabhatti/eye-state-dataset -p data/")
if os.path.exists("data/eye-state-dataset.zip"):
    unzip_file("data/eye-state-dataset.zip", "data/eye-state-dataset")

# === 4️⃣ Face State Dataset (Alert / Drowsy) ===
print("\n=== Downloading Face State Dataset ===")
os.system("kaggle datasets download -d mohamedhamadeldin/drowsiness-detection-dataset -p data/")
if os.path.exists("data/drowsiness-detection-dataset.zip"):
    unzip_file("data/drowsiness-detection-dataset.zip", "data/drowsiness-detection-dataset")

print("\n🎯 All datasets are downloaded and extracted inside the 'data/' folder!")
print("📂 You should now have:")
print("  - data/yawn-eye-dataset-new/")
print("  - data/yawn-dataset/")
print("  - data/eye-state-dataset/")
print("  - data/drowsiness-detection-dataset/")
