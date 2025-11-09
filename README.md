# Driver Fatigue & Distraction Detection - Starter Repo

**What this contains**
- Scripts to download recommended Kaggle datasets (using Kaggle API).
- Training skeletons for 5 models: face image (MobileNetV2), head-pose (ResNet50), short-video 3D-CNN, temporal LSTM, audio CNN.
- Fusion training script and an inference script to run the full pipeline.
- Dockerfile + requirements for reproducible environment.

**Important**
- This repository provides code and instructions to train models locally or on a GPU VM. It does NOT include pre-trained model weights (you must train them locally; instructions included).
- Use the Kaggle API or download datasets manually from the linked Kaggle pages (links provided in the project plan).

## Quick start (commands)
1. Install Kaggle CLI and set up API token: https://github.com/Kaggle/kaggle-api
   - Place `kaggle.json` in `~/.kaggle/` and `chmod 600` it.
2. Create a Python virtualenv and install dependencies:
   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download datasets (example):
   ```bash
   bash dataset_download.sh
   ```
4. Train a model (example: face model):
   ```bash
   python train_model1_mobilenet.py --data_dir data/face --epochs 30 --batch 32
   ```
5. Train fusion and run inference:
   ```bash
   python fusion_train.py --models_dir saved_models --out fusion_model.pth
   python inference.py --models_dir saved_models --camera 0
   ```

## Datasets (recommended to download)
See the project plan for curated Kaggle datasets (yawning, drowsiness, distracted driver, head-pose, Udacity steering angle). Download commands are in `dataset_download.sh`.

## License & ethics
- Make sure to have consent from participants when collecting in-cab audio/video. Securely store or anonymize PII.
- This code is provided for educational/research purposes.
