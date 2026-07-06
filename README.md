# 🌿 Plant Disease Detection AI

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange)

## 📌 Overview
AI-powered system to detect plant diseases from leaf images using deep learning (TensorFlow/Keras). Supports 38 classes from the **PlantVillage** dataset, including healthy and diseased leaves of various crops.

## ✨ Features
- Multi‑class image classification (38 classes)
- Transfer learning with MobileNetV2 / ResNet50
- Data augmentation pipeline
- Evaluation metrics & visualizations
- Flask API for deployment

## 🧰 Tech Stack
- Python 3.8+
- TensorFlow / Keras
- OpenCV, NumPy, Pandas
- Matplotlib, Seaborn
- Flask (optional)

## 📋 Prerequisites
- Python 3.8+ installed
- `pip` package manager
- (Optional) Virtual environment

## ⚙️ Installation

Clone the repository (or download the code):
```bash
git clone https://github.com/Devyanand27/Plant-Disease-Detection.git
cd Plant-Disease-Detection
Create and activate a virtual environment (recommended):

bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
Install dependencies:

bash
pip install -r requirements.txt
If no requirements.txt exists, install manually:

bash
pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn flask
📁 Dataset Structure
We use the PlantVillage dataset (38 classes).
Download from: https://data.mendeley.com/datasets/tywbtsjrjv/1
Or clone the GitHub mirror:

bash
git clone https://github.com/spMohanty/PlantVillage-Dataset
cd PlantVillage-Dataset/raw
The dataset contains three sub‑folders – choose one variant (we recommend color/):

text
raw/
├── color/           # RGB images (original)
├── grayscale/       # Grayscaled version
└── segmented/       # Segmented and colour‑corrected
Inside each folder, you have 38 class‑named subfolders (e.g., Apple___Apple_scab/, Tomato___healthy/, etc.).

Organise your project folder as follows (copy the chosen variant into your project):

text
Plant-Disease-Detection/
├── dataset/
│   ├── train/       # 70% of images
│   ├── validation/  # 15% of images
│   └── test/        # 15% of images
│       (each containing the 38 class subfolders)
├── models/
├── src/
├── app.py
├── config.py
└── ...
Update the dataset path in config.py (or directly in training scripts) to point to your dataset/ folder.

🚀 Training the Model
Adjust parameters (image size, batch size, epochs) in train.py or config.py.

Run training:

bash
python train.py
Outputs:

Trained model: plant_disease_model.h5

Training plots: accuracy.png, loss.png

Confusion matrix: confusion_matrix.png

📊 Evaluation
Evaluate on the test set:

bash
python evaluate.py --model plant_disease_model.h5 --dataset ./dataset/test
🔍 Single Image Prediction
Predict the disease for one leaf image:

bash
python predict.py --image path/to/leaf.jpg --model plant_disease_model.h5
🌐 Deployment (Flask API)
Start the server:

bash
python app.py
Send a POST request with an image:

bash
curl -X POST -F "image=@leaf.jpg" http://localhost:5000/predict
Response: JSON with predicted_class and confidence.

📂 Project Structure
text
Plant-Disease-Detection/
├── dataset/               # Training/validation/test images
├── models/                # Saved models (.h5)
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── model.py
│   ├── data_loader.py
│   └── utils.py
├── app.py                 # Flask API
├── requirements.txt
├── config.py              # Paths & hyperparameters
└── README.md
🛠️ Troubleshooting
Issue	Solution
Out of memory	Reduce BATCH_SIZE or image size.
Low accuracy	Add more data, adjust learning rate, or try a different backbone.
File not found	Verify paths in config.py.
CUDA errors	Install TensorFlow GPU version compatible with your CUDA.
🤝 Contributing
Fork the repo, create a feature branch, commit, push, and open a pull request.

📜 License
MIT License – see LICENSE file.

🙏 Acknowledgments
PlantVillage dataset

TensorFlow / Keras community

📧 Contact
Email: nanddevya27@gmail.com
Project Link: https://github.com/Devyanand27/Plant-Disease-Detection

Happy Planting! 🌱
