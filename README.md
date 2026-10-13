# 🌿 Plant Disease Detection API

Leaf-image disease classifier (38 PlantVillage classes) with a colour-based severity estimate, urgency level and basic treatment advice, served through a FastAPI REST API.

Inspired by the paper *Plant Leaf Disease Detection using MobileNetV2* (DOI: [10.1051/itmconf/20257901021](https://doi.org/10.1051/itmconf/20257901021)). The paper only classifies; this project adds severity, urgency, treatment advice and a feedback endpoint, and serves everything over an API.

## Features

- Multi-class image classification (38 classes, healthy and diseased leaves)
- Transfer learning with MobileNetV2 (ImageNet weights, frozen base)
- Severity score (0–100%) from HSV colour masking with OpenCV
- Urgency level (Low / Medium / High / Critical) from disease type + severity
- Treatment advice lookup (see Limitations)
- REST API with automatic Swagger docs at `/docs`
- Feedback endpoint to submit a corrected label (experimental)

## Tech stack

Python, FastAPI, Uvicorn, TensorFlow/Keras, OpenCV, NumPy, scikit-learn (evaluation only)

## Project structure

```text
Plant-Disease-Detection/
├── app.py                          # FastAPI app and routes
├── ml_utils.py                     # model loading, prediction, severity/urgency logic
├── model_code.py                   # training and evaluation code (exported from the notebook)
├── Plant Disease Detection.ipynb   # training and evaluation notebook
├── feedback_data/                  # images submitted through /feedback
├── requirements.txt
└── README.md
```

## Model and results

| Item | Value |
| --- | --- |
| Dataset | PlantVillage, colour images, 38 classes |
| Base model | MobileNetV2 (ImageNet), frozen |
| Head | GlobalAveragePooling2D → Dropout(0.2) → Dense(38, softmax) |
| Input size | 224 × 224, pixels scaled by 1/255 |
| Augmentation | rotation 20°, zoom 0.2, horizontal flip |
| Split | 80% train / 20% validation (no separate test set) |
| Training | 5 epochs, Adam, categorical cross-entropy, early stopping |
| **Validation accuracy** | **92.5%** |
| Precision / Recall / F1 (weighted) | 91.8% / 91.5% / 91.6% |

For comparison, the reference paper reports 94.32% validation accuracy after 20 epochs. This project trained for 5 epochs on CPU only, so the numbers are not directly comparable.

## Model files

The trained model is not stored in this repository. To run the API, place these files in a folder named `pickle and model file/` next to `app.py`:

- `best_plant_disease_model.h5`
- `class_names.pkl`

Train them with the notebook (`Plant Disease Detection.ipynb`), or download them from: **[add your link here]**

## Getting started

```bash
git clone https://github.com/Devyanand27/Plant-Disease-Detection.git
cd Plant-Disease-Detection
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the interactive API docs.

## API endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/predict` | Upload a leaf image (`file`). Returns disease, confidence, severity score and level, urgency, treatment. |
| POST | `/feedback` | Upload an image with `correct_class` (and optional `prediction_id`) to record a correction. |
| GET | `/metrics` | Returns the class list and stored evaluation metrics. |
| GET | `/api/history` | Returns prediction history and correct/wrong counts. |

Example:

```bash
curl -X POST -F "file=@leaf.jpg" http://localhost:8000/predict
```

Example response:

```json
{
  "success": true,
  "disease": "Tomato - Late blight",
  "confidence": 97.31,
  "severity_score": 18.4,
  "severity_level": "Moderate (Darmiyana)",
  "urgency": "High",
  "treatment": "...",
  "prediction_id": "uuid"
}
```

## How severity is calculated

The image is converted to HSV. Green pixels (hue 35–85) count as healthy leaf and brown/yellow pixels (hue 10–30) count as diseased. Severity = diseased / (healthy + diseased) × 100. The score is compared with per-disease thresholds (default: Mild ≤ 15%, Moderate ≤ 35%, otherwise Severe) and combined with the disease's base urgency. This is a rule-based estimate, not a trained model.

## Limitations

- PlantVillage images are taken in controlled conditions; accuracy on real field photos is likely lower.
- Severity is colour-based, so soil, shadows or discoloured backgrounds can distort it.
- The treatment database has entries for 3 classes (Tomato bacterial spot, Tomato late blight, Tomato healthy). Other classes get generic advice.
- The `/feedback` endpoint fine-tunes the loaded model on a single image and overwrites the saved model. It is experimental and should be replaced by reviewed, offline batch retraining in production.
- No authentication, rate limiting or upload size limit yet.
- Evaluation uses a validation split, not a held-out test set.

## Roadmap

- Held-out test set and per-class metrics in the README
- Replace single-image fine-tuning with stored feedback and offline retraining
- Run inference in a thread pool and convert images from BGR to RGB before prediction
- Unique upload filenames, size limits and authentication
- Complete treatment advice for all 38 classes
- Unit tests with `pytest`

## License

MIT. See `LICENSE`.

## Acknowledgments

PlantVillage dataset, TensorFlow/Keras, FastAPI, and the reference paper above.

## Contact

nanddevya27@gmail.com
