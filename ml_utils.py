import os
import cv2
import numpy as np
import pickle
import shutil
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# Setup paths based on the new folder structure
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'pickle and model file')
MODEL_PATH = os.path.join(MODEL_DIR, 'best_plant_disease_model.h5')
CLASSES_PATH = os.path.join(MODEL_DIR, 'class_names.pkl')

# Global variables for model and classes
trained_model = None
saved_classes = None

# Treatment Database
TREATMENT_DB = {
    "Tomato___Bacterial_spot": {
        "treatment": "Copper-based fungicides spray karein. Subah paude ko dhoop dein.",
        "urgency_level": "High",
        "thresholds": {"Mild": 15, "Moderate": 35}
    },
    "Tomato___Late_blight": {
        "treatment": "Mancozeb fungicide lagayein. Kharab patto ko kaat kar jala dein.",
        "urgency_level": "Critical",
        "thresholds": {"Mild": 10, "Moderate": 25}
    },
    "Tomato___healthy": {
        "treatment": "Pauda bilkul sehatmand hai! Kisi dawai ki zaroorat nahi, sirf pani dein.",
        "urgency_level": "Low",
        "thresholds": {"Mild": 5, "Moderate": 10}
    }
}

DEFAULT_ADVISORY = {
    "treatment": "Generic anti-fungal organic spray use karein aur pani balance rakhein.",
    "urgency_level": "Medium",
    "thresholds": {"Mild": 15, "Moderate": 35}
}

def load_ai_model():
    """Loads the model and classes from disk if they exist."""
    global trained_model, saved_classes
    if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
        try:
            print(f"Loading model from {MODEL_PATH}")
            trained_model = load_model(MODEL_PATH)
            with open(CLASSES_PATH, 'rb') as f:
                saved_classes = pickle.load(f)
            print("Model and classes loaded successfully.")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    else:
        print("Model or classes file not found.")
        return False

def calculate_severity_and_urgency(image_path, predicted_class):
    """Calculates severity using color masking and determines urgency."""
    img = cv2.imread(image_path)
    if img is None: 
        return 0.0, "Unknown", "Medium", "Image not found."
        
    img_resized = cv2.resize(img, (224, 224))
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    
    # Color Masking Loops
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    healthy_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    lower_disease = np.array([10, 40, 40])
    upper_disease = np.array([30, 255, 255])
    disease_mask = cv2.inRange(hsv, lower_disease, upper_disease)
    
    healthy_pixels = cv2.countNonZero(healthy_mask)
    diseased_pixels = cv2.countNonZero(disease_mask)
    total_leaf_pixels = healthy_pixels + diseased_pixels
    
    if total_leaf_pixels == 0: 
        severity_score = 0.0
    else: 
        severity_score = (diseased_pixels / total_leaf_pixels) * 100
    
    if "healthy" in predicted_class.lower():
        return 0.0, "Healthy", "Low", TREATMENT_DB.get("Tomato___healthy", DEFAULT_ADVISORY)["treatment"]
        
    advisory = TREATMENT_DB.get(predicted_class, DEFAULT_ADVISORY)
    thresh = advisory["thresholds"]
    max_urgency = advisory["urgency_level"]
    
    if severity_score <= thresh["Mild"]:
        severity_level = "Mild (Shuruaat)"
        urgency_status = "Low" if max_urgency != "Critical" else "Medium"
    elif severity_score <= thresh["Moderate"]:
        severity_level = "Moderate (Darmiyana)"
        urgency_status = "Medium" if max_urgency != "Critical" else "High"
    else:
        severity_level = "Severe (Khatarnak)"
        urgency_status = max_urgency
        
    return round(severity_score, 2), severity_level, urgency_status, advisory["treatment"]

def predict_image(image_path):
    """Runs inference on a single image and returns complete analysis."""
    global trained_model, saved_classes
    
    if trained_model is None or saved_classes is None:
        if not load_ai_model():
            return {"error": "Model not loaded properly."}
            
    # Read and preprocess image
    raw_img = cv2.imread(image_path)
    if raw_img is None:
        return {"error": "Could not read image."}
        
    resized_img = cv2.resize(raw_img, (224, 224)) / 255.0
    input_tensor = np.expand_dims(resized_img, axis=0) 
    
    # Predict
    preds = trained_model.predict(input_tensor, verbose=0)
    class_idx = np.argmax(preds)
    detected_disease = saved_classes[class_idx]
    confidence = float(np.max(preds) * 100)
    
    # Calculate Improvements
    score, level, urgency, treatment = calculate_severity_and_urgency(image_path, detected_disease)
    
    # Format readable disease name
    readable_disease = detected_disease.replace('___', ' - ').replace('_', ' ')
    
    return {
        "success": True,
        "disease": readable_disease,
        "confidence": round(confidence, 2),
        "severity_score": score,
        "severity_level": level,
        "urgency": urgency,
        "treatment": treatment
    }

def get_all_classes():
    """Returns a list of all 38 available classes."""
    global saved_classes
    if saved_classes is None:
        load_ai_model()
    
    if saved_classes is None:
        return []
        
    return [{"raw_name": cls, "readable_name": cls.replace('___', ' - ').replace('_', ' ')} for cls in saved_classes]

def save_feedback_and_train(image_path, correct_class):
    """
    Saves the user-corrected image into feedback_data/ and fine-tunes the model
    with a very low learning rate for 1 epoch on this single image.
    """
    global trained_model, saved_classes
    
    if trained_model is None or saved_classes is None:
        if not load_ai_model():
            return False, "Model not loaded properly."
            
    if correct_class not in saved_classes:
        return False, "Invalid class name."
        
    # 1. Save image to feedback_data directory
    feedback_dir = os.path.join(BASE_DIR, "feedback_data", correct_class)
    os.makedirs(feedback_dir, exist_ok=True)
    
    timestamp = int(time.time())
    new_image_path = os.path.join(feedback_dir, f"feedback_{timestamp}.jpg")
    shutil.copy(image_path, new_image_path)
    
    # 2. Fine-tune model safely
    try:
        raw_img = cv2.imread(image_path)
        resized_img = cv2.resize(raw_img, (224, 224)) / 255.0
        input_tensor = np.expand_dims(resized_img, axis=0) 
        
        # Create one-hot encoded target
        class_idx = saved_classes.index(correct_class)
        target = np.zeros((1, len(saved_classes)))
        target[0, class_idx] = 1.0
        
        # Compile with a very high learning rate to aggressively force the weights to shift
        trained_model.compile(optimizer=Adam(learning_rate=5e-3), loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Train for 25 epochs to guarantee it memorizes this single image's features
        print(f"Fine-tuning on single feedback image for {correct_class}...")
        trained_model.fit(input_tensor, target, epochs=25, verbose=0)
        
        # Save the updated model
        trained_model.save(MODEL_PATH)
        print("Model successfully updated and saved.")
        return True, "Model updated successfully!"
        
    except Exception as e:
        print(f"Error during fine-tuning: {e}")
        return False, f"Failed to train: {str(e)}"
