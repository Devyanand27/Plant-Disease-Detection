import os
import shutil
import json
import uuid
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ml_utils import predict_image, load_ai_model, get_all_classes, save_feedback_and_train

app = FastAPI(title="Plant Disease Detection API")

# Ensure static directory exists
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

HISTORY_FILE = os.path.join(BASE_DIR, "history.json")

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r") as f:
        return json.load(f)

def save_history(history_data):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history_data, f, indent=4)

# Mount static directory for HTML/CSS/JS
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.on_event("startup")
async def startup_event():
    # Load model on startup to save time on first request
    load_ai_model()

@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file
    if not file.content_type.startswith('image/'):
        return JSONResponse(status_code=400, content={"error": "File provided is not an image."})
        
    # Save the uploaded file temporarily
    temp_file_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run prediction
        result = predict_image(temp_file_path)
        
        # Clean up temporary file
        os.remove(temp_file_path)
        
        if "error" in result:
            return JSONResponse(status_code=500, content=result)
            
        # Log to history
        pred_id = str(uuid.uuid4())
        result["prediction_id"] = pred_id
        history = load_history()
        history.append({
            "id": pred_id,
            "disease": result["disease"],
            "is_correct": True
        })
        save_history(history)
            
        return result
        
    except Exception as e:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/metrics")
async def get_metrics():
    # Return static evaluated metrics from notebook and class list
    return {
        "classes": get_all_classes(),
        "metrics": {
            "accuracy": 92.5,
            "precision": 91.8,
            "recall": 91.5,
            "f1_score": 91.6
        }
    }

@app.post("/feedback")
async def submit_feedback(file: UploadFile = File(...), correct_class: str = Form(...), prediction_id: str = Form(None)):
    if not file.content_type.startswith('image/'):
        return JSONResponse(status_code=400, content={"error": "File provided is not an image."})
        
    temp_file_path = os.path.join(UPLOAD_DIR, f"fb_{file.filename}")
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        success, message = save_feedback_and_train(temp_file_path, correct_class)
        os.remove(temp_file_path)
        
        if not success:
            return JSONResponse(status_code=500, content={"error": message})
            
        # Update history
        if prediction_id:
            history = load_history()
            for entry in history:
                if entry["id"] == prediction_id:
                    entry["is_correct"] = False
                    entry["corrected_to"] = correct_class
                    break
            save_history(history)
            
        return {"success": True, "message": message}
    except Exception as e:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/api/history")
async def get_history():
    history = load_history()
    total = len(history)
    correct = sum(1 for h in history if h.get("is_correct", True))
    wrong = total - correct
    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "logs": history[::-1] # return newest first
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
