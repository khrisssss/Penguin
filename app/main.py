from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional, List
import base64
import io
from PIL import Image
import os
from fastapi import FastAPI, Request


# Import our modules
from app.inference import predict_penguin, load_model
from app.database import init_db, log_request, get_logs

app = FastAPI(title="Penguin Identifier API")
templates = Jinja2Templates(directory="app/templates")

# --- Startup Event ---
@app.on_event("startup")
async def startup_event():
    init_db()     # Create DB table
    load_model()  # Load AI Model into GPU memory

# --- Input Model ---
class PenguinInput(BaseModel):
    image: Optional[str] = None # Base64 string
    location: Optional[str] = None
    beak_shape: Optional[str] = None

# --- Routes ---
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """
    Serves the user interface for uploading images.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict_species(input_data: PenguinInput):
    prediction_result = []
    
    if input_data.image:
        try:
            # 1. Decode Base64 Image
            # Handle standard base64 or data-url (data:image/jpeg;base64,...)
            if "," in input_data.image:
                clean_b64 = input_data.image.split(",")[1]
            else:
                clean_b64 = input_data.image
            
            image_bytes = base64.b64decode(clean_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            # 2. Run Inference
            prediction_result = predict_penguin(image)
            
        except Exception as e:
            prediction_result = [{"error": str(e)}]
    else:
        prediction_result = [{"species": "No Image Provided", "probability": 0.0}]

    # 3. Log to DB
    log_request(input_data.dict(), prediction_result)

    return {"results": prediction_result}

@app.get("/logs", response_class=HTMLResponse)
async def view_logs(request: Request):
    # Fetch last 50 logs
    logs = get_logs(limit=50)
    return templates.TemplateResponse("logs.html", {"request": request, "logs": logs})