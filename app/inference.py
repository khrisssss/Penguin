import torch
import os
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification
import torch.nn.functional as F

model = None      # Global variables
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu" #cuda #It moves the model to the GPU (device="cuda") if possible, making predictions 50x faster.

def load_model():
    """ Loads the model. """
    global model, processor, device
    
    # Calculate path
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_file_directory, "..", "models", "penguin-vit-finetuned")
    model_path = os.path.normpath(model_path)
    
    # Load directly 
    processor = ViTImageProcessor.from_pretrained(model_path)
    model = ViTForImageClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()

def predict_penguin(image: Image.Image):
    """ Predicts species.    """
    global model, processor, device
    
    # 1. Preprocess
    inputs = processor(images=image, return_tensors="pt").to(device)

    # 2. Inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 3. Probabilities
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)[0]
    
    # 4. Format Results
    id2label = model.config.id2label
    results = []
    for i, prob in enumerate(probs):
        results.append({
            "species": id2label[i],
            "probability": round(prob.item(), 4)
        })
    
    results.sort(key=lambda x: x["probability"], reverse=True)
    return results