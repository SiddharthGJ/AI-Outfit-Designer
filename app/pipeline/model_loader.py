from transformers import ViTForImageClassification, ViTImageProcessor
import torch

MODEL_PATH = "models/vit_fashion_model"

def load_model():
    model = ViTForImageClassification.from_pretrained(MODEL_PATH)
    processor = ViTImageProcessor.from_pretrained(MODEL_PATH)

    model.eval()

    return model, processor