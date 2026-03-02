import torch
from .model_loader import load_model

LABELS = [
    "T-shirt/Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

model, processor = load_model()

def predict(image):
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1)

    confidence, predicted_class = torch.max(probs, dim=1)

    predicted_label = LABELS[predicted_class.item()]
    confidence_score = confidence.item()

    return predicted_label, confidence_score