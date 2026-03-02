import torch
import open_clip
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_clip():
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai"
    )
    model = model.to(device)
    model.eval()
    return model, preprocess, device


def clip_predict(image: Image.Image, labels, model, preprocess, device):
    image_input = preprocess(image).unsqueeze(0).to(device)
    text_tokens = open_clip.tokenize(labels).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_tokens)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).softmax(dim=-1)

    probs = similarity.cpu().numpy()[0]
    idx = probs.argmax()

    return labels[idx], float(probs[idx])