import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"


def generate_contextual_response(label, color, occasion, styling_text, question):

    prompt = f"""
You are a fashion assistant.

Context:
Item: {label}
Color: {color}
Occasion: {occasion}

Styling Advice:
{styling_text}

User Question:
{question}

Answer clearly and specifically.
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload)
        return r.json()["response"]
    except:
        return "LLM is not running. Start Ollama."