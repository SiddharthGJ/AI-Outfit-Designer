import ollama


def run_styling(label, occasion, color):

    prompt = f"""
You are a professional fashion stylist.

Garment: {label}
Color: {color}
Occasion: {occasion}

IMPORTANT:
You MUST respond EXACTLY in this format.
Do NOT add anything else.

Formality: <number>/10
Versatility: <number>/10
Trendiness: <number>/10

Analysis:
Write a concise professional explanation between 120 and 160 words.
No bullet points.
No emojis.
No extra headings.
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.3,
            "num_predict": 220
        }
    )

    return response["message"]["content"]