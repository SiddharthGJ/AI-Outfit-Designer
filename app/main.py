import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from PIL import Image

from app.pipeline.detection import run_detection
from pipeline.styling import run_styling
from agent.chat_agent import generate_contextual_response


# PAGE CONFIG
st.set_page_config(layout="wide")

st.markdown("<h1 style='text-align:center;'>👗 Hybrid AI Outfit Advisor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Analyze garments and generate intelligent styling insights</p>", unsafe_allow_html=True)
st.markdown("---")


# SESSION STATE
if "data" not in st.session_state:
    st.session_state.data = {}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

data = st.session_state.data


# HELPER — PARSE LLM STRUCTURED TEXT
def parse_llm_output(text):

    lines = text.splitlines()
    structured = {}
    analysis_lines = []

    for line in lines:
        if ":" in line and "/10" in line:
            key, value = line.split(":", 1)
            structured[key.strip()] = value.strip()
        elif line.strip().lower().startswith("analysis"):
            continue
        else:
            analysis_lines.append(line)

    return structured, "\n".join(analysis_lines).strip()



# IMAGE UPLOAD
uploaded = st.file_uploader("Upload Clothing Image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded)
    st.session_state.data["image"] = image


# ANALYZE GARMENT

if uploaded and st.button("Analyze Garment"):

    progress = st.progress(0)
    status = st.empty()

    status.text("Running detection pipeline...")
    progress.progress(40)

    result = run_detection(st.session_state.data["image"])

    progress.progress(100)
    status.text("Detection complete ✓")

    st.session_state.data.update(result)
    data = st.session_state.data


# MAIN TWO COLUMN LAYOUT
if data.get("image"):

    col_left, col_right = st.columns([1, 1])

    # -------- LEFT --------
    with col_left:
        st.image(data["image"], use_container_width=True)

    # -------- RIGHT --------
    with col_right:

        if data.get("label"):

            st.subheader("🔎 Detection Result")
            st.write(f"**Item:** {data['label']}")
            st.write(f"**Color:** {data['color']}")

        else:
            st.info("Analyze the garment to see results.")


# STYLING SECTION
if data.get("label"):

    st.markdown("---")
    st.subheader("👔 Generate Styling")

    occasion = st.selectbox(
        "Occasion",
        ["Casual", "Date Night", "Business Casual",
         "Formal Event", "Travel", "Party"]
    )

    if st.button("Generate Styling Tips"):

        progress = st.progress(0)
        status = st.empty()

        status.text("Preparing stylist engine...")
        progress.progress(25)

        status.text("Generating concise styling insights...")
        progress.progress(60)

        raw_output = run_styling(
            data["label"],
            occasion,
            data["color"]
        )

        progress.progress(80)

        structured_ratings, analysis_text = parse_llm_output(raw_output)

        progress.progress(100)
        status.text("Styling complete ✓")

        st.session_state.data["styling"] = analysis_text
        st.session_state.data["llm_ratings"] = structured_ratings

        data = st.session_state.data

    if data.get("llm_ratings"):

        st.markdown("### 🤖 AI Style Score")

        cols = st.columns(len(data["llm_ratings"]))

        for i, (key, value) in enumerate(data["llm_ratings"].items()):
            cols[i].metric(key, value)

    if data.get("styling"):
        st.markdown("### 💡 Concise Styling Guide")
        st.write(data["styling"])


# AI ASSISTANT

if data.get("label"):

    st.markdown("---")
    st.subheader("💬 AI Outfit Assistant")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("Ask anything about this outfit...")

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        response = generate_contextual_response(
            label=data["label"],
            color=data["color"],
            occasion=occasion,
            styling_text=data.get("styling", ""),
            question=question
        )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })

        st.rerun()