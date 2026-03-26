
import streamlit as st
import numpy as np
from PIL import Image
import torch

# -----------------------------
# SEGFORMER (REAL)
# -----------------------------
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

@st.cache_resource
def load_segformer():
    processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512"
    )
    return processor, model

processor, segformer_model = load_segformer()

def segformer_detection(image):
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = segformer_model(**inputs)

    pred = torch.argmax(outputs.logits, dim=1).cpu().numpy()
    return (pred > 0).astype(int)

# -----------------------------
# RISK AGENT
# -----------------------------
def risk_assessment_agent(pred_binary):
    flood_pixels = (pred_binary == 1).sum()
    total_pixels = pred_binary.size
    flood_percentage = (flood_pixels / total_pixels) * 100

    if flood_percentage > 60:
        return flood_percentage, "HIGH"
    elif flood_percentage > 30:
        return flood_percentage, "MEDIUM"
    else:
        return flood_percentage, "LOW"

# -----------------------------
# FORECAST (FAST)
# -----------------------------
def forecast_agent(flood_percentage):
    future = min(flood_percentage * 1.3, 100)

    if future > 75:
        risk = "SEVERE"
    elif future > 50:
        risk = "HIGH"
    elif future > 25:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return future, risk

# -----------------------------
# FLAN-T5 REASONING ✨
# -----------------------------
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

@st.cache_resource
def load_flan():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").to(device)
    return tokenizer, model, device

tokenizer, model, device = load_flan()

def reasoning_agent(flood, risk, future, future_risk):

    prompt_template = """
Flood level is {:.2f}% with {} risk.
Future flood level is {:.2f}% with {} risk.

Explain the situation and give recommendation in 2-3 lines.
"""
    prompt = prompt_template.format(flood, risk, future, future_risk)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        num_beams=4
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# MAP
# -----------------------------
import folium
from streamlit_folium import st_folium

def show_map(future_risk):
    lat, lon = 23.1765, 75.7885

    color = "green"
    if future_risk == "MEDIUM":
        color = "orange"
    elif future_risk in ["HIGH", "SEVERE"]:
        color = "red"

    m = folium.Map(location=[lat, lon], zoom_start=10)

    folium.Circle(
        location=[lat, lon],
        radius=2000,
        color=color,
        fill=True,
        fill_opacity=0.5
    ).add_to(m)

    st_folium(m, width=700)

# -----------------------------
# UI
# -----------------------------
st.title("🌊 Flood Detection AI System")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((256, 256))

    st.image(image, caption="Uploaded Image")

    # Step 1: Detection
    pred = segformer_detection(image)

    # Step 2: Risk
    flood, risk = risk_assessment_agent(pred)

    # Step 3: Forecast
    future, future_risk = forecast_agent(flood)

    # Step 4: AI Reasoning
    summary = reasoning_agent(flood, risk, future, future_risk)

    # Output
    st.subheader("📊 Results")
    st.write("Flood %:", round(flood, 2))
    st.write("Risk:", risk)
    st.write("Future Flood:", round(future, 2))
    st.write("Future Risk:", future_risk)

    st.subheader("🧠 AI Explanation")
    st.write(summary)

    st.subheader("🗺 Flood Risk Map")
    show_map(future_risk)
