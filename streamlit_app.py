"""Streamlit app: Rock-Paper-Scissors classification with four fine-tuned pretrained CNNs."""
import os

os.environ["KERAS_BACKEND"] = "torch"   # must be set before Keras is imported

import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SAMPLE_DIRS = {"RPS test set": ROOT / "test_images", "Real photo": ROOT / "demo_images"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = 224
CLASS_NAMES = ["rock", "paper", "scissors"]
EMOJI = {"rock": "✊", "paper": "✋", "scissors": "✌️"}
REPO_URL = "https://github.com/BerkeArdaTurk21/rps-pretrained-cnn-comparison"

# Every architecture needs its own preprocessing function
PREPROCESS = {
    "ResNet50": keras.applications.resnet.preprocess_input,
    "EfficientNetB0": keras.applications.efficientnet.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "VGG16": keras.applications.vgg16.preprocess_input,
}

st.set_page_config(page_title="Rock-Paper-Scissors · 4 CNNs", page_icon="✌️", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def load_model(name):
    model = keras.models.load_model(MODELS / f"{name}.keras", compile=False)
    # Warm-up call, so the first measured time is not a cold start
    model.predict_on_batch(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32"))
    return model


@st.cache_data
def load_csv(name, **kwargs):
    return pd.read_csv(RESULTS / name, **kwargs)


def to_rgb(im):
    """Same conversion as in the notebook: transparent pixels are composited on white."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return im.convert("RGB")


def predict(name, image):
    model = load_model(name)
    x = np.asarray(image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype="float32")[None]
    start = time.perf_counter()
    probs = np.asarray(model.predict_on_batch(PREPROCESS[name](x)))[0]
    return probs, (time.perf_counter() - start) * 1000


st.title("Rock-Paper-Scissors with four pretrained CNNs")
st.write("VGG16, ResNet50, MobileNetV2 and EfficientNetB0 were pretrained on ImageNet and fine-tuned on the "
         "Rock-Paper-Scissors dataset. Upload a hand image and compare what each model predicts.")

tab_predict, tab_results, tab_about = st.tabs(["Predict", "Model comparison", "About"])

with tab_predict:
    col_input, col_output = st.columns([2, 3], gap="large")

    with col_input:
        source = st.radio("Image source", ["Sample image", "Upload", "Camera"], horizontal=True)
        image, true_label = None, None
        if source == "Upload":
            uploaded = st.file_uploader("Upload a hand image", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                image = to_rgb(Image.open(uploaded))
        elif source == "Camera":
            shot = st.camera_input("Show rock, paper or scissors in front of a plain, light background")
            if shot is not None:
                image = to_rgb(Image.open(shot))
        else:
            samples = {f"{group}: {p.name}": p for group, folder in SAMPLE_DIRS.items()
                       for p in sorted(folder.glob("*")) if p.suffix.lower() in IMG_EXT}
            choice = st.selectbox("Images that were not used for training", list(samples))
            image = to_rgb(Image.open(samples[choice]))
            true_label = samples[choice].name.split("_")[0]
        if image is not None:
            st.image(image, width=320)
            if true_label:
                st.caption(f"True class: **{true_label}** {EMOJI[true_label]}")

    with col_output:
        chosen = st.multiselect("Models", list(PREPROCESS), default=list(PREPROCESS))
        if image is None:
            st.info("Choose or take an image to see the predictions.")
        elif not chosen:
            st.info("Select at least one model.")
        else:
            rows = []
            for name in chosen:
                probs, ms = predict(name, image)
                best = CLASS_NAMES[int(probs.argmax())]
                row = {"Model": name, "Prediction": f"{EMOJI[best]} {best}", "Confidence": float(probs.max())}
                if true_label:
                    row["Correct"] = "✓" if best == true_label else "✗"
                row |= {f"P({c})": float(p) for c, p in zip(CLASS_NAMES, probs)}
                row["Time (ms)"] = round(ms)
                rows.append(row)
            table = pd.DataFrame(rows)

            first = rows[0]
            m1, m2, m3 = st.columns(3)
            m1.metric(f"{first['Model']} says", first["Prediction"])
            m2.metric("Confidence", f"{first['Confidence']:.1%}")
            m3.metric("Inference time", f"{first['Time (ms)']} ms")

            prob_cols = {c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.3f")
                         for c in table.columns if c.startswith("P(")}
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Confidence": st.column_config.NumberColumn(format="%.3f"), **prob_cols})
            if table["Prediction"].nunique() > 1:
                st.warning("The models disagree on this image.")
            st.caption("The models were trained on computer-generated hands on a white background. Real photos, "
                       "busy backgrounds and paper with closed fingers are harder: paper is often predicted as rock.")

with tab_results:
    st.subheader("Official test set (372 images, used only for the final evaluation)")
    st.dataframe(load_csv("comparative_results_table.csv"), hide_index=True, width="stretch")
    st.write("**Computational comparison** (NVIDIA RTX 4060 Laptop GPU, batch size 32 unless stated)")
    st.dataframe(load_csv("table4_computational.csv"), hide_index=True, width="stretch")
    st.write("**Feature extraction vs fine-tuning** (stage selected by validation loss; test shown for analysis only)")
    st.dataframe(load_csv("stage_comparison.csv").round(4), hide_index=True, width="stretch")
    with st.expander("Per-class precision, recall and F1"):
        st.dataframe(load_csv("per_class_metrics.csv").round(4), hide_index=True, width="stretch")
    for fname in ("fig1_accuracy_curves.png", "fig2_loss_curves.png", "fig4_confusion_matrices.png",
                  "fig5_size_inference.png"):
        st.image(str(FIGURES / fname), width="stretch")
    st.image(str(FIGURES / "fig3_accuracy_f1.png"), width=700)

with tab_about:
    env = {"Keras": keras.__version__, "backend": keras.backend.backend(), "PyTorch": torch.__version__,
           "Streamlit": st.__version__}
    st.markdown(f"""
**Training.** Same protocol for all four models: 224×224 input, batch 32, Adam, seed 42, the same augmentation.
First only the new 3-class head was trained (learning rate 1e-4, 15 epochs), then the last stage of the backbone was
fine-tuned (1e-5, 10 epochs). The checkpoint with the lowest validation loss was kept.

**Dataset.** [Rock-Paper-Scissors](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors) by Laurence
Moroney (CC BY 2.0): 2,520 training and 372 test images. Real demo photos: Wikimedia Commons, CC BY-SA 3.0, see
`demo_images/CREDITS.md`.

**Source code, notebook and report:** [{REPO_URL.removeprefix('https://')}]({REPO_URL})
""")
    st.caption("Running with " + ", ".join(f"{k} {v}" for k, v in env.items())
               + ". Academic project for the Deep Learning lab at Vizja University.")
