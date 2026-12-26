import streamlit as st
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="LeafLens | Plant Disease Assessment",
    page_icon="L",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. SCIENTIFIC MINIMAL UI
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

:root {
    --background: #FAFAF7;
    --surface: #FFFFFF;
    --text: #252B26;
    --muted: #777F75;
    --border: #E4E7DF;
    --accent: #536D50;
    --accent-light: #EDF2EA;
}

.stApp {
    background: var(--background);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #F2F3EE;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: -0.6px;
}

h1 {
    font-size: 30px !important;
    font-weight: 600 !important;
}

h2 {
    font-size: 21px !important;
    font-weight: 600 !important;
}

h3 {
    font-size: 16px !important;
    font-weight: 600 !important;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

.small-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

.muted {
    color: var(--muted);
    font-size: 13px;
}

.brand {
    color: #344C34;
    font-size: 23px;
    font-weight: 700;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 1.5px;
    margin-top: -5px;
}

.section-heading {
    font-size: 17px;
    font-weight: 600;
    margin-top: 28px;
    margin-bottom: 5px;
}

.section-description {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 18px;
}

.result-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 23px;
}

.result-category {
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.result-disease {
    font-size: 23px;
    font-weight: 600;
    color: #344C34;
    margin-top: 10px;
    margin-bottom: 12px;
    overflow-wrap: anywhere;
}

.result-confidence {
    font-size: 34px;
    font-weight: 600;
    color: #344C34;
    font-family: 'DM Mono', monospace;
}

.metric-box {
    background: #FFFFFF;
    border: 1px solid var(--border);
    padding: 15px;
    border-radius: 5px;
}

.metric-label {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 19px;
    font-weight: 500;
    margin-top: 7px;
}

hr {
    border-color: var(--border) !important;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #B9C3B3;
    border-radius: 5px;
    padding: 12px;
}

div.stButton > button {
    background: #536D50;
    color: white;
    border: 1px solid #536D50;
    border-radius: 4px;
    font-weight: 500;
    min-height: 40px;
}

div.stButton > button:hover {
    background: #3E573C;
    color: white;
    border-color: #3E573C;
}

.stProgress > div > div > div > div {
    background-color: #71886A;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    padding: 13px;
    border-radius: 5px;
}

.footer {
    color: var(--muted);
    font-size: 11px;
    border-top: 1px solid var(--border);
    padding-top: 18px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    model_path = Path("plant_disease_model.keras")
    class_path = Path("class_names.json")

    if not model_path.exists():
        raise FileNotFoundError("Model file not found.")

    if not class_path.exists():
        raise FileNotFoundError("Class names file not found.")

    model = tf.keras.models.load_model(model_path)

    with open(class_path, "r") as file:
        class_names = json.load(file)

    return model, class_names


try:
    model, class_names = load_model()
    model_error = None

except Exception as e:
    model = None
    class_names = []
    model_error = str(e)


# =====================================================
# 4. GRAD-CAM FUNCTION
# =====================================================

def generate_gradcam(model, image_array, class_index):

    # Find nested MobileNetV2 model
    base_index = next(
        i for i, layer in enumerate(model.layers)
        if isinstance(layer, tf.keras.Model)
    )

    base_model = model.layers[base_index]

    # Find preprocessing layer
    rescaling_layer = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Rescaling)
    )

    # Reuse trained classification head
    head_layers = model.layers[base_index + 1:]

    grad_input = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = rescaling_layer(grad_input)

    feature_maps = base_model(
        x,
        training=False
    )

    x = feature_maps

    for layer in head_layers:
        x = layer(x)

    grad_model = tf.keras.Model(
        inputs=grad_input,
        outputs=[feature_maps, x]
    )

    input_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_tensor
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">LeafLens</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-subtitle">PLANT PATHOLOGY RESEARCH TOOL</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Disease Assessment",
            "Model Information"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**MODEL DETAILS**")

    st.caption("Architecture")
    st.write("MobileNetV2")

    st.caption("Classification classes")
    st.write(str(len(class_names)))

    st.caption("Input resolution")
    st.write("224 × 224 pixels")

    st.divider()

    st.caption(
        "Plant Disease Classification System"
    )

    st.caption(
        "Deep Learning · Explainable AI"
    )


# =====================================================
# 6. MODEL ERROR HANDLING
# =====================================================

if model_error:

    st.error(
        "Unable to load the classification model."
    )

    st.code(model_error)

    st.info(
        "Check that plant_disease_model.keras and "
        "class_names.json are in the application directory."
    )

    st.stop()


# =====================================================
# 7. MODEL INFORMATION PAGE
# =====================================================

if page == "Model Information":

    st.markdown(
        '<div class="small-label">DOCUMENTATION / MODEL</div>',
        unsafe_allow_html=True
    )

    st.title("Model information")

    st.markdown(
        "Technical details of the plant disease classification system."
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric("Architecture", "MobileNetV2")
    c2.metric("Input resolution", "224 × 224")
    c3.metric("Output classes", len(class_names))

    st.markdown("### Architecture overview")

    st.write("""
    The classification pipeline uses MobileNetV2 with
    transfer learning from ImageNet pretrained weights.

    The pretrained feature extractor is followed by a
    custom classification head trained to distinguish
    plant disease categories.
    """)

    st.markdown("### Classification categories")

    for i, name in enumerate(class_names, start=1):
        st.write(f"{i}. {name}")

    st.markdown("### Explainability")

    st.write("""
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    is used to visualize regions contributing to the
    classification output.
    """)

    st.markdown("### Important limitation")

    st.warning("""
    Model predictions are based on the classes represented
    in the training dataset. Predictions on unfamiliar
    plant species, backgrounds, or field conditions may
    be unreliable.
    """)

    st.stop()


# =====================================================
# 8. DISEASE ASSESSMENT PAGE
# =====================================================

st.markdown(
    '<div class="small-label">PLANT HEALTH / IMAGE CLASSIFICATION</div>',
    unsafe_allow_html=True
)

st.title("Disease assessment")

st.markdown(
    '<div class="muted">Upload a plant leaf specimen to analyse its '
    'visual characteristics and identify a possible disease category.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-heading">Specimen upload</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">Supported formats: JPG, JPEG and PNG</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Select specimen image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)


if uploaded_file is None:

    st.info(
        "No specimen selected. Upload a leaf image to begin assessment."
    )

    st.markdown(
        '<div class="footer">LeafLens · Plant Disease Classification · '
        'Academic Research Prototype</div>',
        unsafe_allow_html=True
    )

    st.stop()


# =====================================================
# 9. IMAGE PREPROCESSING
# =====================================================

try:

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    resized_image = image.resize(
        (224, 224)
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

except Exception as e:

    st.error(
        f"Image processing failed: {e}"
    )

    st.stop()


# =====================================================
# 10. MODEL PREDICTION
# =====================================================

with st.spinner("Processing specimen..."):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

predicted_index = int(
    np.argmax(predictions)
)

predicted_class = class_names[
    predicted_index
]

confidence = float(
    predictions[predicted_index]
) * 100

top_indices = np.argsort(
    predictions
)[-3:][::-1]


# =====================================================
# 11. SPECIMEN AND DIAGNOSIS
# =====================================================

st.divider()

st.markdown(
    '<div class="small-label">ASSESSMENT OUTPUT</div>',
    unsafe_allow_html=True
)

left, right = st.columns(
    [1.05, 1],
    gap="large"
)

with left:

    st.markdown("### Specimen image")

    st.image(
        image,
        use_container_width=True
    )

    st.caption(
        f"Image dimensions: {image.width} × {image.height} px"
    )

with right:

    st.markdown("### Classification result")

    st.markdown(
        f"""
        <div class="result-panel">
            <div class="result-category">
                Predicted class
            </div>

            <div class="result-disease">
                {predicted_class}
            </div>

            <div class="result-category">
                Prediction confidence
            </div>

            <div class="result-confidence">
                {confidence:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    if confidence < 60:
        st.warning(
            "Low-confidence prediction. "
            "Consider providing a clearer specimen image."
        )
    else:
        st.success(
            "Classification completed."
        )


# =====================================================
# 12. TOP 3 CLASS PROBABILITIES
# =====================================================

st.divider()

st.markdown(
    '<div class="small-label">PROBABILITY DISTRIBUTION</div>',
    unsafe_allow_html=True
)

st.markdown("### Most likely categories")

st.caption(
    "The three classes receiving the highest model scores."
)

for rank, index in enumerate(top_indices, start=1):

    score = float(
        predictions[index]
    )

    col1, col2 = st.columns(
        [4, 1]
    )

    with col1:
        st.write(
            f"{rank}. {class_names[index]}"
        )

        st.progress(
            min(max(score, 0.0), 1.0)
        )

    with col2:
        st.write(
            f"{score * 100:.2f}%"
        )


# =====================================================
# 13. GRAD-CAM EXPLAINABILITY
# =====================================================

st.divider()

st.markdown(
    '<div class="small-label">MODEL INTERPRETABILITY</div>',
    unsafe_allow_html=True
)

st.markdown("### Grad-CAM visualization")

st.markdown(
    '<div class="muted">Gradient-weighted Class Activation Mapping '
    'highlights image regions that contribute to the selected '
    'classification output.</div>',
    unsafe_allow_html=True
)

if st.button(
    "Generate activation heatmap",
    use_container_width=False
):

    try:

        with st.spinner(
            "Generating activation map..."
        ):

            heatmap = generate_gradcam(
                model,
                image_array,
                predicted_index
            )

        fig, axes = plt.subplots(
            1, 2,
            figsize=(11, 4.5)
        )

        axes[0].imshow(image)

        axes[0].set_title(
            "Original specimen",
            fontsize=11
        )

        axes[0].axis("off")

        axes[1].imshow(
            resized_image
        )

        axes[1].imshow(
            heatmap,
            cmap="jet",
            alpha=0.4,
            interpolation="bilinear"
        )

        axes[1].set_title(
            "Grad-CAM activation",
            fontsize=11
        )

        axes[1].axis("off")

        plt.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        st.caption(
            "The heatmap indicates regions influencing the model's "
            "prediction. It does not represent a verified disease "
            "boundary or lesion segmentation."
        )

    except Exception as e:

        st.error(
            f"Grad-CAM generation failed: {e}"
        )


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        LEAFLENS &nbsp; | &nbsp;
        PLANT DISEASE CLASSIFICATION SYSTEM
        <br><br>
        Developed using TensorFlow and MobileNetV2.
        <br>
        This system is an academic research prototype.
        Model predictions should not replace expert
        agricultural diagnosis.
    </div>
    """,
    unsafe_allow_html=True
)
