import streamlit as st
import numpy as np
import cv2
import torch
import pydicom
from pydicom.pixels import apply_voi_lut
import segmentation_models_pytorch as smp
from PIL import Image
import time

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="OrthoVision AI",
    page_icon="🏥",
    layout="wide"
)

# ============================================
# CLEAN UI
# ============================================
st.markdown("""
<style>

.stApp {
    background-color: #f5f7fa;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #111827;
    text-align: center;
    font-size: 3rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background-color: white;
    border-right: 1px solid #e5e7eb;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    height: 3rem;
    font-size: 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
    text-align: center;
}

div[data-testid="stMetricValue"] {
    font-size: 2rem;
}

div[data-testid="stMetricLabel"] {
    font-size: 1rem;
}

.disclaimer {
    background-color: #fff7ed;
    border-left: 5px solid #f59e0b;
    padding: 15px;
    border-radius: 10px;
    color: #7c2d12;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# SESSION STATE
# ============================================
if "processed" not in st.session_state:
    st.session_state.processed = False

# ============================================
# LOAD MODEL
# ============================================
@st.cache_resource
def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = smp.Unet(
        encoder_name="resnet34",
        in_channels=1,
        classes=5
    ).to(device)

    MODEL_PATH = "On_Aug_Trained_UNet.pth"

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.eval()

    return model, device

# ============================================
# PREPROCESS IMAGE
# ============================================
def preprocess_image(image_array):

    if len(image_array.shape) == 3:
        image_array = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY
        )

    image_array = image_array.astype(np.float32)

    image_array = image_array - np.min(image_array)

    image_array = image_array / (
        np.max(image_array) + 1e-8
    )

    image_array = (
        image_array * 255
    ).astype(np.uint8)

    target_size = 1024

    h, w = image_array.shape

    scale = target_size / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image_array,
        (new_w, new_h)
    )

    final_img = np.zeros(
        (1024, 1024),
        dtype=np.uint8
    )

    top = (1024 - new_h) // 2
    left = (1024 - new_w) // 2

    final_img[
        top:top+new_h,
        left:left+new_w
    ] = resized

    return final_img, scale

# ============================================
# SEGMENTATION
# ============================================
def segment_image(image_array, model, device):

    processed_img, scale = preprocess_image(image_array)

    input_tensor = (
        torch.from_numpy(
            processed_img.astype(np.float32) / 255.0
        )
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():

        output = model(input_tensor)

        mask_pred = torch.argmax(
            output,
            dim=1
        ).squeeze().cpu().numpy()

    return mask_pred, processed_img, scale

# ============================================
# POST PROCESSING
# ============================================
def postprocess_mask(mask, target_class):

    binary = (
        mask == target_class
    ).astype(np.uint8)

    kernel = np.ones((3,3), np.uint8)

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    binary = cv2.GaussianBlur(
        binary.astype(np.float32),
        (5,5),
        0
    )

    binary = (
        binary > 0.5
    ).astype(np.uint8)

    return binary

# ============================================
# FINAL OVERLAY
# ============================================
def create_final_overlay(
    original_img,
    mask_pred,
    side,
    scale,
    pixel_spacing
):

    input_vis = cv2.cvtColor(
        original_img,
        cv2.COLOR_GRAY2RGB
    )

    overlay = input_vis.copy()

    overlay[mask_pred == 1] = [255, 255, 0]
    overlay[mask_pred == 3] = [255, 0, 0]

    blended = cv2.addWeighted(
        overlay,
        0.4,
        input_vis,
        0.6,
        0
    )

    final_overlay = blended.copy()

    measurements = {}

    # LEFT
    if side in ["LEFT", "BOTH"]:

        left_mask = postprocess_mask(mask_pred, 1)

        contours, _ = cv2.findContours(
            left_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) > 0:

            cnt = max(contours, key=cv2.contourArea)

            if len(cnt) >= 5:

                ellipse = cv2.fitEllipse(cnt)

                (_, _), (major, minor), _ = ellipse

                diameter_px = (major + minor) / 2

                diameter_mm = (
                    diameter_px / scale
                ) * pixel_spacing

                measurements["LEFT"] = diameter_mm

                cv2.ellipse(
                    final_overlay,
                    ellipse,
                    (0,255,255),
                    3
                )

    # RIGHT
    if side in ["RIGHT", "BOTH"]:

        right_mask = postprocess_mask(mask_pred, 3)

        contours, _ = cv2.findContours(
            right_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) > 0:

            cnt = max(contours, key=cv2.contourArea)

            if len(cnt) >= 5:

                ellipse = cv2.fitEllipse(cnt)

                (_, _), (major, minor), _ = ellipse

                diameter_px = (major + minor) / 2

                diameter_mm = (
                    diameter_px / scale
                ) * pixel_spacing

                measurements["RIGHT"] = diameter_mm

                cv2.ellipse(
                    final_overlay,
                    ellipse,
                    (0,255,255),
                    3
                )

    return final_overlay, measurements

# ============================================
# HEADER
# ============================================
st.markdown("""
<h1>OrthoVision AI</h1>

<p class="subtitle">
AI-Assisted Hip Radiograph Analysis Platform
</p>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:

    st.markdown("## 🏥 OrthoVision AI")

    st.write(
        "AI-assisted orthopedic radiograph analysis platform."
    )

    st.divider()

    if torch.cuda.is_available():
        st.success("GPU Enabled")
    else:
        st.info("Running on CPU")

# ============================================
# MAIN LAYOUT
# ============================================
col1, col2 = st.columns([1,1])

# ============================================
# LEFT PANEL
# ============================================
with col1:

    st.markdown("## 📤 Upload Scan")

    uploaded_file = st.file_uploader(
        "Upload DICOM or X-ray image",
        type=["dcm", "png", "jpg", "jpeg"]
    )
    
    st.markdown("## 🎯 Selecst Analysis Side")

    side = st.radio(
        "Choose Side",
        ["LEFT", "RIGHT", "BOTH"],
        horizontal=True
    )

    run_button = st.button(
        "🔍 Analyze Radiograph",
        use_container_width=True
    )

# ============================================
# RIGHT PANEL
# ============================================
with col2:

    st.markdown("## 📈 Analysis Results")

    results_placeholder = st.empty()

# ============================================
# MAIN PROCESSING
# ============================================
if run_button and uploaded_file is not None:

    with st.spinner("Loading AI model..."):

        model, device = load_model()

    with st.spinner("Analyzing radiograph..."):

        start_time = time.time()

        # DICOM
        if uploaded_file.name.endswith(".dcm"):

            ds = pydicom.dcmread(uploaded_file)

            image_array = apply_voi_lut(
                ds.pixel_array,
                ds
            ).astype(np.float32)

            slope = getattr(ds, "RescaleSlope", 1)
            intercept = getattr(ds, "RescaleIntercept", 0)

            image_array = (
                image_array * slope + intercept
            )

            if ds.PhotometricInterpretation == "MONOCHROME1":

                image_array = (
                    np.max(image_array)
                    + np.min(image_array)
                    - image_array
                )

            image_array = (
                image_array
                - np.min(image_array)
            )

            image_array = (
                image_array / np.max(image_array)
            )

            image_array = (
                image_array * 255
            ).astype(np.uint8)

            pixel_spacing = (
                float(ds.PixelSpacing[0]) +
                float(ds.PixelSpacing[1])
            ) / 2

        else:

            image_array = np.array(
                Image.open(uploaded_file)
            )

            pixel_spacing = 1.0

        # SEGMENTATION
        mask_pred, processed_img, scale = segment_image(
            image_array,
            model,
            device
        )

        final_overlay, measurements = create_final_overlay(
            processed_img,
            mask_pred,
            side,
            scale,
            pixel_spacing
        )

    # ========================================
    # DISPLAY RESULTS
    # ========================================
    with results_placeholder.container():

        img1, img2 = st.columns(2)

        with img1:

            st.markdown("### Xray")

            st.image(
                processed_img,
                use_container_width=True,
                channels="GRAY"
            )

        with img2:

            st.markdown("### AI Overlay")

            st.image(
                final_overlay,
                use_container_width=True
            )

        st.divider()

        # ====================================
        # LEFT / RIGHT STATUS
        # ====================================
        m1, m2 = st.columns(2)

        with m1:
            st.metric(
                "LEFT",
                "✓ Detected" if "LEFT" in measurements else "✗"
            )

        with m2:
            st.metric(
                "RIGHT",
                "✓ Detected" if "RIGHT" in measurements else "✗"
            )

        st.divider()

        implant_sizes = np.array([
            28,30,32,34,36,38,40,
            42,44,46,48,50,52,54,56
        ])

        st.markdown("## 📏 Measurements")

        # LEFT
        if "LEFT" in measurements:

            dia_mm = measurements["LEFT"]

            closest = implant_sizes[
                np.argmin(
                    np.abs(
                        implant_sizes - dia_mm
                    )
                )
            ]

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "LEFT Diameter",
                    f"{dia_mm:.2f} mm"
                )

            with c2:
                st.metric(
                    "LEFT Implant",
                    f"{closest} mm"
                )

        # RIGHT
        if "RIGHT" in measurements:

            dia_mm = measurements["RIGHT"]

            closest = implant_sizes[
                np.argmin(
                    np.abs(
                        implant_sizes - dia_mm
                    )
                )
            ]

            c3, c4 = st.columns(2)

            with c3:
                st.metric(
                    "RIGHT Diameter",
                    f"{dia_mm:.2f} mm"
                )

            with c4:
                st.metric(
                    "RIGHT Implant",
                    f"{closest} mm"
                )

        st.divider()

        st.markdown("""
        <div class="disclaimer">
        <strong>⚠ Medical Disclaimer:</strong><br>
        AI-assisted visualization tool intended for educational and research purposes only.
        </div>
        """, unsafe_allow_html=True)

        st.session_state.processed = True

# ============================================
# EMPTY STATE
# ============================================
if not st.session_state.processed:

    with results_placeholder.container():

        st.info(
            "👆 Upload radiograph and click Analyze Radiograph"
        )