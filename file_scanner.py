import types
from pathlib import Path
import struct
import json

import streamlit as st
import numpy as np

# Compatibility for older EMBER code with newer NumPy versions.
for alias, replacement_type in {
    "int": int,
    "float": float,
    "bool": bool,
    "object": object,
    "str": str,
    "complex": complex,
}.items():
    if alias not in np.__dict__:
        setattr(np, alias, replacement_type)

import torch
import joblib
try:
    import ember
    EMBER_AVAILABLE = True
except ImportError:
    ember = None
    EMBER_AVAILABLE = False
try:
    import lief
    LIEF_AVAILABLE = True
except ImportError:
    lief = types.SimpleNamespace()
    LIEF_AVAILABLE = False

# Compatibility with newer LIEF versions used by this environment.
for error_name in (
    "bad_format",
    "bad_file",
    "pe_error",
    "parser_error",
    "read_out_of_bound",
):
    if not hasattr(lief, error_name):
        setattr(lief, error_name, Exception)

from cnn_model import MalwareCNN, device


ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "binary_cnn_best.pth"
SCALER_PATH = ROOT / "models" / "binary_scaler.pkl"

FAMILY_MODEL_PATH = ROOT / "models" / "cnn_best.pth"
FAMILY_SCALER_PATH = ROOT / "models" / "scaler.pkl"
FAMILY_MAPPING_PATH = ROOT / "data" / "processed" / "family_mapping.json"

MAX_FILE_SIZE = 50 * 1024 * 1024
EXPECTED_FEATURES = 2381


@st.cache_resource
def load_binary_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

    model = MalwareCNN(
        input_features=EXPECTED_FEATURES,
        num_classes=2
    ).to(device)

    try:
        state_dict = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location=device)

    model.load_state_dict(state_dict)
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


@st.cache_resource
def load_family_model():
    required_files = [
        FAMILY_MODEL_PATH,
        FAMILY_SCALER_PATH,
        FAMILY_MAPPING_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Required family model file not found: {file_path}")

    model = MalwareCNN(
        input_features=EXPECTED_FEATURES,
        num_classes=57
    ).to(device)

    try:
        state_dict = torch.load(
            FAMILY_MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state_dict = torch.load(
            FAMILY_MODEL_PATH,
            map_location=device
        )

    model.load_state_dict(state_dict)
    model.eval()

    scaler = joblib.load(FAMILY_SCALER_PATH)

    with open(FAMILY_MAPPING_PATH, "r") as file:
        family_to_id = json.load(file)

    id_to_family = {
        int(class_id): family
        for family, class_id in family_to_id.items()
    }

    if len(id_to_family) != 57 or set(id_to_family) != set(range(57)):
        raise ValueError("Family mapping must contain all 57 class IDs (0–56).")

    return model, scaler, id_to_family


@st.cache_resource
def load_ember_extractor():
    if ember is None:
        st.warning(
            "Live EMBER feature extraction (`ember.PEFeatureExtractor`) is not enabled in this "
            "Streamlit Community Cloud deployment to stay within the runtime memory limit. "
            "Run `file_scanner.py` locally with `ember` and `lief` installed to scan PE binaries."
        )
        return
    return ember.PEFeatureExtractor(feature_version=2)


def validate_pe_file(data):
    if len(data) < 64:
        return False, "The file is too small to be a valid PE executable."

    if data[:2] != b"MZ":
        return False, "Invalid Windows executable header. Expected MZ signature."

    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]

    if pe_offset + 4 > len(data):
        return False, "Invalid PE header offset."

    if data[pe_offset:pe_offset + 4] != b"PE\x00\x00":
        return False, "PE signature not found. This may not be a valid Windows executable."

    return True, "Valid PE header detected."


def scan_file(file_bytes):
    valid, message = validate_pe_file(file_bytes)

    if not valid:
        raise ValueError(message)

    extractor = load_ember_extractor()
    if extractor is None:
        st.stop()
    model, scaler = load_binary_model()

    # Extract raw EMBER features first.
    raw_features = extractor.raw_features(file_bytes)

    # Match the compatibility correction used in dataset preprocessing.
    section_features = raw_features.get("section", {})
    if isinstance(section_features, dict):
        entry = section_features.get("entry")
        if isinstance(entry, str):
            section_features["entry"] = [entry]

    # Convert the corrected raw features into the 2,381-dimensional vector.
    features = extractor.process_raw_features(raw_features)
    features = np.asarray(features, dtype=np.float32).reshape(-1)

    if features.shape[0] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"but EMBER returned {features.shape[0]}."
        )

    if not np.isfinite(features).all():
        raise ValueError("Feature extraction produced invalid numeric values.")

    scaled_features = scaler.transform(
        features.reshape(1, -1)
    ).astype(np.float32)

    input_tensor = torch.tensor(
        scaled_features,
        dtype=torch.float32
    ).unsqueeze(1).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    benign_probability = float(probabilities[0].item())
    malicious_probability = float(probabilities[1].item())

    prediction = int(torch.argmax(probabilities).item())

    # Run family classification only when the binary CNN predicts malicious.
    family_predictions = []

    if prediction == 1:
        family_model, family_scaler, id_to_family = load_family_model()

        family_scaled = family_scaler.transform(
            features.reshape(1, -1)
        ).astype(np.float32)

        family_tensor = torch.tensor(
            family_scaled,
            dtype=torch.float32
        ).unsqueeze(1).to(device)

        with torch.no_grad():
            family_logits = family_model(family_tensor)
            family_probabilities = torch.softmax(
                family_logits, dim=1
            )[0]

            top_probabilities, top_indices = torch.topk(
                family_probabilities,
                k=3
            )

        for probability, class_index in zip(
            top_probabilities.cpu().tolist(),
            top_indices.cpu().tolist()
        ):
            family_predictions.append({
                "family": id_to_family[int(class_index)],
                "confidence": float(probability)
            })

    return {
        "prediction": prediction,
        "benign_probability": benign_probability,
        "malicious_probability": malicious_probability,
        "features_extracted": int(features.shape[0]),
        "family_predictions": family_predictions,
    }


def render_file_scanner():
    st.markdown(
        '<div class="main-title">File Scanner</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">'
        'Upload a Windows executable for experimental static malware analysis'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This scanner uses your separately trained binary CNN "
        "(Benign vs Malicious) and EMBER feature extraction."
    )

    with st.form("malware_scan_form"):
        uploaded_file = st.file_uploader(
            "Choose a Windows executable",
            type=["exe", "dll", "sys"],
            help="Supported file types: EXE, DLL and SYS. Maximum size: 50 MB."
        )

        submitted = st.form_submit_button(
            "🔍 Scan File",
            width="stretch"
        )

    if submitted:
        if uploaded_file is None:
            st.warning("Please upload a file before scanning.")
            return

        file_bytes = uploaded_file.getvalue()

        if len(file_bytes) > MAX_FILE_SIZE:
            st.error("File exceeds the 50 MB upload limit.")
            return

        if not file_bytes:
            st.error("The uploaded file is empty.")
            return

        st.markdown("### Scan details")
        st.write(f"**File name:** {uploaded_file.name}")
        st.write(f"**File size:** {len(file_bytes) / (1024 * 1024):.2f} MB")

        try:
            with st.spinner("Extracting features and running CNN prediction..."):
                result = scan_file(file_bytes)

            st.markdown("### Scan result")

            if result["prediction"] == 1:
                st.error("⚠️ Model prediction: LIKELY MALICIOUS")
                prediction_confidence = result["malicious_probability"]
            else:
                st.success("Model prediction: LIKELY BENIGN")
                prediction_confidence = result["benign_probability"]

            if prediction_confidence >= 0.80:
                confidence_label = "High model confidence"
            elif prediction_confidence >= 0.60:
                confidence_label = "Moderate model confidence"
            else:
                confidence_label = "Low model confidence"

            st.markdown("### Prediction Confidence")
            st.progress(prediction_confidence)
            st.write(
                f"**{confidence_label}: "
                f"{prediction_confidence * 100:.2f}%**"
            )

            col1, col2 = st.columns(2)
            col1.metric(
                "Benign probability",
                f'{result["benign_probability"] * 100:.2f}%'
            )
            col2.metric(
                "Malicious probability",
                f'{result["malicious_probability"] * 100:.2f}%'
            )

            if result["prediction"] == 1:
                st.markdown("### Malware Family Detection")
                st.caption(
                    "The following are the closest matches from your "
                    "57-family training dataset, not confirmed identities."
                )

                family_rows = [
                    {
                        "Rank": rank,
                        "Predicted family": item["family"],
                        "Model confidence": f'{item["confidence"] * 100:.2f}%'
                    }
                    for rank, item in enumerate(
                        result["family_predictions"], start=1
                    )
                ]

                st.table(family_rows)

                st.warning(
                    "Family predictions are experimental. The classifier "
                    "always chooses among its 57 learned families, so an "
                    "unseen malware family may be assigned to the closest "
                    "available class."
                )

            st.caption(
                f'Features extracted: {result["features_extracted"]}'
            )

            st.warning(
                "Research prototype only — this is not antivirus software. "
                "A benign prediction does not prove that a file is safe. "
                "The model's test evaluation showed a 33.5% false-positive "
                "rate on the sampled benign test files, so results require "
                "careful interpretation."
            )

        except Exception as error:
            import traceback
            st.error(f"Could not scan this file: {error}")
            with st.expander("Technical error details"):
                st.code(traceback.format_exc())

    st.divider()
    st.divider()

    with st.expander("About PE Scanning: Cloud vs. Localhost"):
        st.markdown(
            """
            - **Why cloud skips live PE extraction:** Streamlit Community Cloud runs on Python 3.14 with strict memory limits and without `ember` / `lief` / `scikit-learn` installed, so live PE feature extraction is skipped on the cloud build to keep the app stable.
            - **How local scanning works:** Running `streamlit run app.py` locally with `ember`, `lief`, and `scikit-learn` extracts **2,381** PE features, scales them with `binary_scaler.pkl`, and runs `MalwareCNN` inference.
            """
        )
        local_proof = Path(__file__).parent / "assets" / "localhost_jcmd_benign.png"
        if local_proof.exists():
            st.image(
                str(local_proof),
                caption="Localhost scan result for jcmd.exe (0.02 MB): LIKELY BENIGN (89.52%, 2381 features)",
                width="stretch",
            )

    st.caption(
        "Uploaded files are processed in memory by this scanner and are "
        "not executed. Avoid uploading confidential or sensitive files."
    )
