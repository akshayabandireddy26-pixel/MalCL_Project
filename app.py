import streamlit as st
from pathlib import Path
import json
import os
import gdown
import pandas as pd
import matplotlib.pyplot as plt
from login import render_login
from file_scanner import render_file_scanner

st.set_page_config(
    page_title="MalCL | Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).parent


def project_path(path):
    return ROOT / path


def exists(path):
    return project_path(path).exists()


def load_json(path):
    try:
        with open(project_path(path), "r") as f:
            return json.load(f)
    except Exception:
        return {}


def load_csv(path):
    try:
        return pd.read_csv(project_path(path))
    except Exception:
        return None


DATA_FILES = {
    "Training features": "data/processed/X_train.npy",
    "Training labels": "data/processed/y_train.npy",
    "Test features": "data/processed/X_test.npy",
    "Test labels": "data/processed/y_test.npy",
}

TEST_DATA_FILES = {
    "Test features": "data/processed/X_test.npy",
    "Test labels": "data/processed/y_test.npy",
}

CNN_CHECKPOINTS = [
    "models/cnn_best.pth",
    "models/binary_cnn_best.pth",
    "continual_learning/models/initial_cnn_best.pth",
]

GAN_CHECKPOINTS = [
    "models/gan_v2/gan_v2_final.pth",
    "continual_learning/models/task6_gan_replay_best.pth",
]

DRIVE_ARTIFACTS = {
    "data/processed/X_test.npy": "x_test",
    "data/processed/y_test.npy": "y_test",
    "data/processed/family_mapping.json": "family_mapping",
    "data/processed/selected_families.txt": "selected_families",
    "models/cnn_best.pth": "cnn_best",
    "models/scaler.pkl": "scaler",
    "models/binary_cnn_best.pth": "binary_cnn_best",
    "models/binary_scaler.pkl": "binary_scaler",
    "models/gan_v2/gan_v2_final.pth": "gan_v2_final",
    "continual_learning/models/initial_cnn_best.pth": "initial_cnn_best",
    "continual_learning/models/task6_gan_replay_best.pth": "task6_gan_replay_best",
    "continual_learning/models/continual_scaler.pkl": "continual_scaler",
    "continual_learning/data/y_val.npy": "y_val",
}


@st.cache_resource(show_spinner="Downloading model and dataset artifacts...")
def ensure_drive_artifacts():
    if "gdrive" not in st.secrets:
        return

    secret_map = st.secrets["gdrive"]
    for rel_path, secret_key in DRIVE_ARTIFACTS.items():
        file_id = str(secret_map.get(secret_key, "")).strip()
        if not file_id:
            continue

        target = project_path(rel_path)
        if target.exists() and target.stat().st_size > 0:
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        out = gdown.download(id=file_id, output=str(target), quiet=True)
        if not out or not target.exists() or target.stat().st_size == 0:
            if target.exists():
                target.unlink()
            st.warning(
                f"Failed to download `{rel_path}` (secret key: `{secret_key}`). "
                "Verify the Google Drive file ID and sharing permissions ('Anyone with the link')."
            )


ensure_drive_artifacts()

INCREMENTAL_GAN_DIR = project_path("continual_learning/models/incremental_gans")
TASKS_2_TO_6_CSV = "continual_learning/results/tasks_2_to_6/task_comparison.csv"

NAV_PAGES = [
    "🏠 Dashboard",
    "📁 Dataset Management",
    "🧠 CNN Classifier",
    "🛡️ File Scanner",
    "⚙️ GAN Training",
    "🔬 Feature Matching",
    "🔁 Generative Replay",
    "📈 Continual Learning",
    "📊 Performance Analysis",
]

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "active_page" not in st.session_state:
    st.session_state.active_page = "🏠 Dashboard"

st.markdown("""
<style>
.stApp {
    background: #08111f;
    color: #e5edf8;
}
[data-testid="stSidebar"] {
    background: #101d30;
}
.main-title {
    color: #22d3ee;
    font-size: 34px;
    font-weight: 800;
}
.sub-title {
    color: #94a3b8;
    font-size: 15px;
}
.section-title {
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 700;
}
div[data-testid="stMetric"] {
    background: #12223a;
    border: 1px solid #263d5c;
    padding: 17px;
    border-radius: 12px;
}
div.stButton {
    width: 100%;
}
div.stButton > button {
    width: 100%;
    border-radius: 10px;
    background: #12223a;
    color: #e5edf8;
    border: 1px solid #263d5c;
    text-align: left;
    padding: 10px 14px;
    font-weight: 600;
    white-space: pre-line;
    transition: all 0.15s ease;
}
div.stButton > button:hover {
    background: #182d4d;
    border-color: #22d3ee;
    color: #22d3ee;
}
[data-testid="stSidebar"] div.stButton > button {
    min-height: 40px;
    padding: 8px 12px;
    margin-bottom: 4px;
    background: transparent;
    border: 1px solid transparent;
}
[data-testid="stSidebar"] div.stButton > button:hover {
    background: #162842;
    border: 1px solid #263d5c;
    color: #22d3ee;
}
</style>
""", unsafe_allow_html=True)

if not st.session_state.logged_in:
    render_login()
    st.stop()

# Sidebar navigation using full-width clickable items (no radio circles)
with st.sidebar:
    st.markdown("## 🛡️ MalCL")
    st.caption("MALWARE INTELLIGENCE PLATFORM")
    st.divider()

    for nav_item in NAV_PAGES:
        is_current = st.session_state.active_page == nav_item
        label = f"▸ {nav_item}" if is_current else nav_item
        if st.button(label, key=f"nav_{nav_item}", use_container_width=True):
            st.session_state.active_page = nav_item
            st.rerun()

    st.divider()
    st.caption(f"Logged in as: {st.session_state.username}")

    if st.button("🚪 Logout", key="nav_logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.active_page = "🏠 Dashboard"
        st.rerun()

page = st.session_state.active_page

# Status detection
tasks_2_to_6_df = load_csv(TASKS_2_TO_6_CSV)
incremental_gan_files = (
    sorted(p.name for p in INCREMENTAL_GAN_DIR.glob("*.pth"))
    if INCREMENTAL_GAN_DIR.exists()
    else []
)

full_dataset_ready = all(exists(p) for p in DATA_FILES.values())
test_dataset_ready = all(exists(p) for p in TEST_DATA_FILES.values())
dataset_ready = full_dataset_ready or test_dataset_ready
cnn_ready = any(exists(p) for p in CNN_CHECKPOINTS)
gan_ready = any(exists(p) for p in GAN_CHECKPOINTS) or len(incremental_gan_files) > 0

task1_ready = (
    exists("continual_learning/models/task1_no_replay_best.pth")
    or exists("continual_learning/models/task1_gan_replay_best.pth")
    or exists("continual_learning/models/task6_gan_replay_best.pth")
)

if tasks_2_to_6_df is not None and not tasks_2_to_6_df.empty and "task" in tasks_2_to_6_df.columns:
    max_task = int(tasks_2_to_6_df["task"].max())
    tasks_status = f"{max_task} / 6"
elif task1_ready:
    tasks_status = "1 / 6"
else:
    tasks_status = "0 / 6"


def heading(title, subtitle=None):
    st.markdown(f'<div class="main-title">{title}</div>',
                unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="sub-title">{subtitle}</div>',
                    unsafe_allow_html=True)
    st.write("")


def render_tasks_2_to_6_block(df):
    st.divider()
    st.markdown("### Tasks 2–6 Continual Learning Results")
    if df is not None and not df.empty:
        latest = df.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Families Seen (Task {int(latest['task'])})", int(latest["families_seen"]))
        c2.metric("Replay Samples", int(latest["replay_samples"]))
        c3.metric("GAN Replay Acc", f"{latest['gan_replay_accuracy'] * 100:.2f}%")
        c4.metric("GAN Replay Macro F1", f"{latest['gan_replay_macro_f1']:.4f}")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.patch.set_facecolor("#08111f")

        for ax in axes:
            ax.set_facecolor("#12223a")
            ax.tick_params(colors="#e5edf8")
            ax.xaxis.label.set_color("#e5edf8")
            ax.yaxis.label.set_color("#e5edf8")
            ax.title.set_color("#22d3ee")
            for spine in ax.spines.values():
                spine.set_color("#263d5c")

        axes[0].plot(df["task"], df["no_replay_accuracy"], marker="o", linestyle="--", label="No Replay Acc")
        axes[0].plot(df["task"], df["gan_replay_accuracy"], marker="s", label="GAN Replay Acc")
        axes[0].set_title("Accuracy Across Tasks 2–6")
        axes[0].set_xlabel("Task")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_xticks(df["task"])
        axes[0].legend()
        axes[0].grid(True, linestyle=":", alpha=0.4)

        axes[1].plot(df["task"], df["no_replay_macro_f1"], marker="o", linestyle="--", label="No Replay Macro F1")
        axes[1].plot(df["task"], df["gan_replay_macro_f1"], marker="s", label="GAN Replay Macro F1")
        axes[1].plot(df["task"], df["gan_replay_old_f1"], marker="^", label="GAN Replay Old F1")
        axes[1].plot(df["task"], df["gan_replay_new_f1"], marker="d", label="GAN Replay New F1")
        axes[1].set_title("F1 Scores Across Tasks 2–6")
        axes[1].set_xlabel("Task")
        axes[1].set_ylabel("F1 Score")
        axes[1].set_xticks(df["task"])
        axes[1].legend(fontsize=8)
        axes[1].grid(True, linestyle=":", alpha=0.4)

        plt.tight_layout()
        st.pyplot(fig)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Tasks 2–6 comparison CSV not found yet.")


# Dashboard
if page == "🏠 Dashboard":
    heading("MalCL Dashboard",
            "GAN-Based Generative Replay for Malware Classification")

    st.info("Welcome to MalCL. Monitor your malware dataset, trained models and continual-learning experiments.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "Ready" if dataset_ready else "Not found")
    c2.metric("CNN Classifier", "Trained" if cnn_ready else "Not trained")
    c3.metric("GAN Generator", "Trained" if gan_ready else "Not trained")
    c4.metric("Incremental Tasks", tasks_status)

    st.divider()
    st.markdown("## MalCL Research Workflow")

    workflows = [
        ("01", "Dataset Management", "EMBER feature data and preprocessing", "📁 Dataset Management"),
        ("02", "1D CNN Classifier", "Malware-family classification", "🧠 CNN Classifier"),
        ("03", "GAN Training", "Generator and discriminator training", "⚙️ GAN Training"),
        ("04", "Feature Matching", "Generated-feature quality assessment", "🔬 Feature Matching"),
        ("05", "Generative Replay", "Replay samples from previous classes", "🔁 Generative Replay"),
        ("06", "Continual Learning", "Learning new families and measuring forgetting", "📈 Continual Learning"),
    ]

    for start in range(0, len(workflows), 3):
        cols = st.columns(3)
        for col, item in zip(cols, workflows[start:start + 3]):
            with col:
                if st.button(
                    f"STEP {item[0]} — {item[1]}\n{item[2]}",
                    key=f"wf_{item[0]}",
                    use_container_width=True,
                ):
                    st.session_state.active_page = item[3]
                    st.rerun()

    st.divider()
    st.markdown("## Latest Task 1 Results")

    results = load_csv(
        "continual_learning/results/final_task1_comparison/task1_comparison.csv"
    )
    if results is not None:
        st.dataframe(results, use_container_width=True, hide_index=True)
    else:
        st.warning("Task 1 comparison CSV not found.")

    if tasks_2_to_6_df is not None and not tasks_2_to_6_df.empty:
        st.divider()
        st.markdown("## Latest Tasks 2–6 Comparison")
        st.dataframe(tasks_2_to_6_df, use_container_width=True, hide_index=True)

# Dataset Management
elif page == "📁 Dataset Management":
    import numpy as np

    heading(
        "Dataset Management",
        "EMBER malware dataset | Feature analysis and validation"
    )

    train_x_path = project_path("data/processed/X_train.npy")
    train_y_path = project_path("data/processed/y_train.npy")
    test_x_path = project_path("data/processed/X_test.npy")
    test_y_path = project_path("data/processed/y_test.npy")

    has_train = train_x_path.exists() and train_y_path.exists()
    has_test = test_x_path.exists() and test_y_path.exists()

    if has_train and has_test:
        X_train = np.load(train_x_path, mmap_mode="r")
        y_train = np.load(train_y_path, mmap_mode="r")
        X_test = np.load(test_x_path, mmap_mode="r")
        y_test = np.load(test_y_path, mmap_mode="r")

        train_classes, train_counts = np.unique(y_train, return_counts=True)
        test_classes, test_counts = np.unique(y_test, return_counts=True)

        st.success("All four processed dataset files verified.")

        st.markdown("### Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Samples", f"{len(y_train) + len(y_test):,}")
        c2.metric("Training Samples", f"{len(y_train):,}")
        c3.metric("Testing Samples", f"{len(y_test):,}")
        c4.metric(
            "Malware Classes",
            len(np.union1d(train_classes, test_classes))
        )

        c1, c2 = st.columns(2)
        c1.metric("Features per Sample", f"{X_train.shape[1]:,}")
        c2.metric("Training / Testing Split", "87.07% / 12.93%")

        st.divider()
        st.markdown("### Dataset Dimensions")

        dimension_data = pd.DataFrame({
            "Dataset": ["Training", "Testing"],
            "Feature Shape": [str(X_train.shape), str(X_test.shape)],
            "Label Shape": [str(y_train.shape), str(y_test.shape)],
            "Feature Type": [str(X_train.dtype), str(X_test.dtype)],
            "Label Type": [str(y_train.dtype), str(y_test.dtype)]
        })

        st.dataframe(
            dimension_data,
            use_container_width=True,
            hide_index=True
        )

        st.divider()
        st.markdown("### Malware Class Distribution")

        all_classes = np.union1d(train_classes, test_classes)

        train_map = dict(zip(train_classes.tolist(), train_counts.tolist()))
        test_map = dict(zip(test_classes.tolist(), test_counts.tolist()))

        distribution = pd.DataFrame({
            "Class": all_classes,
            "Training Samples": [
                train_map.get(int(c), 0) for c in all_classes
            ],
            "Testing Samples": [
                test_map.get(int(c), 0) for c in all_classes
            ]
        })

        st.bar_chart(
            distribution.set_index("Class"),
            use_container_width=True
        )

        with st.expander("View all 57 class counts"):
            st.dataframe(
                distribution,
                use_container_width=True,
                hide_index=True
            )

        st.divider()
        st.markdown("### Dataset Validation")

        checks = {
            "Training feature-label dimensions": (
                X_train.shape[0] == len(y_train)
            ),
            "Testing feature-label dimensions": (
                X_test.shape[0] == len(y_test)
            ),
            "Training and testing feature counts match": (
                X_train.shape[1] == X_test.shape[1]
            ),
            "All training classes present in testing": (
                set(train_classes) == set(test_classes)
            ),
        }

        for name, passed in checks.items():
            if passed:
                st.success(f"✓ {name}")
            else:
                st.error(f"✗ {name}")

        st.info(
            "Previously verified: 0 exact duplicate feature vectors "
            "among the 8,443 test samples."
        )

    elif has_test:
        X_test = np.load(test_x_path, mmap_mode="r")
        y_test = np.load(test_y_path, mmap_mode="r")
        test_classes, test_counts = np.unique(y_test, return_counts=True)

        st.info(
            "Test dataset files verified (`X_train.npy` / `y_train.npy` are offloaded "
            "to keep runtime memory within limits)."
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Testing Samples", f"{len(y_test):,}")
        c2.metric("Features per Sample", f"{X_test.shape[1]:,}")
        c3.metric("Test Classes", len(test_classes))

        dimension_data = pd.DataFrame({
            "Dataset": ["Testing"],
            "Feature Shape": [str(X_test.shape)],
            "Label Shape": [str(y_test.shape)],
            "Feature Type": [str(X_test.dtype)],
            "Label Type": [str(y_test.dtype)],
        })
        st.dataframe(dimension_data, use_container_width=True, hide_index=True)

        distribution = pd.DataFrame({
            "Class": test_classes,
            "Testing Samples": test_counts,
        })
        st.bar_chart(distribution.set_index("Class"), use_container_width=True)

    else:
        st.error("Test dataset files (`X_test.npy` and `y_test.npy`) are missing.")

    st.divider()
    st.markdown("### Processed Dataset Files")

    for label, path in DATA_FILES.items():
        file_path = project_path(path)

        if file_path.exists():
            st.write(f"🟢 **{label}:** `{path}`")
            st.caption(
                f"File size: {file_path.stat().st_size / (1024*1024):.2f} MB"
            )
        else:
            st.write(f"🔴 **{label}:** Not found — `{path}`")

    st.divider()
    st.markdown("### Continual Learning Processed Data")

    for path in [
        "continual_learning/data/X_train_scaled.npy",
        "continual_learning/data/y_train.npy",
        "continual_learning/data/X_val_scaled.npy",
        "continual_learning/data/y_val.npy",
    ]:
        if exists(path):
            st.success(f"Detected: {path}")
        else:
            st.warning(f"Not found: {path}")

    st.caption(
        "Dataset files are read locally from the project directory. "
        "They are not uploaded to a network browser."
    )


# File Scanner
elif page == "🛡️ File Scanner":
    render_file_scanner()

# CNN Classifier
elif page == "🧠 CNN Classifier":
    heading("CNN Classifier", "Convolutional neural network model status")

    for path in CNN_CHECKPOINTS:
        if exists(path):
            st.success(f"Checkpoint detected: {path}")
        else:
            st.info(f"Checkpoint not found: {path}")

    st.markdown("### Original CNN test results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Test Accuracy", "42.64%")
    c2.metric("Macro Precision", "36.63%")
    c3.metric("Macro F1", "36.59%")

    st.caption("These are the previously recorded original CNN test results, not a new evaluation.")

    st.markdown("### Continual CNN initial validation")
    c1, c2 = st.columns(2)
    c1.metric("Validation Accuracy", "70.69%")
    c2.metric("Validation Macro F1", "67.74%")

# GAN Training
elif page == "⚙️ GAN Training":
    heading("GAN Training", "Generative Adversarial Network checkpoints")

    for path in GAN_CHECKPOINTS:
        if exists(path):
            st.success(f"Checkpoint detected: {path}")
        else:
            st.info(f"Checkpoint not found: {path}")

    if incremental_gan_files:
        st.markdown("### Incremental Task GAN Checkpoints")
        for fname in incremental_gan_files:
            st.success(f"Checkpoint detected: continual_learning/models/incremental_gans/{fname}")

    history = load_json("continual_learning/results/gan_initial_27/training_history.json")
    st.markdown("### Initial 27-family GAN")
    if history:
        st.success("GAN training history found.")
        st.json(history)
    else:
        st.info("Initial GAN training history not found.")

    summary = load_json("continual_learning/results/gan_initial_27/evaluation_summary.json")
    if summary:
        st.markdown("### GAN quality evaluation")
        st.json(summary)

# Feature Matching
elif page == "🔬 Feature Matching":
    heading(
        "Feature Matching",
        "GAN-generated vs real malware feature analysis"
    )

    summary = load_json(
        "continual_learning/results/gan_initial_27/evaluation_summary.json"
    )

    if summary:
        real = summary.get("real_validation_metrics", {})
        generated = summary.get("generated_sample_metrics", {})
        distribution = summary.get("distribution_metrics", {})

        st.success("GAN evaluation results loaded successfully.")

        st.markdown("### GAN Generation Overview")

        c1, c2, c3 = st.columns(3)
        c1.metric("Malware Families", summary.get("families", "N/A"))
        c2.metric(
            "Generated Samples",
            f'{summary.get("generated_samples", 0):,}'
            if isinstance(summary.get("generated_samples"), (int, float))
            else "N/A"
        )
        c3.metric(
            "Generated Values",
            "Finite" if summary.get("all_generated_values_finite") else "Check required"
        )

        st.caption(f"Evaluation device: {summary.get('device', 'Not specified')}")

        st.divider()
        st.markdown("### Real vs Generated Classification Performance")

        metric_names = [
            ("Accuracy", "accuracy"),
            ("Macro Precision", "macro_precision"),
            ("Macro Recall", "macro_recall"),
            ("Macro F1-score", "macro_f1"),
        ]

        performance_data = []

        c1, c2, c3, c4 = st.columns(4)

        for col, (label, key) in zip([c1, c2, c3, c4], metric_names):
            real_value = real.get(key)
            generated_value = generated.get(key)

            if isinstance(real_value, (int, float)):
                col.metric(
                    f"Real {label}",
                    f"{real_value * 100:.2f}%"
                )

            if isinstance(generated_value, (int, float)):
                performance_data.append({
                    "Metric": label,
                    "Real Validation": real_value * 100,
                    "Generated Samples": generated_value * 100
                })

        if performance_data:
            st.markdown("#### Performance Comparison")
            performance_df = pd.DataFrame(performance_data)
            st.bar_chart(
                performance_df.set_index("Metric"),
                use_container_width=True
            )

        st.divider()
        st.markdown("### Feature Distribution Analysis")

        real_mean = distribution.get("real_mean")
        generated_mean = distribution.get("generated_mean")
        real_std = distribution.get("real_average_feature_std")
        generated_std = distribution.get("generated_average_feature_std")

        c1, c2 = st.columns(2)

        if isinstance(real_mean, (int, float)) and isinstance(generated_mean, (int, float)):
            c1.metric("Real Feature Mean", f"{real_mean:.6f}")
            c2.metric("Generated Feature Mean", f"{generated_mean:.6f}")

        c1, c2 = st.columns(2)

        if isinstance(real_std, (int, float)) and isinstance(generated_std, (int, float)):
            c1.metric("Real Average Feature Std", f"{real_std:.4f}")
            c2.metric("Generated Average Feature Std", f"{generated_std:.4f}")

            feature_df = pd.DataFrame({
                "Dataset": ["Real Features", "Generated Features"],
                "Average Standard Deviation": [real_std, generated_std]
            })

            st.markdown("#### Feature Variability Comparison")
            st.bar_chart(
                feature_df.set_index("Dataset"),
                use_container_width=True
            )

        st.divider()
        st.markdown("### GAN Diversity and Distribution Metrics")

        c1, c2, c3 = st.columns(3)

        mean_difference = distribution.get(
            "mean_absolute_feature_mean_difference"
        )
        std_difference = distribution.get(
            "mean_absolute_feature_std_difference"
        )
        diversity = distribution.get("diversity_ratio")

        if isinstance(mean_difference, (int, float)):
            c1.metric("Mean Difference", f"{mean_difference:.5f}")

        if isinstance(std_difference, (int, float)):
            c2.metric("Std Difference", f"{std_difference:.5f}")

        if isinstance(diversity, (int, float)):
            c3.metric("Diversity Ratio", f"{diversity:.4f}")

        if isinstance(diversity, (int, float)):
            st.progress(
                max(0.0, min(1.0, float(diversity))),
                text=f"Generated-to-real diversity ratio: {diversity:.1%}"
            )

        st.divider()
        st.markdown("### GAN Quality Assessment")

        real_f1 = real.get("macro_f1")
        generated_f1 = generated.get("macro_f1")

        if isinstance(real_f1, (int, float)) and isinstance(generated_f1, (int, float)):
            if generated_f1 < real_f1:
                st.warning(
                    "Generated samples have lower classification performance "
                    "than real validation samples. GAN feature quality needs improvement."
                )
            else:
                st.success(
                    "Generated sample classification performance matches or "
                    "exceeds real validation performance."
                )

        if (
            isinstance(real_std, (int, float))
            and isinstance(generated_std, (int, float))
        ):
            if generated_std < real_std:
                st.warning(
                    "Generated features show lower variability than real features. "
                    "This may indicate reduced feature diversity."
                )
            else:
                st.success(
                    "Generated feature variability is at least as high as real data."
                )

        st.caption(
            "These assessments compare saved evaluation measurements. "
            "They do not independently establish that generated samples are valid malware."
        )

        with st.expander("View complete GAN evaluation JSON"):
            st.json(summary)

    else:
        st.warning("GAN evaluation summary not found.")

    st.divider()
    st.markdown("### Class-wise Evaluation")

    class_csv = load_csv(
        "continual_learning/results/gan_initial_27/class_wise_evaluation.csv"
    )

    if class_csv is not None:
        st.success(
            f"Class-wise evaluation loaded: {len(class_csv)} records."
        )
        st.dataframe(
            class_csv,
            use_container_width=True,
            hide_index=True
        )

        with st.expander("View class-wise CSV details"):
            st.write("Columns:", list(class_csv.columns))
            st.write("Total records:", len(class_csv))
    else:
        st.warning("Class-wise evaluation CSV not found.")


# Generative Replay
elif page == "🔁 Generative Replay":
    heading("Generative Replay", "Replaying previously learned malware families")

    replay_path = "continual_learning/models/task6_gan_replay_best.pth"
    if exists(replay_path):
        st.success("GAN-replay checkpoint detected (`continual_learning/models/task6_gan_replay_best.pth`).")
    else:
        st.warning("GAN-replay checkpoint not found.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Old Families", "27")
    c2.metric("Synthetic Samples", "540")
    c3.metric("Samples per Family", "20")

    st.markdown("### GAN replay experiment")
    st.write("4,000 real Task 1 samples were combined with 540 generated replay samples.")

    st.markdown("### Task 1 result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall Accuracy", "12.90%")
    c2.metric("Overall Macro F1", "6.39%")
    c3.metric("Old-family Macro F1", "0.00%")

    st.warning("GAN replay improved the overall Macro F1 modestly but did not prevent catastrophic forgetting.")

# Continual Learning
elif page == "📈 Continual Learning":
    heading("Continual Learning", "Incremental malware-family learning")

    config = load_json("continual_learning/config/task_config.json")

    st.markdown("### Experiment progress")
    st.write("Initial stage: 27 malware families")
    st.write("Task 1: Five additional malware families")
    if tasks_2_to_6_df is not None and not tasks_2_to_6_df.empty and "families_seen" in tasks_2_to_6_df.columns:
        st.write(f"Tasks 2–6 completed: up to {int(tasks_2_to_6_df['families_seen'].max())} malware families")

    if task1_ready or (tasks_2_to_6_df is not None and not tasks_2_to_6_df.empty):
        st.success("Continual learning experiments detected.")
    else:
        st.warning("Continual learning checkpoints not detected.")

    st.markdown("### Task configuration")
    if config:
        st.json(config)
    else:
        st.warning("Task configuration not found.")

    render_tasks_2_to_6_block(tasks_2_to_6_df)

# Performance Analysis
elif page == "📊 Performance Analysis":
    heading("Performance Analysis", "Experimental comparison and evaluation")

    csv_path = "continual_learning/results/final_task1_comparison/task1_comparison.csv"
    results = load_csv(csv_path)

    if results is not None:
        st.markdown("### Task 1 comparison")
        st.dataframe(results, use_container_width=True, hide_index=True)

    graph_path = project_path(
        "continual_learning/results/final_task1_comparison/task1_macro_f1_comparison.png"
    )
    if graph_path.exists():
        st.markdown("### Macro F1 comparison")
        st.image(str(graph_path), use_container_width=True)

    report_path = project_path(
        "continual_learning/results/final_task1_comparison/task1_experimental_report.md"
    )
    if report_path.exists():
        with open(report_path, "r") as f:
            with st.expander("View experimental report"):
                st.markdown(f.read())

    render_tasks_2_to_6_block(tasks_2_to_6_df)

    st.caption("Results shown are the saved validation experiment results.")

st.divider()
st.caption("MalCL | Academic Research Project | Continual Learning for Malware Classification")
