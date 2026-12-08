import json
import random
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from cnn_model import device
from gan.generator import MalwareGenerator
from gan.discriminator_v2 import MalwareDiscriminatorV2


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "gan_v2"
RESULTS_DIR = PROJECT_ROOT / "results" / "gan_v2"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"

INPUT_DIM = 2381
NUM_CLASSES = 57
LATENT_DIM = 128

BATCH_SIZE = 128
EPOCHS = 20

LEARNING_RATE = 0.0001
N_CRITIC = 3
LAMBDA_GP = 10.0

# New feature matching weight
LAMBDA_FM = 1.0

SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", device)
print("GAN Version: 2")
print("Feature matching weight:", LAMBDA_FM)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

X = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
y = np.load(DATA_DIR / "y_train.npy")

if X.ndim != 2 or X.shape[1] != INPUT_DIM:
    raise ValueError("Incorrect feature dimensions.")

if len(np.unique(y)) != NUM_CLASSES:
    raise ValueError("Expected 57 malware families.")

if not np.isfinite(y).all():
    raise ValueError("Labels contain invalid values.")

if y.min() < 0 or y.max() >= NUM_CLASSES:
    raise ValueError("Invalid malware-family labels.")

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))


# ==========================================
# SAME TRAIN / VALIDATION SPLIT AS GAN V1
# ==========================================

indices = np.arange(len(y))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nGAN training samples:", len(train_indices))
print("Validation samples:", len(val_indices))


# ==========================================
# LOAD EXISTING CNN SCALER
# ==========================================

print("\nLoading existing CNN scaler...")

scaler = joblib.load(SCALER_PATH)

if scaler.n_features_in_ != INPUT_DIM:
    raise ValueError("Scaler dimension mismatch.")

print("Scaler loaded successfully.")


# ==========================================
# DATASET
# ==========================================

class MalwareDataset(Dataset):

    def __init__(self, features, labels, indices):
        self.features = features
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        actual_index = self.indices[index]

        raw_features = np.array(
            self.features[actual_index],
            dtype=np.float32,
            copy=True
        )

        scaled_features = scaler.transform(
            raw_features.reshape(1, -1)
        )[0].astype(np.float32)

        label = int(self.labels[actual_index])

        return (
            torch.from_numpy(scaled_features),
            torch.tensor(label, dtype=torch.long)
        )


train_dataset = MalwareDataset(X, y, train_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)


# ==========================================
# INITIALIZE MODELS
# ==========================================

generator = MalwareGenerator(
    latent_dim=LATENT_DIM,
    num_classes=NUM_CLASSES,
    output_dim=INPUT_DIM
).to(device)

discriminator = MalwareDiscriminatorV2(
    input_dim=INPUT_DIM,
    num_classes=NUM_CLASSES
).to(device)


# ==========================================
# OPTIMIZERS
# ==========================================

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.0, 0.9)
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(0.0, 0.9)
)


# ==========================================
# GRADIENT PENALTY
# ==========================================

def gradient_penalty(
    discriminator,
    real_samples,
    fake_samples,
    labels
):

    batch_size = real_samples.size(0)

    alpha = torch.rand(
        batch_size,
        1,
        device=device
    )

    interpolated = (
        alpha * real_samples
        + (1 - alpha) * fake_samples
    )

    interpolated.requires_grad_(True)

    scores = discriminator(
        interpolated,
        labels
    )

    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.reshape(batch_size, -1)

    gradient_norm = gradients.norm(2, dim=1)

    return ((gradient_norm - 1) ** 2).mean()


# ==========================================
# CLASS-CONDITIONAL FEATURE MATCHING
# ==========================================

def feature_matching_loss(
    real_features,
    fake_features,
    labels
):

    class_losses = []

    for class_id in torch.unique(labels):

        mask = labels == class_id

        real_class_features = real_features[mask]
        fake_class_features = fake_features[mask]

        real_mean = real_class_features.mean(dim=0).detach()
        fake_mean = fake_class_features.mean(dim=0)

        class_loss = nn.functional.mse_loss(
            fake_mean,
            real_mean
        )

        class_losses.append(class_loss)

    return torch.stack(class_losses).mean()


# ==========================================
# CHECKPOINT SAVING
# ==========================================

def save_checkpoint(epoch, filename):

    checkpoint = {
        "epoch": epoch,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_G": optimizer_G.state_dict(),
        "optimizer_D": optimizer_D.state_dict(),
        "latent_dim": LATENT_DIM,
        "num_classes": NUM_CLASSES,
        "input_dim": INPUT_DIM,
        "scaler_path": str(SCALER_PATH),
        "lambda_gp": LAMBDA_GP,
        "lambda_fm": LAMBDA_FM,
        "model_version": "GAN_v2"
    }

    torch.save(checkpoint, MODEL_DIR / filename)


def save_history(history):

    with open(RESULTS_DIR / "training_history.json", "w") as file:
        json.dump(history, file, indent=4)


# ==========================================
# TRAINING
# ==========================================

print("\n===================================")
print("STARTING CONDITIONAL WGAN-GP V2")
print("===================================")

history = []

for epoch in range(EPOCHS):

    generator.train()
    discriminator.train()

    total_g_loss = 0.0
    total_d_loss = 0.0
    total_gp = 0.0
    total_fm = 0.0

    batches = 0
    critic_steps = 0

    for real_samples, labels in train_loader:

        real_samples = real_samples.to(device)
        labels = labels.to(device)

        batch_size = real_samples.size(0)

        # ==================================
        # TRAIN DISCRIMINATOR / CRITIC
        # ==================================

        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        for _ in range(N_CRITIC):

            optimizer_D.zero_grad(set_to_none=True)

            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                device=device
            )

            with torch.no_grad():
                fake_samples = generator(noise, labels)

            real_scores = discriminator(
                real_samples, labels
            )

            fake_scores = discriminator(
                fake_samples, labels
            )

            gp = gradient_penalty(
                discriminator,
                real_samples,
                fake_samples,
                labels
            )

            d_loss = (
                fake_scores.mean()
                - real_scores.mean()
                + LAMBDA_GP * gp
            )

            d_loss.backward()
            optimizer_D.step()

            total_d_loss += d_loss.item()
            total_gp += gp.item()
            critic_steps += 1

        # ==================================
        # FREEZE DISCRIMINATOR PARAMETERS
        # ==================================

        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)

        optimizer_G.zero_grad(set_to_none=True)

        noise = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        generated_samples = generator(noise, labels)

        # Real discriminator features are the target.
        with torch.no_grad():
            _, real_hidden_features = (
                discriminator.forward_with_features(
                    real_samples, labels
                )
            )

        # Keep gradient flow through generated samples
        # into the generator.
        generated_scores, fake_hidden_features = (
            discriminator.forward_with_features(
                generated_samples, labels
            )
        )

        g_adversarial_loss = -generated_scores.mean()

        fm_loss = feature_matching_loss(
            real_hidden_features,
            fake_hidden_features,
            labels
        )

        g_loss = (
            g_adversarial_loss
            + LAMBDA_FM * fm_loss
        )

        g_loss.backward()
        optimizer_G.step()

        # Re-enable discriminator for next critic update.
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        total_g_loss += g_loss.item()
        total_fm += fm_loss.item()

        batches += 1

    # ==================================
    # EPOCH RESULTS
    # ==================================

    if batches == 0 or critic_steps == 0:
        raise RuntimeError("No training batches were processed.")

    avg_g_loss = total_g_loss / batches
    avg_d_loss = total_d_loss / critic_steps
    avg_gp = total_gp / critic_steps
    avg_fm = total_fm / batches

    epoch_record = {
        "epoch": epoch + 1,
        "generator_loss": avg_g_loss,
        "critic_loss": avg_d_loss,
        "gradient_penalty": avg_gp,
        "feature_matching_loss": avg_fm,
        "lambda_fm": LAMBDA_FM
    }

    history.append(epoch_record)

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"G Loss: {avg_g_loss:.4f} "
        f"D Loss: {avg_d_loss:.4f} "
        f"GP: {avg_gp:.4f} "
        f"FM: {avg_fm:.6f}"
    )

    # Save history after every epoch.
    save_history(history)

    # Recovery checkpoint every 5 epochs.
    if (epoch + 1) % 5 == 0:

        save_checkpoint(
            epoch + 1,
            "gan_v2_latest.pth"
        )

        print("GAN v2 recovery checkpoint saved.")

    # Epoch checkpoints every 10 epochs.
    if (epoch + 1) % 10 == 0:

        save_checkpoint(
            epoch + 1,
            f"gan_v2_epoch_{epoch + 1}.pth"
        )


# ==========================================
# SAVE FINAL MODEL
# ==========================================

save_checkpoint(
    EPOCHS,
    "gan_v2_final.pth"
)

save_history(history)


# ==========================================
# COMPLETION
# ==========================================

print("\n===================================")
print("GAN V2 TRAINING COMPLETED")
print("===================================")

print("Model folder:", MODEL_DIR)
print("Results folder:", RESULTS_DIR)
print("Training history saved.")

