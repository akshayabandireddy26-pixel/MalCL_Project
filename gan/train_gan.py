
import os
import sys
import json
import random
import joblib
import numpy as np
import torch
import torch.optim as optim

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ==========================================
# PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from cnn_model import device
from gan.generator import MalwareGenerator
from gan.discriminator import MalwareDiscriminator


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "gan"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"

INPUT_DIM = 2381
NUM_CLASSES = 57
LATENT_DIM = 128

BATCH_SIZE = 128
EPOCHS = 20 # Initially test with one epoch

LEARNING_RATE = 0.0001

N_CRITIC = 3
LAMBDA_GP = 10

SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Using device:", device)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

X = np.load(
    DATA_DIR / "X_train.npy",
    mmap_mode="r"
)

y = np.load(
    DATA_DIR / "y_train.npy"
)

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

if X.ndim != 2 or X.shape[1] != INPUT_DIM:
    raise ValueError("Incorrect feature dimensions.")

if len(np.unique(y)) != NUM_CLASSES:
    raise ValueError("Expected 57 malware families.")

if not np.isfinite(y).all():
    raise ValueError("Labels contain invalid values.")

if y.min() < 0 or y.max() >= NUM_CLASSES:
    raise ValueError("Invalid malware-family labels.")


# ==========================================
# STRATIFIED TRAINING-VALIDATION SPLIT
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

print("\nLoading CNN scaler...")

scaler = joblib.load(SCALER_PATH)

if scaler.n_features_in_ != INPUT_DIM:
    raise ValueError("Scaler dimension mismatch.")

print("Scaler loaded successfully.")


# ==========================================
# DATASET CLASS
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


train_dataset = MalwareDataset(
    X,
    y,
    train_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)


# ==========================================
# INITIALIZE GENERATOR
# ==========================================

generator = MalwareGenerator(
    latent_dim=LATENT_DIM,
    num_classes=NUM_CLASSES,
    output_dim=INPUT_DIM
).to(device)


# ==========================================
# INITIALIZE DISCRIMINATOR
# ==========================================

discriminator = MalwareDiscriminator(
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

    gradients = gradients.reshape(
        batch_size, -1
    )

    gradient_norm = gradients.norm(2, dim=1)

    penalty = ((gradient_norm - 1) ** 2).mean()

    return penalty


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

        "scaler_path": str(SCALER_PATH)
    }

    torch.save(
        checkpoint,
        MODEL_DIR / filename
    )


# ==========================================
# TRAINING
# ==========================================

print("\n===================================")
print("STARTING CONDITIONAL WGAN-GP")
print("===================================")

history = []

for epoch in range(EPOCHS):

    generator.train()
    discriminator.train()

    total_g_loss = 0.0
    total_d_loss = 0.0
    total_gp = 0.0

    batches = 0

    for real_samples, labels in train_loader:

        real_samples = real_samples.to(device)
        labels = labels.to(device)

        batch_size = real_samples.size(0)

        # -------------------------------
        # TRAIN DISCRIMINATOR / CRITIC
        # -------------------------------

        for _ in range(N_CRITIC):

            optimizer_D.zero_grad(set_to_none=True)

            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                device=device
            )

            with torch.no_grad():

                fake_samples = generator(
                    noise,
                    labels
                )

            real_scores = discriminator(
                real_samples,
                labels
            )

            fake_scores = discriminator(
                fake_samples,
                labels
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

        # -------------------------------
        # TRAIN GENERATOR
        # -------------------------------

        optimizer_G.zero_grad(set_to_none=True)

        noise = torch.randn(
            batch_size,
            LATENT_DIM,
            device=device
        )

        generated_samples = generator(
            noise,
            labels
        )

        generated_scores = discriminator(
            generated_samples,
            labels
        )

        g_loss = -generated_scores.mean()

        g_loss.backward()

        optimizer_G.step()

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()
        total_gp += gp.item()

        batches += 1

    # -------------------------------
    # EPOCH RESULTS
    # -------------------------------

    avg_g_loss = total_g_loss / batches
    avg_d_loss = total_d_loss / batches
    avg_gp = total_gp / batches

    history.append({

        "epoch": epoch + 1,

        "generator_loss": avg_g_loss,

        "critic_loss": avg_d_loss,

        "gradient_penalty": avg_gp
    })

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"G Loss: {avg_g_loss:.4f} "
        f"D Loss: {avg_d_loss:.4f} "
        f"GP: {avg_gp:.4f}"
    )

    # Save checkpoint every 5 epochs

    if (epoch + 1) % 5 == 0:

        save_checkpoint(
            epoch + 1,
            "gan_latest.pth"
        )

        print("Recovery checkpoint saved.")

    # Save model every 10 epochs

    if (epoch + 1) % 10 == 0:

        save_checkpoint(
            epoch + 1,
            f"gan_epoch_{epoch + 1}.pth"
        )


# ==========================================
# SAVE FINAL MODEL
# ==========================================

save_checkpoint(
    EPOCHS,
    "gan_final.pth"
)

with open(
    MODEL_DIR / "training_history.json",
    "w"
) as file:

    json.dump(
        history,
        file,
        indent=4
    )


# ==========================================
# COMPLETION
# ==========================================

print("\n===================================")
print("GAN TRAINING COMPLETED")
print("===================================")

print("Generator and discriminator saved.")
print("Location:", MODEL_DIR)

print("Training history saved.")

print("\nNext: Evaluate generated malware samples.")
