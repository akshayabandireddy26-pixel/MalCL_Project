import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gan.generator import MalwareGenerator
from gan.discriminator import MalwareDiscriminator

CL = ROOT / "continual_learning"
DATA = CL / "data"
MODELS = CL / "models" / "gan_initial_27"
RESULTS = CL / "results" / "gan_initial_27"
CONFIG = CL / "config" / "task_config.json"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# Training settings
SEED = 42
LATENT_DIM = 128
NUM_CLASSES = 57
INPUT_DIM = 2381
BATCH_SIZE = 128
EPOCHS = 20
N_CRITIC = 3
LAMBDA_GP = 10
LR = 0.0001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

with open(CONFIG) as f:
    config = json.load(f)

initial_ids = np.array(config["tasks"][0]["class_ids"])

# Load the continual-learning training data.
X_train = np.load(DATA / "X_train_scaled.npy")
y_train = np.load(DATA / "y_train.npy")

# IMPORTANT: use only the initial 27 families.
mask = np.isin(y_train, initial_ids)
X_initial = X_train[mask]
y_initial = y_train[mask]

print("Device:", device)
print("Initial families:", len(initial_ids))
print("Training samples:", len(y_initial))
print("Feature count:", X_initial.shape[1])

dataset = TensorDataset(
    torch.tensor(X_initial, dtype=torch.float32),
    torch.tensor(y_initial, dtype=torch.long)
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

generator = MalwareGenerator(
    latent_dim=LATENT_DIM,
    num_classes=NUM_CLASSES,
    output_dim=INPUT_DIM
).to(device)

discriminator = MalwareDiscriminator(
    input_dim=INPUT_DIM,
    num_classes=NUM_CLASSES
).to(device)

optimizer_G = torch.optim.Adam(
    generator.parameters(), lr=LR, betas=(0.0, 0.9)
)

optimizer_D = torch.optim.Adam(
    discriminator.parameters(), lr=LR, betas=(0.0, 0.9)
)

def gradient_penalty(real, fake, labels):
    alpha = torch.rand(real.size(0), 1, device=device)
    interpolated = (
        alpha * real + (1 - alpha) * fake
    ).requires_grad_(True)

    scores = discriminator(interpolated, labels)

    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

history = []

for epoch in range(EPOCHS):
    generator.train()
    discriminator.train()

    g_losses = []
    d_losses = []
    gp_losses = []

    for real, labels in loader:
        real = real.to(device)
        labels = labels.to(device)
        batch_size = real.size(0)

        # Train the discriminator / critic.
        for _ in range(N_CRITIC):
            optimizer_D.zero_grad()

            noise = torch.randn(batch_size, LATENT_DIM, device=device)

            with torch.no_grad():
                fake = generator(noise, labels)

            real_scores = discriminator(real, labels)
            fake_scores = discriminator(fake, labels)

            gp = gradient_penalty(real, fake, labels)

            d_loss = (
                fake_scores.mean()
                - real_scores.mean()
                + LAMBDA_GP * gp
            )

            d_loss.backward()
            optimizer_D.step()

        # Train the generator.
        optimizer_G.zero_grad()

        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)

        noise = torch.randn(batch_size, LATENT_DIM, device=device)
        generated = generator(noise, labels)
        generated_scores = discriminator(generated, labels)

        g_loss = -generated_scores.mean()
        g_loss.backward()
        optimizer_G.step()

        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())
        gp_losses.append(gp.item())

    record = {
        "epoch": epoch + 1,
        "generator_loss": float(np.mean(g_losses)),
        "discriminator_loss": float(np.mean(d_losses)),
        "gradient_penalty": float(np.mean(gp_losses))
    }
    history.append(record)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"G Loss: {record['generator_loss']:.4f} | "
        f"D Loss: {record['discriminator_loss']:.4f} | "
        f"GP: {record['gradient_penalty']:.4f}"
    )

    checkpoint = {
        "epoch": epoch + 1,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "latent_dim": LATENT_DIM,
        "num_classes": NUM_CLASSES,
        "input_dim": INPUT_DIM,
        "trained_class_ids": initial_ids.tolist()
    }

    if (epoch + 1) % 5 == 0:
        torch.save(
            checkpoint,
            MODELS / f"gan_initial_27_epoch_{epoch + 1}.pth"
        )

# Save the final model separately.
torch.save(checkpoint, MODELS / "gan_initial_27_final.pth")

with open(RESULTS / "training_history.json", "w") as f:
    json.dump(history, f, indent=4)

print("\n========== INITIAL 27-FAMILY GAN COMPLETE ==========")
print("Families used:", len(initial_ids))
print("Training samples:", len(y_initial))
print("Final checkpoint:", MODELS / "gan_initial_27_final.pth")
print("Training history:", RESULTS / "training_history.json")
