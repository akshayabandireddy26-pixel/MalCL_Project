import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import random
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
CL = ROOT / "continual_learning"
DATA = CL / "data"
MODELS = CL / "models"
RESULTS = CL / "results" / "tasks_2_to_6"
GAN_MODELS = MODELS / "incremental_gans"

from cnn_model import MalwareCNN
from gan.generator import MalwareGenerator
from gan.discriminator import MalwareDiscriminator

RESULTS.mkdir(parents=True, exist_ok=True)
GAN_MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
LATENT_DIM = 128
INPUT_DIM = 2381
NUM_CLASSES = 57

GAN_EPOCHS = 10
CNN_EPOCHS = 15
BATCH_SIZE = 128
REPLAY_PER_CLASS = 20
N_CRITIC = 2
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

with open(CL / "config" / "task_config.json") as f:
    config = json.load(f)

tasks = config["tasks"]

X_train = np.load(DATA / "X_train_scaled.npy")
y_train = np.load(DATA / "y_train.npy")
X_val = np.load(DATA / "X_val_scaled.npy")
y_val = np.load(DATA / "y_val.npy")

initial_ids = tasks[0]["class_ids"]

initial_gan_path = (
    MODELS / "gan_initial_27" / "gan_initial_27_final.pth"
)

initial_cnn_path = MODELS / "initial_cnn_best.pth"

no_replay_checkpoint = MODELS / "task1_no_replay_best.pth"
replay_checkpoint = MODELS / "task1_gan_replay_best.pth"

if not initial_gan_path.exists():
    raise FileNotFoundError(initial_gan_path)

if not no_replay_checkpoint.exists():
    raise FileNotFoundError(no_replay_checkpoint)

if not replay_checkpoint.exists():
    raise FileNotFoundError(replay_checkpoint)

print("Device:", device)
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


def train_task_gan(task_number, class_ids):
    """Train a conditional GAN using only the current task's real samples."""

    checkpoint_path = GAN_MODELS / f"task_{task_number}_gan.pth"

    if checkpoint_path.exists():
        print(f"Using existing GAN: {checkpoint_path}")
        return checkpoint_path

    mask = np.isin(y_train, class_ids)
    task_X = X_train[mask]
    task_y = y_train[mask]

    print(
        f"\nTraining GAN for Task {task_number}: "
        f"{len(class_ids)} families, {len(task_y)} samples"
    )

    dataset = TensorDataset(
        torch.tensor(task_X, dtype=torch.float32),
        torch.tensor(task_y, dtype=torch.long)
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

    for epoch in range(GAN_EPOCHS):
        generator.train()
        discriminator.train()

        g_losses = []
        d_losses = []

        for real, labels in loader:
            real = real.to(device)
            labels = labels.to(device)
            batch_size = real.size(0)

            for _ in range(N_CRITIC):
                optimizer_D.zero_grad()

                noise = torch.randn(batch_size, LATENT_DIM, device=device)

                with torch.no_grad():
                    fake = generator(noise, labels)

                real_scores = discriminator(real, labels)
                fake_scores = discriminator(fake, labels)

                alpha = torch.rand(batch_size, 1, device=device)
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

                gradients = gradients.reshape(batch_size, -1)
                gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

                d_loss = (
                    fake_scores.mean()
                    - real_scores.mean()
                    + LAMBDA_GP * gp
                )

                d_loss.backward()
                optimizer_D.step()

            optimizer_G.zero_grad()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            noise = torch.randn(batch_size, LATENT_DIM, device=device)
            generated = generator(noise, labels)
            g_loss = -discriminator(generated, labels).mean()

            g_loss.backward()
            optimizer_G.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())

        print(
            f"GAN Task {task_number} "
            f"Epoch {epoch + 1}/{GAN_EPOCHS} | "
            f"G: {np.mean(g_losses):.4f} | "
            f"D: {np.mean(d_losses):.4f}"
        )

    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "latent_dim": LATENT_DIM,
        "num_classes": NUM_CLASSES,
        "input_dim": INPUT_DIM,
        "trained_class_ids": list(class_ids)
    }

    torch.save(checkpoint, checkpoint_path)
    print("Saved GAN:", checkpoint_path)

    return checkpoint_path


def generate_replay(class_ids, gan_paths):
    """Generate replay samples from all previously trained GANs."""

    generated_X = []
    generated_y = []

    for gan_path in gan_paths:
        checkpoint = torch.load(
            gan_path,
            map_location=device,
            weights_only=True
        )

        trained_ids = checkpoint["trained_class_ids"]

        generator = MalwareGenerator(
            latent_dim=checkpoint["latent_dim"],
            num_classes=checkpoint["num_classes"],
            output_dim=checkpoint["input_dim"]
        ).to(device)

        generator.load_state_dict(checkpoint["generator_state_dict"])
        generator.eval()

        with torch.no_grad():
            for class_id in trained_ids:
                if class_id not in class_ids:
                    continue

                noise = torch.randn(
                    REPLAY_PER_CLASS,
                    checkpoint["latent_dim"],
                    device=device
                )

                labels = torch.full(
                    (REPLAY_PER_CLASS,),
                    int(class_id),
                    dtype=torch.long,
                    device=device
                )

                samples = generator(noise, labels)

                generated_X.append(samples.cpu().numpy())
                generated_y.append(
                    np.full(REPLAY_PER_CLASS, class_id, dtype=np.int64)
                )

        del generator

    if not generated_X:
        raise RuntimeError("No replay samples were generated.")

    return (
        np.concatenate(generated_X).astype(np.float32),
        np.concatenate(generated_y).astype(np.int64)
    )


def evaluate_model(model, seen_ids, old_ids, new_ids):
    model.eval()

    mask = np.isin(y_val, seen_ids)
    eval_X = torch.tensor(X_val[mask], dtype=torch.float32)
    eval_y = y_val[mask]

    predictions = []

    with torch.no_grad():
        for start in range(0, len(eval_X), BATCH_SIZE):
            batch = eval_X[start:start + BATCH_SIZE].to(device)
            logits = model(batch.unsqueeze(1))

            unseen = [i for i in range(NUM_CLASSES) if i not in seen_ids]
            logits[:, unseen] = -1e9

            predictions.extend(
                logits.argmax(dim=1).cpu().numpy().tolist()
            )

    predictions = np.asarray(predictions)

    old_mask = np.isin(eval_y, old_ids)
    new_mask = np.isin(eval_y, new_ids)

    return {
        "accuracy": float(accuracy_score(eval_y, predictions)),
        "macro_precision": float(
            precision_score(
                eval_y, predictions, labels=seen_ids,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                eval_y, predictions, labels=seen_ids,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                eval_y, predictions, labels=seen_ids,
                average="macro", zero_division=0
            )
        ),
        "old_accuracy": float(
            accuracy_score(eval_y[old_mask], predictions[old_mask])
        ) if old_mask.any() else None,
        "old_macro_f1": float(
            f1_score(
                eval_y[old_mask], predictions[old_mask],
                labels=old_ids, average="macro", zero_division=0
            )
        ) if old_mask.any() else None,
        "new_accuracy": float(
            accuracy_score(eval_y[new_mask], predictions[new_mask])
        ),
        "new_macro_f1": float(
            f1_score(
                eval_y[new_mask], predictions[new_mask],
                labels=new_ids, average="macro", zero_division=0
            )
        )
    }


def train_cnn_stage(
    start_checkpoint,
    train_X,
    train_y,
    seen_ids,
    old_ids,
    new_ids,
    output_prefix
):
    model = MalwareCNN(
        input_features=INPUT_DIM,
        num_classes=NUM_CLASSES
    ).to(device)

    model.load_state_dict(
        torch.load(
            start_checkpoint,
            map_location=device,
            weights_only=True
        )
    )

    dataset = TensorDataset(
        torch.tensor(train_X, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1
    history = []

    best_path = MODELS / f"{output_prefix}_best.pth"
    final_path = MODELS / f"{output_prefix}_final.pth"

    unseen = [i for i in range(NUM_CLASSES) if i not in seen_ids]

    for epoch in range(CNN_EPOCHS):
        model.train()
        losses = []

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_X.unsqueeze(1))
            logits[:, unseen] = -1e9

            loss = criterion(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        metrics = evaluate_model(
            model, seen_ids, old_ids, new_ids
        )

        record = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            **metrics
        }
        history.append(record)

        print(
            f"{output_prefix} | Epoch {epoch + 1}/{CNN_EPOCHS} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f} | "
            f"Old F1: {metrics['old_macro_f1']:.4f} | "
            f"New F1: {metrics['new_macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), best_path)

    torch.save(model.state_dict(), final_path)

    with open(RESULTS / f"{output_prefix}_history.json", "w") as f:
        json.dump(history, f, indent=4)

    best_model = MalwareCNN(
        input_features=INPUT_DIM,
        num_classes=NUM_CLASSES
    ).to(device)

    best_model.load_state_dict(
        torch.load(best_path, map_location=device, weights_only=True)
    )

    final_metrics = evaluate_model(
        best_model, seen_ids, old_ids, new_ids
    )

    return best_path, final_metrics


# ---------------------------------------------------------
# Prepare the missing Task 1 GAN.
# This GAN learns only the five Task 1 families.
# ---------------------------------------------------------

task1_ids = tasks[1]["class_ids"]

task1_gan_path = train_task_gan(1, task1_ids)

# Existing initial GAN represents the original 27 families.
previous_gans = [initial_gan_path, task1_gan_path]

previous_no_replay = no_replay_checkpoint
previous_replay = replay_checkpoint

all_seen_ids = list(initial_ids)
comparison_rows = []

# Tasks 2 through 6.
for task_index in range(2, 7):
    task = tasks[task_index]
    task_number = task_index
    new_ids = list(task["class_ids"])
    old_ids = list(all_seen_ids)
    seen_ids = old_ids + new_ids

    print("\n" + "=" * 65)
    print(f"STARTING TASK {task_number}")
    print("Old families:", len(old_ids))
    print("New families:", len(new_ids))
    print("Total seen families:", len(seen_ids))
    print("=" * 65)

    new_mask = np.isin(y_train, new_ids)
    new_X = X_train[new_mask]
    new_y = y_train[new_mask]

    # Train a GAN for this task's families so later tasks can replay them.
    if task_number < 6:
        current_gan = train_task_gan(task_number, new_ids)
    else:
        current_gan = None

    # Track A: no replay.
    no_prefix = f"task{task_number}_no_replay"

    no_path, no_metrics = train_cnn_stage(
        previous_no_replay,
        new_X,
        new_y,
        seen_ids,
        old_ids,
        new_ids,
        no_prefix
    )

    previous_no_replay = no_path

    # Track B: replay from every previously trained GAN.
    replay_X, replay_y = generate_replay(
        old_ids,
        previous_gans
    )

    combined_X = np.concatenate([new_X, replay_X])
    combined_y = np.concatenate([new_y, replay_y])

    replay_prefix = f"task{task_number}_gan_replay"

    replay_path, replay_metrics = train_cnn_stage(
        previous_replay,
        combined_X,
        combined_y,
        seen_ids,
        old_ids,
        new_ids,
        replay_prefix
    )

    previous_replay = replay_path

    comparison_rows.append({
        "task": task_number,
        "families_seen": len(seen_ids),
        "new_real_samples": len(new_y),
        "replay_samples": len(replay_y),
        "no_replay_accuracy": no_metrics["accuracy"],
        "no_replay_macro_f1": no_metrics["macro_f1"],
        "no_replay_old_f1": no_metrics["old_macro_f1"],
        "no_replay_new_f1": no_metrics["new_macro_f1"],
        "gan_replay_accuracy": replay_metrics["accuracy"],
        "gan_replay_macro_f1": replay_metrics["macro_f1"],
        "gan_replay_old_f1": replay_metrics["old_macro_f1"],
        "gan_replay_new_f1": replay_metrics["new_macro_f1"]
    })

    all_seen_ids = seen_ids

    if current_gan is not None:
        previous_gans.append(current_gan)

    pd.DataFrame(comparison_rows).to_csv(
        RESULTS / "task_comparison.csv",
        index=False
    )

    print(f"\nTASK {task_number} COMPLETE")
    print("No replay macro F1:", no_metrics["macro_f1"])
    print("GAN replay macro F1:", replay_metrics["macro_f1"])

print("\n========== TASKS 2–6 COMPLETE ==========")
print("Comparison:", RESULTS / "task_comparison.csv")
print("Task histories:", RESULTS)
print("CNN checkpoints:", MODELS)
print("GAN checkpoints:", GAN_MODELS)
print("Device:", device)
