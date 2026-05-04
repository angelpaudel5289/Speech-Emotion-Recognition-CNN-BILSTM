"""
train.py
========
Training and validation pipeline for the speech emotion recognition challenge.

Trains the baseline model, saves the best checkpoint, and plots loss curves.
Integrates Weights & Biases (wandb) for experiment tracking.

Usage:
    python train.py --data_dir dataset --results_dir results --team_name "Team Awesome"

    # Optional: give the run a custom name
    python train.py --data_dir dataset --results_dir results --team_name "Team Awesome" --run_name baseline_experiment

Outputs saved to <results_dir>/<team_name>/:
    best_model.pt     <- model weights with the lowest validation loss
    checkpoint.pt     <- latest checkpoint for resuming interrupted runs
    norm_stats.pt     <- training set normalisation statistics (needed by test.py)
    loss_curve.png    <- training and validation loss/accuracy curves
"""

import argparse
import json                 # ADDED
import csv                  # ADDED
import wandb
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from dataloader import get_dataloaders
from model import SERModel  # CHANGED: was "from baseline import BaselineLSTM"


# ── Default hyperparameters ────────────────────────────────────────────────────
# CHANGED: updated to match SERModel. Original baseline values shown in comments.
CONFIG = {
    "cnn_channels":  [32, 64, 128,256],  # ADDED  (baseline had no CNN)
    "lstm_hidden":   256,            # CHANGED (baseline: 128)
    "lstm_layers":   2,              # unchanged
    "lstm_dropout":  0.35,            # CHANGED (baseline: 0.0)
    "fc_dropout":    0.5,            # ADDED   (baseline had no FC dropout)
    "batch_size":    128,             # unchanged
    "learning_rate": 5e-4,           # CHANGED (baseline: 1e-2)
    "num_epochs":    100,            # unchanged
    "patience":      15,             # unchanged
    "patience_lr":   7,              # unchanged
    "val_split":     0.15,           # unchanged
}


# ── One training epoch ─────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha=0.0):
    """Run one training epoch with mixup augmentation."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc="  Train", leave=False)
    for specs, labels in pbar:
        specs, labels = specs.to(device), labels.to(device)

        # Mixup: blend two batches with weight lam ~ Beta(alpha, alpha)
        if mixup_alpha > 0:
            lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample())
            perm = torch.randperm(specs.size(0), device=device)
            mixed_specs = lam * specs + (1 - lam) * specs[perm]
            labels_a, labels_b = labels, labels[perm]
        else:
            mixed_specs = specs
            lam = 1.0
            labels_a = labels_b = labels

        optimizer.zero_grad()
        logits = model(mixed_specs)
        loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * specs.size(0)
        target_for_acc = labels_a if lam > 0.5 else labels_b
        correct += (logits.argmax(dim=1) == target_for_acc).sum().item()
        total += specs.size(0)

        wandb.log({"train/step_loss": loss.item()})
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / total, correct / total


# ── Validation epoch ───────────────────────────────────────────────────────────
def validate(model, loader, criterion, device):
    """Run one validation epoch."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc="  Val  ", leave=False)
    with torch.no_grad():
        for specs, labels in pbar:
            specs, labels = specs.to(device), labels.to(device)
            logits = model(specs)
            loss   = criterion(logits, labels)

            total_loss += loss.item() * specs.size(0)
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            total      += specs.size(0)

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / total, correct / total


# ── Loss curve plotting ────────────────────────────────────────────────────────
def plot_curves(train_losses, val_losses, train_accs, val_accs,
                save_path, stopped_epoch=None):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    ax1.plot(epochs, train_losses, "b-o", markersize=4, label="Train")
    ax1.plot(epochs, val_losses,   "r-o", markersize=4, label="Validation")
    if stopped_epoch:
        ax1.axvline(x=stopped_epoch, color="gray", linestyle="--",
                    label=f"Early stop (epoch {stopped_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, [a * 100 for a in train_accs], "b-o", markersize=4,
             label="Train")
    ax2.plot(epochs, [a * 100 for a in val_accs],   "r-o", markersize=4,
             label="Validation")
    if stopped_epoch:
        ax2.axvline(x=stopped_epoch, color="gray", linestyle="--",
                    label=f"Early stop (epoch {stopped_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Loss curves saved to: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main(args):
    output_dir = Path(args.results_dir) / args.team_name.replace(" ", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "checkpoint.pt"
    best_model_path = output_dir / "best_model.pt"
    norm_stats_path = output_dir / "norm_stats.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nLoading data...")
    train_loader, val_loader, _, mean, std = get_dataloaders(
        data_dir   = args.data_dir,
        val_split  = CONFIG["val_split"],
        batch_size = CONFIG["batch_size"],
    )
    torch.save({"mean": mean, "std": std}, norm_stats_path)

    # ── Model, optimiser, scheduler ───────────────────────────────────────────
    # CHANGED: was BaselineLSTM(...) — now SERModel with updated CONFIG keys
    model = SERModel(
        cnn_channels = CONFIG["cnn_channels"],
        lstm_hidden  = CONFIG["lstm_hidden"],
        lstm_layers  = CONFIG["lstm_layers"],
        lstm_dropout = CONFIG["lstm_dropout"],
        fc_dropout   = CONFIG["fc_dropout"],
    ).to(device)
    print(f"\nModel: {model.__class__.__name__}")
    print(f"Trainable parameters: {model.count_parameters():,}")

    # Class weighting — emphasize harder classes (fear, happy) based on prior performance
    class_weights = torch.tensor([1.0, 1.1, 1.3, 1.3, 1.0, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["num_epochs"], eta_min=1e-6
    )

    # ── Resume logic ──────────────────────────────────────────────────────────
    start_epoch      = 0
    best_val_loss    = float("inf")
    patience_counter = 0
    stopped_epoch    = None
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    wandb_id = wandb.util.generate_id()

    if checkpoint_path.exists():
        print(f"\nFound checkpoint at {checkpoint_path}. Resuming training...")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch      = ckpt["epoch"] + 1
        best_val_loss    = ckpt["best_val_loss"]
        patience_counter = ckpt["patience_counter"]
        train_losses     = ckpt["train_losses"]
        val_losses       = ckpt["val_losses"]
        train_accs       = ckpt["train_accs"]
        val_accs         = ckpt["val_accs"]
        wandb_id         = ckpt["wandb_id"]
        print(f"Resuming from epoch {start_epoch} | "
              f"best val loss so far: {best_val_loss:.4f}")
    else:
        print("No checkpoint found. Starting from scratch.")

    # ── Wandb initialisation ──────────────────────────────────────────────────
    run_name = args.run_name or (
        f"ser-lr{CONFIG['learning_rate']}-h{CONFIG['lstm_hidden']}"
    )
    wandb.init(
        project = "CSE 5526 - Programming Challenge",
        name    = run_name,
        config  = CONFIG,
        id      = wandb_id,
        resume  = "allow",
    )
    wandb.define_metric("epoch")
    wandb.define_metric("epoch/*", step_metric="epoch")

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\nTraining for up to {CONFIG['num_epochs']} epochs "
          f"(early stopping patience = {CONFIG['patience']})...\n")

    for epoch in range(start_epoch, CONFIG["num_epochs"]):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        lr = optimizer.param_groups[0]["lr"]

        wandb.log({
            "epoch":             epoch,
            "epoch/train_loss":  train_loss,
            "epoch/val_loss":    val_loss,
            "epoch/train_acc":   train_acc * 100,
            "epoch/val_acc":     val_acc   * 100,
            "epoch/lr":          lr,
        })

        print(f"Epoch {epoch + 1:>3}/{CONFIG['num_epochs']}  "
              f"train_loss: {train_loss:.4f}  train_acc: {train_acc:.4f}  "
              f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.4f}  "
              f"lr: {lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> New best model saved (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                stopped_epoch = epoch + 1
                print(f"\nEarly stopping triggered at epoch {stopped_epoch}.")
                break

        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss":        best_val_loss,
            "patience_counter":     patience_counter,
            "train_losses":         train_losses,
            "val_losses":           val_losses,
            "train_accs":           train_accs,
            "val_accs":             val_accs,
            "wandb_id":             wandb_id,
        }, checkpoint_path)

    # ── Post-training ──────────────────────────────────────────────────────────
    plot_curves(
        train_losses, val_losses,
        train_accs,   val_accs,
        save_path     = output_dir / "loss_curve.png",
        stopped_epoch = stopped_epoch,
    )

    wandb.log({"loss_curve": wandb.Image(str(output_dir / "loss_curve.png"))})

    print(f"\nBest model saved to : {best_model_path}")
    print(f"Norm stats saved to : {norm_stats_path}")

    # ── ADDED: save experiment history ────────────────────────────────────────
    save_run_config(output_dir, run_name)
    append_experiment_log(
        log_path      = output_dir / "experiment_log.csv",
        run_name      = run_name,
        best_val_loss = best_val_loss,
        final_val_acc = val_accs[-1] if val_accs else 0.0,
    )
    # ── END ADDED ─────────────────────────────────────────────────────────────

    wandb.finish()

# =============================================================================
# ADDED CODE — experiment history tracking
# Everything below this line was not in the original baseline train.py.
# =============================================================================

def save_run_config(output_dir, run_name):
    """Save CONFIG and run_name to config_<run_name>.json inside output_dir.

    Each run writes its own JSON file so you never lose a previous config
    even if you change CONFIG and train again without changing run_name.
    """
    config_path = output_dir / f"config_{run_name}.json"
    payload = {"run_name": run_name, **CONFIG}
    # Serialise cnn_channels list to a plain string for readability
    payload["cnn_channels"] = str(payload["cnn_channels"])
    with open(config_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Config saved         : {config_path}")


def append_experiment_log(log_path, run_name, best_val_loss, final_val_acc):
    """Append one row to experiment_log.csv so every run is permanently recorded.

    The CSV will contain one row per training run with:
      - run_name      : which experiment this was
      - best_val_loss : the lowest validation loss seen during training
      - final_val_acc : validation accuracy at the last epoch
      - all CONFIG keys : the exact hyperparameters used

    test.py adds the weighted_f1 column when you evaluate a run, giving you
    a complete table perfect for the presentation experiments section.

    Args:
        log_path      : path to experiment_log.csv
        run_name      : identifier for this run
        best_val_loss : lowest validation loss from training
        final_val_acc : val accuracy at last epoch
    """
    fieldnames = ["run_name", "best_val_loss", "final_val_acc",
                  "weighted_f1"] + list(CONFIG.keys())

    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        cfg_copy = dict(CONFIG)
        cfg_copy["cnn_channels"] = str(cfg_copy["cnn_channels"])
        writer.writerow({
            "run_name":      run_name,
            "best_val_loss": round(best_val_loss, 6),
            "final_val_acc": round(final_val_acc, 6),
            "weighted_f1":   "",        # filled in by test.py after evaluation
            **cfg_copy,
        })
    print(f"Experiment log updated: {log_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the speech emotion recognition model."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="dataset",
        help="Root dataset directory containing train/ and test/ "
             "(default: dataset)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Root directory where results are saved (default: results)",
    )
    parser.add_argument(
        "--team_name",
        type=str,
        default="baseline",
        help="Team name — output is saved to <results_dir>/<team_name>/ "
             "(default: baseline)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="run_01",
        help="Name for this run — change it each time you adjust hyperparams "
             "so the experiment log keeps a distinct row (default: run_01)",
    )
    main(parser.parse_args())


