#!/usr/bin/env python3
import os
import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader

from Model_2DCE_Net import QRCodeExtractor, QRCodeLoss, load_training_data


def build_dataloader(mat_path: str, batch_size: int, num_workers: int) -> DataLoader:
    """Build the training dataloader."""
    dataset = load_training_data(mat_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )


def save_patch_examples(pred_patch, target_patch, save_dir: str) -> None:
    """Save example prediction and target patches."""
    os.makedirs(save_dir, exist_ok=True)
    vutils.save_image(pred_patch[0], os.path.join(save_dir, "prob.png"), normalize=False)
    vutils.save_image(target_patch[0], os.path.join(save_dir, "gt.png"), normalize=False)


def train_one_epoch(model, loader, masks, criterion, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    epoch_loss = 0.0
    last_pred = None
    last_gt = None

    for bucket_vals, points_t, target_patch in loader:
        bucket_vals = bucket_vals.to(device, non_blocking=True)
        points_t = points_t.to(device, non_blocking=True)
        target_patch = target_patch.to(device, non_blocking=True)

        targets = {"points": points_t}

        optimizer.zero_grad()
        _, _, pred_patch = model(masks, bucket_vals)
        loss = criterion(_, pred_patch, targets, target_patch)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        last_pred = pred_patch.detach().cpu()
        last_gt = target_patch.detach().cpu()

    avg_loss = epoch_loss / len(loader)
    return avg_loss, last_pred, last_gt


def train(config: dict) -> None:
    """Run training."""
    os.makedirs(config["results_root"], exist_ok=True)
    patch_dir = os.path.join(config["results_root"], "patches")
    os.makedirs(patch_dir, exist_ok=True)

    device = torch.device(config["device"])

    model = QRCodeExtractor(output_size=config["output_size"]).to(device)
    criterion = QRCodeLoss(beta=config["loss_beta"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    loader = build_dataloader(
        mat_path=config["train_mat_path"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
    )

    masks = torch.load(config["mask_path"], map_location=device).view(-1, 256, 256).float().to(device)

    best_loss = float("inf")

    for epoch in range(1, config["num_epochs"] + 1):
        avg_loss, last_pred, last_gt = train_one_epoch(
            model=model,
            loader=loader,
            masks=masks,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f}")

        if last_pred is not None and last_gt is not None:
            save_patch_examples(last_pred, last_gt, patch_dir)

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(config["results_root"], config["model_name"])
            torch.save(model.state_dict(), save_path)

    print(f"Best Loss: {best_loss:.4f}")


if __name__ == "__main__":
    config = {
        "batch_size": 100,
        "num_epochs": 100,
        "learning_rate": 1e-4,
        "loss_beta": 1.0,
        "mask_path": "PATH/TO/MASK_FILE.pt",
        "train_mat_path": "PATH/TO/TRAIN_DATA.mat",
        "results_root": "./results",
        "model_name": "best_model.pt",
        "output_size": 14,
        "num_workers": 4,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    }

    train(config)