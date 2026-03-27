#!/usr/bin/env python3
import os
import glob
import time
import numpy as np
import scipy.io as sio
import torch

from Model_2DCE_Net import QRCodeExtractor
from Model_2DCE_Net import self_decode_bit


def compute_bit_error_count(pred_patch: np.ndarray, gt_qr: np.ndarray) -> tuple[int, int]:
    """Compute bit error count and total bit count."""
    bit_error = (pred_patch != gt_qr).sum()
    total_bits = pred_patch.size
    return int(bit_error), int(total_bits)


def load_mat_data(mat_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load bucket values and ground-truth QR patches from a .mat file."""
    data = sio.loadmat(mat_path)
    bucket_values = data["bucket_values"].astype(np.float32)
    gt_qr = data["gt_qr"].astype(np.int32)
    return bucket_values, gt_qr


def run_inference(model, masks, bucket_values: np.ndarray, batch_size: int, device: torch.device):
    """Run batched inference and return binary predictions and average inference time."""
    num_samples = bucket_values.shape[0]
    pred_list = []
    batch_times_ms = []

    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = start_idx + batch_size
            batch_data = torch.from_numpy(bucket_values[start_idx:end_idx]).to(device)

            start_time = time.time()
            _, _, pred_patch = model(masks, batch_data)
            end_time = time.time()

            batch_times_ms.append((end_time - start_time) * 1000.0)

            pred_bin = (pred_patch > 0.5).cpu().numpy().astype(np.int32).squeeze(1)
            pred_list.append(pred_bin)

    pred_all = np.concatenate(pred_list, axis=0)
    avg_time_ms = float(np.mean(batch_times_ms)) if batch_times_ms else 0.0
    return pred_all, avg_time_ms


def decode_predicted_bits(pred_qr: np.ndarray, password_bits_or_str) -> np.ndarray:
    """Decode predicted QR matrices into bit streams."""
    decoded_bits_all = []
    for qr_img in pred_qr:
        decoded_bits = self_decode_bit(qr_img, password_bits_or_str)
        decoded_bits_all.append(decoded_bits)
    return np.array(decoded_bits_all, dtype=np.int32)


def evaluate_single_file(
    model,
    masks,
    mat_path: str,
    batch_size: int,
    device: torch.device,
    password_bits_or_str,
):
    """Evaluate a single .mat file."""
    bucket_values, gt_qr = load_mat_data(mat_path)

    pred_qr, avg_time_ms = run_inference(
        model=model,
        masks=masks,
        bucket_values=bucket_values,
        batch_size=batch_size,
        device=device,
    )

    bit_error, total_bits = compute_bit_error_count(pred_qr, gt_qr)
    ber = bit_error / total_bits if total_bits > 0 else 0.0

    decoded_bits_all = decode_predicted_bits(pred_qr, password_bits_or_str)
    return ber, bit_error, total_bits, avg_time_ms, decoded_bits_all


def build_paths(config: dict, comp: int):
    """Build mask and model paths."""
    mask_path = os.path.join(config["mask_dir"], f"2560.00{comp}00_or.pt")
    model_path = os.path.join(config["model_root"], f"2560.00{comp}00_best_model.pt")
    return mask_path, model_path


def main():
    config = {
        "batch_size": 1000,
        "mask_dir": "PATH/TO/MASK_DIR",
        "data_root": "PATH/TO/DATA_ROOT",
        "model_root": "PATH/TO/MODEL_ROOT",
        "results_root": "./eval_results",
        "compression_ids": [1, 2, 3, 4, 5],
        "file_ids": [1, 2],
        "password": "000000000000000000",
        "output_size": 14,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    }

    os.makedirs(config["results_root"], exist_ok=True)
    device = torch.device(config["device"])

    subdirs = sorted(glob.glob(os.path.join(config["data_root"], "*_data")))

    for comp in config["compression_ids"]:
        mask_path, model_path = build_paths(config, comp)

        masks = torch.load(mask_path, map_location=device).view(-1, 256, 256).float().to(device)

        model = QRCodeExtractor(output_size=config["output_size"]).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        for subdir in subdirs:
            base_name = os.path.basename(subdir).replace("_data", "")

            for file_id in config["file_ids"]:
                mat_name = f"bucket_values_{base_name}_{comp}.000_{file_id}.mat"
                mat_path = os.path.join(subdir, mat_name)

                ber, bit_error, total_bits, avg_time_ms, decoded_bits_all = evaluate_single_file(
                    model=model,
                    masks=masks,
                    mat_path=mat_path,
                    batch_size=config["batch_size"],
                    device=device,
                    password_bits_or_str=config["password"],
                )

                save_dir = os.path.join(config["results_root"], f"{base_name}_data")
                os.makedirs(save_dir, exist_ok=True)

                save_name = f"predicted_bits_0.00{comp}_{file_id}.csv"
                save_path = os.path.join(save_dir, save_name)
                np.savetxt(save_path, decoded_bits_all, fmt="%d", delimiter=",")

                print(
                    f"{base_name} | comp={comp} | file={file_id} | "
                    f"BER={ber:.6f} | bit_error={bit_error}/{total_bits} | "
                    f"avg_time={avg_time_ms:.4f} ms"
                )


if __name__ == "__main__":
    main()