#!/usr/bin/python3
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.io as sio
import numpy as np
import torchvision.utils as vutils
from torch.utils.data import DataLoader, TensorDataset


class QRCodeLoss(nn.Module):
    def __init__(self, beta=5):
        super().__init__()
        self.corner_loss = nn.SmoothL1Loss()
        self.patch_loss = nn.BCELoss()
        self.beta = beta

    def forward(self, pred_params, pred_patch, targets, target_patch):
        device = pred_params.device
        gt_points = targets["points"].to(device)

        pred_flat = pred_params.view(pred_params.size(0), -1)
        gt_flat = gt_points.view(gt_points.size(0), -1)
        loss_corner = self.corner_loss(pred_flat, gt_flat)

        loss_patch = self.patch_loss(pred_patch, target_patch.to(device))
        return loss_corner + self.beta * loss_patch


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.act(out)
        return out


class CornerLocatorBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.global_fuse = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        local_feat = self.local(x)
        global_feat = self.global_fuse(x)
        return local_feat + global_feat


class CornerLocatorBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            ResidualBlock(1, 16, stride=2),
            ResidualBlock(16, 32, stride=1),
            nn.Conv2d(32, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 96, stride=2),
            CornerLocatorBlock(96),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(96, 128, stride=2),
            CornerLocatorBlock(128),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(128, 160, stride=2),
            CornerLocatorBlock(160),
        )
        self.stage5 = nn.Sequential(
            ResidualBlock(160, 320, stride=2),
            nn.Conv2d(320, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU(inplace=True),
        )

        channels = 64 + 96 + 128 + 160 + 1280
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(1280, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 8),
        )

    def forward(self, x):
        out1 = self.stage1(x)
        out2 = self.stage2(out1)
        out3 = self.stage3(out2)
        out4 = self.stage4(out3)
        out5 = self.stage5(out4)

        p1 = F.adaptive_avg_pool2d(out1, (8, 8))
        p2 = F.adaptive_avg_pool2d(out2, (8, 8))
        p3 = F.adaptive_avg_pool2d(out3, (8, 8))
        p4 = F.adaptive_avg_pool2d(out4, (8, 8))

        fused = torch.cat([p1, p2, p3, p4, out5], dim=1)
        feats = self.fuse(fused)
        coords = self.head(feats)
        coords = coords.view(-1, 4, 2)
        return coords


class DynamicAdaptiveAmplifier(nn.Module):
    def __init__(self, in_channels=1, mid_channels=16, local_scale=3.0, global_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, 1, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(1)

        self.act = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        self.global_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.local_scale = local_scale
        self.global_scale = global_scale

    def forward(self, x):
        local_feat = self.act(self.bn1(self.conv1(x)))
        local_feat = self.act(self.bn2(self.conv2(local_feat)))
        local_amp = self.sigmoid(self.bn3(self.conv3(local_feat)))
        local_amp = 1 + local_amp * self.local_scale

        global_amp = self.global_fc(x)
        global_amp = 1 + global_amp * self.global_scale

        amp_map = local_amp * global_amp
        out = x * amp_map
        out = torch.clamp(out, 0, 1)
        return out


class DynamicAdaptiveReconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = None
        self.amplifier = DynamicAdaptiveAmplifier(
            in_channels=1,
            mid_channels=16,
            local_scale=3.0,
            global_scale=1.0
        )

    def forward(self, masks: torch.Tensor, bucket_values: torch.Tensor) -> torch.Tensor:
        n_masks, height, width = masks.shape

        if self.scale is None or self.scale.shape[0] != n_masks:
            self.scale = nn.Parameter(torch.ones(n_masks, device=masks.device))
            self.register_parameter("scale", self.scale)

        bucket_values = (bucket_values - bucket_values.min()) / (
            bucket_values.max() - bucket_values.min() + 1e-8
        )

        mean_mask = masks.mean(dim=0, keepdim=True)
        mean_bucket = bucket_values.mean(dim=1, keepdim=True)

        diff_masks = masks - mean_mask
        diff_buckets = bucket_values - mean_bucket

        adaptive_weights = torch.sigmoid(self.scale)
        adaptive_diff_buckets = diff_buckets * adaptive_weights.unsqueeze(0)

        reconstruction = torch.einsum("nhw,bn->bhw", diff_masks, adaptive_diff_buckets) / n_masks

        reconstruction = reconstruction.unsqueeze(1)
        amplified = self.amplifier(reconstruction)
        amplified = amplified.squeeze(1)
        return amplified


class QRCodeReconstructor(nn.Module):
    def __init__(self, in_channels=1, output_size=14):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 256, stride=2),
        )

        self.branch_diffraction = nn.Conv2d(256, 256, kernel_size=7, padding=3)
        self.branch_fluctuation = nn.Conv2d(256, 256, kernel_size=3, padding=2, dilation=2)
        self.branch_scattering = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),
            nn.Sigmoid()
        )

        self.pool = nn.AdaptiveAvgPool2d((output_size, output_size))

        self.alpha = nn.Parameter(torch.tensor(0.33))
        self.beta = nn.Parameter(torch.tensor(0.33))
        self.gamma = nn.Parameter(torch.tensor(0.34))

        self.conv_final = nn.Conv2d(256, 1, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.encoder(x)

        x_diff = self.branch_diffraction(x)
        x_fluc = self.branch_fluctuation(x)
        x_scat = x * self.branch_scattering(x)

        weights = torch.softmax(torch.stack([self.alpha, self.beta, self.gamma]), dim=0)
        x = weights[0] * x_diff + weights[1] * x_fluc + weights[2] * x_scat

        x = self.pool(x)
        x = self.conv_final(x)
        x = torch.sigmoid(x)
        return x


def compute_perspective_transform(src, dst):
    n_batch = src.shape[0]
    ones = torch.ones(n_batch, 4, 1, dtype=src.dtype, device=src.device)

    src_h = torch.cat([src, ones], dim=2)
    dst_h = torch.cat([dst, ones], dim=2)

    a_mat = torch.zeros(n_batch, 8, 8, dtype=src.dtype, device=src.device)
    b_vec = torch.zeros(n_batch, 8, dtype=src.dtype, device=src.device)

    for i in range(4):
        x = src_h[:, i, 0]
        y = src_h[:, i, 1]
        u = dst_h[:, i, 0]
        v = dst_h[:, i, 1]

        row1 = 2 * i
        row2 = 2 * i + 1

        a_mat[:, row1, 0] = x
        a_mat[:, row1, 1] = y
        a_mat[:, row1, 2] = 1
        a_mat[:, row1, 6] = -u * x
        a_mat[:, row1, 7] = -u * y
        b_vec[:, row1] = u

        a_mat[:, row2, 3] = x
        a_mat[:, row2, 4] = y
        a_mat[:, row2, 5] = 1
        a_mat[:, row2, 6] = -v * x
        a_mat[:, row2, 7] = -v * y
        b_vec[:, row2] = v

    h = torch.linalg.solve(a_mat, b_vec.unsqueeze(2)).squeeze(2)
    ones_ = torch.ones(n_batch, 1, dtype=src.dtype, device=src.device)
    h_mat = torch.cat([h, ones_], dim=1).reshape(n_batch, 3, 3)
    return h_mat


def build_perspective_grid(h_mat, out_h, out_w, image_size=256):
    n_batch = h_mat.shape[0]
    device = h_mat.device

    ys, xs = torch.meshgrid(
        torch.arange(out_h, device=device),
        torch.arange(out_w, device=device),
        indexing="ij"
    )

    xs = xs.flatten().float()
    ys = ys.flatten().float()
    ones = torch.ones_like(xs)

    tgt_homo = torch.stack([xs, ys, ones], dim=0)
    tgt_homo = tgt_homo.unsqueeze(0).expand(n_batch, 3, out_h * out_w)

    h_inv = torch.inverse(h_mat)
    src_homo = h_inv.bmm(tgt_homo)

    x_src = src_homo[:, 0] / (src_homo[:, 2] + 1e-8)
    y_src = src_homo[:, 1] / (src_homo[:, 2] + 1e-8)

    x_norm = 2 * x_src / (image_size - 1) - 1.0
    y_norm = 2 * y_src / (image_size - 1) - 1.0

    grid = torch.stack([x_norm, y_norm], dim=2).view(n_batch, out_h, out_w, 2)
    return grid


class QRCodeExtractor(nn.Module):
    def __init__(self, output_size=14):
        super().__init__()
        self.backbone = CornerLocatorBackbone()
        self.reconstructor = QRCodeReconstructor(in_channels=1, output_size=output_size)
        self.reconstruction = DynamicAdaptiveReconstruction()
        self.output_size = output_size

        dst = np.array(
            [[0, 0], [255, 0], [255, 255], [0, 255]],
            dtype=np.float32
        )
        self.register_buffer("dst", torch.from_numpy(dst))

    def forward(self, masks, bucket_values):
        img = self.reconstruction(masks, bucket_values).float()
        img = img.unsqueeze(1)

        raw_points = self.backbone(img)
        points = torch.sigmoid(raw_points)

        n_batch = img.size(0)
        device = img.device

        src = points * 256.0
        dst_base = torch.tensor(
            [[0, 0], [255, 0], [255, 255], [0, 255]],
            device=device,
            dtype=img.dtype
        )
        dst_exp = dst_base.unsqueeze(0).expand(n_batch, -1, -1)

        h_mat = compute_perspective_transform(src, dst_exp)
        grid = build_perspective_grid(h_mat, out_h=256, out_w=256)
        cutted_qr = F.grid_sample(img, grid, mode="nearest", align_corners=False)

        patch = self.reconstructor(cutted_qr)
        return points, cutted_qr, patch


def load_training_data(mat_path):
    data = sio.loadmat(mat_path)

    bucket_vals_np = data["bucket_values"]
    gt_qr_np = data["gt_qr"]
    gt_pts_np = data["gt_points"]

    min_len = min(len(bucket_vals_np), len(gt_qr_np), len(gt_pts_np))
    bucket_vals_np = bucket_vals_np[:min_len]
    gt_qr_np = gt_qr_np[:min_len]
    gt_pts_np = gt_pts_np[:min_len]

    buckets_t = torch.from_numpy(bucket_vals_np).float()
    patches_t = torch.from_numpy(gt_qr_np).unsqueeze(1).float()
    points_t = torch.from_numpy(gt_pts_np).float()

    return TensorDataset(buckets_t, points_t, patches_t)


