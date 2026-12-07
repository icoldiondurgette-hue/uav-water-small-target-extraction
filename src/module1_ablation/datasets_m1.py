#!/usr/bin/env python3
"""
Datasets for Module 1 3-Group Ablation:
  - Stage A: LaRS v1.0.0 (6-class panoptic + binary foreground + small-target mask)
  - Stage B: WaterScenes (RGB + 5-channel structured 4D radar prior M_geo = [h, v, power, V_valid, P_conf])
Auto-unpacks from /content/drive/MyDrive/seg_benchmark/datasets_raw/ if local /content/data/ is empty.
"""
import glob
import os
import random
import subprocess
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_rgb(img_rgb: np.ndarray) -> torch.Tensor:
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def ensure_lars_unpacked(
    local_root="/content/data/lars",
    drive_raw_root="/content/drive/MyDrive/seg_benchmark/datasets_raw",
):
    """Find or unpack LaRS v1.0.0 images and annotations into /content/data/lars."""
    candidates = [
        local_root,
        "/content/lars",
        "/content/data/LaRS",
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "train", "images")) or os.path.isdir(
            os.path.join(c, "lars_v1.0.0_images", "train", "images")
        ):
            return c

    os.makedirs(local_root, exist_ok=True)
    for fname in ["lars_v1.0.0_annotations.zip", "lars_v1.0.0_images.zip"]:
        hits = glob.glob(os.path.join(drive_raw_root, "**", fname), recursive=True)
        if hits:
            print(f"[LaRS] Unpacking {hits[0]} -> {local_root}", flush=True)
            subprocess.run(["unzip", "-q", "-o", hits[0], "-d", local_root], check=True)
    return local_root


def _find_subdir(root, rel_patterns):
    for pat in rel_patterns:
        hits = glob.glob(os.path.join(root, pat), recursive=True)
        for h in hits:
            if os.path.isdir(h):
                return h
    return None


LARS_CAT_TO_6CLS = {
    3: 0,   # Water
    5: 1,   # Sky
    1: 2,   # Static Obstacle
    11: 3,  # Boat / Ship
    14: 4,  # Buoy
    17: 4,  # Float
    19: 4,  # Other
    12: 5,  # Row boats (Small Watercraft)
    13: 5,  # Paddle board
    15: 5,  # Swimmer
    16: 5,  # Animal
}


def build_lars_6cls_cache(lars_root: str, split: str, target_size=(512, 384)):
    """Build fast NVMe cache {split}/images_512x384 and {split}/masks_6cls_512x384 from panoptic_annotations.json."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    tw, th = target_size
    img_out = os.path.join(lars_root, split, f"images_{tw}x{th}")
    msk_out = os.path.join(lars_root, split, f"masks_6cls_{tw}x{th}")
    ann_json = os.path.join(lars_root, split, "panoptic_annotations.json")
    img_src = os.path.join(lars_root, split, "images")
    pan_src = os.path.join(lars_root, split, "panoptic_masks")

    if os.path.isdir(img_out) and os.path.isdir(msk_out) and len(os.listdir(msk_out)) >= 150:
        return img_out, msk_out

    os.makedirs(img_out, exist_ok=True)
    os.makedirs(msk_out, exist_ok=True)
    with open(ann_json, "r", encoding="utf-8") as f:
        jd = json.load(f)

    def _proc(ann):
        fname = ann["file_name"]
        stem = os.path.splitext(fname)[0]
        ip = os.path.join(img_src, f"{stem}.jpg")
        if not os.path.isfile(ip):
            ip = os.path.join(img_src, f"{stem}.png")
        pp = os.path.join(pan_src, fname)
        if not (os.path.isfile(ip) and os.path.isfile(pp)):
            return
        img = Image.open(ip).convert("RGB").resize((tw, th), Image.BILINEAR)
        img.save(os.path.join(img_out, f"{stem}.jpg"), quality=95)

        pan = np.asarray(Image.open(pp).convert("RGB").resize((tw, th), Image.NEAREST), dtype=np.int64)
        seg_ids = pan[:, :, 0] + pan[:, :, 1] * 256 + pan[:, :, 2] * 65536
        out = np.full((th, tw), 255, dtype=np.uint8)
        for seg in ann["segments_info"]:
            cid = LARS_CAT_TO_6CLS.get(int(seg["category_id"]), 255)
            if cid != 255:
                out[seg_ids == int(seg["id"])] = cid
        Image.fromarray(out).save(os.path.join(msk_out, f"{stem}.png"))

    print(f"[LaRS] Building {tw}x{th} 6-class cache for split={split} ({len(jd['annotations'])} images)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_proc, jd["annotations"]))
    print(f"[LaRS] Cache ready: {len(os.listdir(msk_out))} masks in {msk_out}", flush=True)
    return img_out, msk_out


class LaRS6ClassDataset(Dataset):
    """LaRS v1.0.0 dataset returning RGB, exact 6-class mask, binary FG obstacle mask, and small-target mask."""

    def __init__(self, lars_root, split="train", img_size=(512, 384), augment=False, max_samples=None):
        self.img_size = img_size
        self.augment = augment
        img_dir, msk_dir = build_lars_6cls_cache(lars_root, split, target_size=img_size)

        self.samples = []
        for ip in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
            stem = os.path.splitext(os.path.basename(ip))[0]
            mp = os.path.join(msk_dir, f"{stem}.png")
            if os.path.isfile(mp):
                self.samples.append((ip, mp, stem))

        if max_samples is not None and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]
        assert len(self.samples) > 0, f"No valid LaRS samples found for split={split} in {lars_root}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ip, mp, stem = self.samples[idx]
        tw, th = self.img_size
        img = np.asarray(Image.open(ip).convert("RGB"), dtype=np.uint8)
        mask6 = np.asarray(Image.open(mp), dtype=np.uint8)

        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                mask6 = np.ascontiguousarray(mask6[:, ::-1])
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12, 15)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Foreground obstacle mask: classes {2:StaticObs, 3:Boat, 4:Buoy/Other, 5:SmallDyn}
        valid = (mask6 != 255).astype(np.uint8)
        fg = np.isin(mask6, [2, 3, 4, 5]).astype(np.uint8)
        # Small/dynamic target mask: Buoy/Other (4) + SmallDyn (5) + small connected obstacle components (<= 1% area)
        small_fg = np.isin(mask6, [4, 5]).astype(np.uint8)
        if fg.sum() > 0:
            n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            max_small = int(tw * th * 0.01)
            for cid in range(1, n_cc):
                if 4 <= stats[cid, cv2.CC_STAT_AREA] <= max_small:
                    small_fg[cc_labels == cid] = 1

        radar5 = np.zeros((5, th, tw), dtype=np.float32)
        return {
            "image": normalize_rgb(img),
            "radar5": torch.from_numpy(radar5),
            "mask": torch.from_numpy(mask6).long(),
            "fg": torch.from_numpy(fg).float(),
            "small_fg": torch.from_numpy(small_fg).float(),
            "valid": torch.from_numpy(valid).float(),
            "weak_echo": torch.from_numpy(small_fg).float(),
            "stem": stem,
        }


def ensure_waterscenes_unpacked(
    local_root="/content/data/waterscenes_samples",
    drive_raw_root="/content/drive/MyDrive/seg_benchmark/datasets_raw",
):
    """Find or unpack WaterScenes into /content/data/waterscenes_samples."""
    for c in [
        os.path.join(local_root, "WaterScenes_Samples"),
        local_root,
        "/content/data/waterscenes",
    ]:
        if os.path.isdir(os.path.join(c, "image")) and os.path.isdir(os.path.join(c, "radar")):
            return c

    os.makedirs(local_root, exist_ok=True)
    zips = sorted(glob.glob(os.path.join(drive_raw_root, "**", "*water*scene*.zip"), recursive=True))
    if not zips:
        zips = sorted(glob.glob(os.path.join(drive_raw_root, "**", "*WaterScenes*.zip"), recursive=True))
    for zp in zips:
        print(f"[WaterScenes] Unpacking {zp} -> {local_root}", flush=True)
        subprocess.run(["unzip", "-q", "-o", zp, "-d", local_root], check=True)

    for c in [
        os.path.join(local_root, "WaterScenes_Samples"),
        local_root,
    ]:
        if os.path.isdir(os.path.join(c, "image")):
            return c
    hits = glob.glob(os.path.join(local_root, "**", "image"), recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    return local_root


def build_patent_radar5_map(csv_path, orig_h, orig_w, target_size=(512, 384), radius=4):
    """
    Build patent S1 structured 5-channel physical prior M_geo = [h, v, power, V_valid, P_conf]:
      - ch0: normalized comp_height
      - ch1: normalized comp_velocity (self-motion compensated radial velocity)
      - ch2: normalized power (RCS proxy)
      - ch3: V_valid (binary coverage mask distinguishing radar return from uncovered region)
      - ch4: P_conf (prior confidence decaying with range/row and weak power, 0 where V_valid==0)
    """
    tw, th = target_size
    rmap = np.zeros((5, th, tw), dtype=np.float32)
    if not os.path.isfile(csv_path):
        return rmap
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return rmap

    sx = tw / float(orig_w)
    sy = th / float(orig_h)
    u = np.clip((df["u"].values * sx).astype(np.int32), 0, tw - 1)
    v = np.clip((df["v"].values * sy).astype(np.int32), 0, th - 1)
    ch0 = np.clip((df["comp_height"].values + 5.0) / 20.0, 0.0, 1.0)
    ch1 = np.clip((df["comp_velocity"].values + 10.0) / 20.0, 0.0, 1.0)
    ch2 = np.clip(df["power"].values / 40.0, 0.0, 1.0)
    # Range/row confidence proxy: upper rows (smaller v) are farther slant range -> lower confidence
    row_conf = np.clip(0.35 + 0.65 * (v / float(max(th - 1, 1))), 0.2, 1.0)
    conf = np.clip(row_conf * (0.4 + 0.6 * ch2), 0.1, 1.0)

    for ui, vi, a, b, c, cf in zip(u, v, ch0, ch1, ch2, conf):
        pt = (int(ui), int(vi))
        cv2.circle(rmap[0], pt, radius, float(a), -1)
        cv2.circle(rmap[1], pt, radius, float(b), -1)
        cv2.circle(rmap[2], pt, radius, float(c), -1)
        cv2.circle(rmap[3], pt, radius, 1.0, -1)
        cv2.circle(rmap[4], pt, radius, float(cf), -1)
    return rmap


def load_waterscenes_obstacle_mask(sem_path, free_path, target_size=(512, 384)):
    sem = cv2.imread(sem_path, cv2.IMREAD_COLOR)
    sem = cv2.resize(sem, target_size, interpolation=cv2.INTER_NEAREST)
    any_fg = sem.sum(axis=2) > 0
    if free_path and os.path.isfile(free_path):
        fs = cv2.imread(free_path, cv2.IMREAD_GRAYSCALE)
        fs = cv2.resize(fs, target_size, interpolation=cv2.INTER_NEAREST)
        obs = (any_fg & (fs == 0)).astype(np.uint8)
        if obs.sum() > 0:
            return obs
    return any_fg.astype(np.uint8)


class WaterScenesM1Dataset(Dataset):
    """WaterScenes RGB + 5-ch structured 4D radar prior dataset for Stage B ablation."""

    def __init__(self, ws_root, split="train", val_ratio=0.2, img_size=(512, 384), augment=False, max_samples=None):
        self.img_size = img_size
        self.augment = augment

        img_dir = os.path.join(ws_root, "image")
        rad_dir = os.path.join(ws_root, "radar")
        sem_dir = os.path.join(ws_root, "semantic", "SegmentationClass")
        fs_dir = os.path.join(ws_root, "free_space")

        triples = []
        for ip in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
            stem = os.path.splitext(os.path.basename(ip))[0]
            rp = os.path.join(rad_dir, f"{stem}.csv")
            sp = os.path.join(sem_dir, f"{stem}.png")
            fp = os.path.join(fs_dir, f"{stem}.png")
            if os.path.isfile(rp) and os.path.isfile(sp):
                triples.append((ip, rp, sp, fp if os.path.isfile(fp) else "", stem))

        assert len(triples) >= 10, f"Not enough WaterScenes triples under {ws_root} (found {len(triples)})"
        # Deterministic 80/20 split (seeded order preserving temporal block separation)
        split_idx = max(1, int(len(triples) * (1.0 - val_ratio)))
        if split == "train":
            self.samples = triples[:split_idx]
        else:
            self.samples = triples[split_idx:]

        if max_samples is not None and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ip, rp, sp, fp, stem = self.samples[idx]
        tw, th = self.img_size
        raw_bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
        orig_h, orig_w = raw_bgr.shape[:2]
        img = cv2.cvtColor(cv2.resize(raw_bgr, (tw, th), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        radar5 = build_patent_radar5_map(rp, orig_h, orig_w, target_size=(tw, th))
        obs = load_waterscenes_obstacle_mask(sp, fp, target_size=(tw, th))

        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                radar5 = np.ascontiguousarray(radar5[:, :, ::-1])
                obs = np.ascontiguousarray(obs[:, ::-1])

        valid = np.ones((th, tw), dtype=np.uint8)
        # Small targets: obstacle connected components <= 1% image area
        small_fg = np.zeros_like(obs)
        if obs.sum() > 0:
            n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(obs, connectivity=8)
            max_small = int(tw * th * 0.01)
            for cid in range(1, n_cc):
                if 4 <= stats[cid, cv2.CC_STAT_AREA] <= max_small:
                    small_fg[cc_labels == cid] = 1
        if small_fg.sum() == 0:
            small_fg = obs.copy()

        # Weak-echo targets: ground-truth obstacle pixels with ZERO radar coverage (V_valid == 0)
        weak_echo = ((obs > 0) & (radar5[3] < 0.5)).astype(np.uint8)

        return {
            "image": normalize_rgb(img),
            "radar5": torch.from_numpy(radar5).float(),
            "mask": torch.from_numpy(obs).long(),  # 0=bg, 1=obstacle
            "fg": torch.from_numpy(obs).float(),
            "small_fg": torch.from_numpy(small_fg).float(),
            "valid": torch.from_numpy(valid).float(),
            "weak_echo": torch.from_numpy(weak_echo).float(),
            "stem": stem,
        }
