# monai_tester.py
# pip install monai nibabel numpy matplotlib torch torchvision --extra-index-url https://download.pytorch.org/whl/cu121

import os, glob, random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, EnsureTyped, MapTransform
)
from monai.data import Dataset

# -----------------------
# CONFIG
# -----------------------
ROOT = "/cluster/projects/vc/data/mic/open/Prostate/prostate158"  # <- CHANGE THIS
VOX_SPACING = (1.0, 1.0, 1.0)   # target voxel spacing (mm)
PREFERRED_BG_ORDER = ["bilinear", "t2w", "t2", "adc", "dwi"]  # what to try first for background

# -----------------------
# DATA DISCOVERY
# -----------------------
def stem_from_path(p: str) -> str:
    # turns ".../bilinear_tumor_reader1.nii.gz" -> "bilinear_tumor_reader1"
    name = Path(p).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return Path(p).stem

def case_to_dict(case_dir: str):
    """Make a dict of {key: path_to_nii} for ALL .nii.gz files in a case folder."""
    dd = {}
    for p in glob.glob(os.path.join(case_dir, "*.nii.gz")):
        key = stem_from_path(p)
        dd[key] = p
    return dd

def build_split(root, split="train"):
    split_dir = os.path.join(root, split)
    case_dirs = sorted([p for p in glob.glob(os.path.join(split_dir, "*")) if os.path.isdir(p)])
    dicts = []
    for cd in case_dirs:
        d = case_to_dict(cd)
        # keep only if at least one image-like key exists
        if len(d) > 0:
            dicts.append(d)
        else:
            print(f"[skip] no NIfTI files found in: {cd}")
    return dicts

train_dicts = build_split(ROOT, "train")
test_dicts  = build_split(ROOT, "test")

print(f"Train cases: {len(train_dicts)} | Test cases: {len(test_dicts)}")

# Build the union of keys across all cases so LoadImaged can handle every possible file name
ALL_KEYS = sorted({k for d in (train_dicts + test_dicts) for k in d.keys()})

def is_label_key(k: str) -> bool:
    kl = k.lower()
    # Heuristics: anything that looks like a segmentation/annotation
    return any(s in kl for s in ["tumor", "anatom", "mask", "seg", "reader"])

LBL_KEYS = [k for k in ALL_KEYS if is_label_key(k)]
IMG_KEYS = [k for k in ALL_KEYS if k not in LBL_KEYS]

print(f"Discovered image keys  (sample): {IMG_KEYS[:8]}")
print(f"Discovered label keys  (sample): {LBL_KEYS[:8]}")

# -----------------------
# TRANSFORMS
# -----------------------
class ChooseBackgroundd(MapTransform):
    """
    Put the first available image from PREFERRED_BG_ORDER (or any image key) into data['bg'].
    Must run AFTER LoadImaged and BEFORE EnsureChannelFirstd/Orientationd/Spacingd.
    """
    def __init__(self, preferred_order, fallback_img_keys):
        super().__init__(keys=None)
        self.preferred = preferred_order
        self.fallback = fallback_img_keys

    def __call__(self, data):
        d = dict(data)
        # try preferred names first
        for k in self.preferred:
            if k in d:
                d["bg"] = d[k]
                return d
        # else any image key present in this sample
        for k in self.fallback:
            if k in d:
                d["bg"] = d[k]
                return d
        # if truly nothing, leave as-is (CropForegroundd will skip if source not found)
        return d

val_transforms = Compose([
    LoadImaged(keys=ALL_KEYS, allow_missing_keys=True),
    ChooseBackgroundd(PREFERRED_BG_ORDER, IMG_KEYS),

    EnsureChannelFirstd(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),  # -> (C,Z,Y,X)
    Orientationd(keys=ALL_KEYS + ["bg"], axcodes="RAS", allow_missing_keys=True),

    # Resample images vs labels differently
    Spacingd(keys=IMG_KEYS + ["bg"], pixdim=VOX_SPACING, mode="bilinear", allow_missing_keys=True),
    Spacingd(keys=LBL_KEYS,           pixdim=VOX_SPACING, mode="nearest",  allow_missing_keys=True),

    CropForegroundd(keys=ALL_KEYS + ["bg"], source_key="bg", allow_missing_keys=True),

    # Basic intensity scaling for common prostate MR keys (skip if missing)
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if k.lower() in {"bilinear","t2","t2w"}],
                         a_min=0, a_max=2000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "adc" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "dwi" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),

    EnsureTyped(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),
])

# -----------------------
# DATASETS
# -----------------------
train_ds = Dataset(train_dicts, transform=val_transforms)
test_ds  = Dataset(test_dicts,  transform=val_transforms)

# -----------------------
# UTILITIES
# -----------------------
def build_consensus(masks: list[torch.Tensor] | list):
    """Majority vote over list of (1,Z,Y,X) uint8 tensors."""
    masks = [m for m in masks if m is not None]
    if not masks:
        return None
    bin_masks = [(m > 0).to(torch.uint8) for m in masks]
    stacked = torch.stack(bin_masks, dim=0)  # (R,1,Z,Y,X)
    votes = stacked.sum(dim=0)
    return (votes >= (len(bin_masks) // 2 + 1)).to(torch.uint8)

def choose_slice(img3d, lbl3d=None):
    zdim = img3d.shape[-3]
    if lbl3d is None:
        return zdim // 2
    flat = lbl3d.reshape(1, zdim, -1).sum(-1)
    return int(flat.argmax().item()) if flat.max() > 0 else zdim // 2

def overlay(img2d, masks2d, titlestr=None):
    plt.figure(figsize=(6,6))
    plt.imshow(img2d, cmap="gray")
    for m in masks2d:
        if m is not None and np.max(m) > 0:
            plt.imshow(np.ma.masked_where(m == 0, m), alpha=0.35)
    plt.axis("off")
    if titlestr:
        plt.title(titlestr)
    plt.show()

def find_bg_key(sample, requested=None):
    if requested and requested in sample:
        return requested
    # preference list
    for k in PREFERRED_BG_ORDER:
        if k in sample:
            return k
    # any image key in this sample
    for k in IMG_KEYS:
        if k in sample:
            return k
    # fallback to 'bg' if present
    return "bg" if "bg" in sample else None

def visualize_case(sample, which_img=None, label_group="tumor", use_consensus=True):
    """
    which_img: e.g., "t2w", "bilinear", "adc", "dwi" (or None to auto-pick)
    label_group: "tumor" or "anatomy"
    use_consensus: majority vote across readers if multiple exist
    """
    bg_key = find_bg_key(sample, requested=which_img)
    if bg_key is None or bg_key not in sample:
        print("No image found in sample; keys:", list(sample.keys()))
        return
    img = sample[bg_key][0]  # (Z,Y,X)
    # collect group masks
    group_mask_keys = [k for k in sample.keys() if is_label_key(k) and label_group in k.lower()]
    masks = []
    for k in group_mask_keys:
        arr = sample[k][0]  # (Z,Y,X)
        masks.append((arr > 0).to(torch.uint8).unsqueeze(0))  # (1,Z,Y,X)

    # consensus or individual overlays
    masks2d = []
    if use_consensus and masks:
        cons = build_consensus(masks)  # (1,Z,Y,X)
        z = choose_slice(img, cons[0])
        img2d = img[z].detach().cpu().numpy()
        masks2d.append(cons[0, z].detach().cpu().numpy())
    else:
        # pick slice based on first mask if available
        ref = masks[0][0] if masks else None
        z = choose_slice(img, ref)
        img2d = img[z].detach().cpu().numpy()
        for m in masks:
            masks2d.append(m[0, z].detach().cpu().numpy())

    title = f"{bg_key.upper()} | {label_group} | z={z}" + (" | consensus" if use_consensus else "")
    overlay(img2d, masks2d, titlestr=title)

# -----------------------
# QUICK VISUAL CHECK
# -----------------------
for case_idx in random.sample(range(len(train_ds)), k=min(3, len(train_ds))):
    s = train_ds[case_idx]
    print("Loaded keys for case:", list(s.keys()))
    visualize_case(s, which_img=None, label_group="tumor", use_consensus=True)


def export_case_images(
    case_idx: int,
    ds=train_ds,
    which_img="bilinear",      # "bilinear", "adc", "dwi", or None to auto-pick
    label_group="tumor",       # "tumor" or "anatomy"
    use_consensus=True,        # majority vote across readers if multiple
    out_dir="figs"
):
    os.makedirs(out_dir, exist_ok=True)
    sample = ds[case_idx]

    # Reuse helper from earlier
    bg_key = find_bg_key(sample, requested=which_img)
    if bg_key is None or bg_key not in sample:
        print("No background image found for this sample. Keys:", list(sample.keys()))
        return

    img = sample[bg_key][0]  # (Z,Y,X) tensor

    # gather masks for the chosen label group
    group_mask_keys = [k for k in sample.keys() if k in LBL_KEYS and label_group in k.lower()]
    masks = [(sample[k][0] > 0).to(torch.uint8).unsqueeze(0) for k in group_mask_keys]  # (1,Z,Y,X) each

    # consensus or union
    mask3d = None
    if masks:
        if use_consensus:
            cons = build_consensus(masks)         # (1,Z,Y,X)
            mask3d = cons[0]                      # (Z,Y,X)
        else:
            mask3d = torch.stack([m[0] for m in masks], 0).amax(0)  # union (Z,Y,X)

    # choose slice
    z = choose_slice(img, mask3d if mask3d is not None else None)
    img2d = img[z].detach().cpu().numpy()

    # ---- FIG 1: overlay single slice ----
    plt.figure(figsize=(6,6))
    plt.imshow(img2d, cmap="gray")
    if mask3d is not None and mask3d[z].max() > 0:
        m2d = mask3d[z].detach().cpu().numpy()
        plt.imshow(np.ma.masked_where(m2d == 0, m2d), alpha=0.35)
    plt.axis("off")
    plt.title(f"{bg_key} | {label_group} | z={z}" + (" | consensus" if use_consensus else ""))
    out1 = os.path.join(out_dir, f"overlay_case{case_idx}_{bg_key}_{label_group}_z{z}.png")
    plt.savefig(out1, bbox_inches="tight", dpi=160)
    plt.close()

    # ---- FIG 2: 3-slice montage (z-4, z, z+4) ----
    zdim = img.shape[0]
    zs = [max(0, min(z+dz, zdim-1)) for dz in (-4, 0, 4)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, zi in zip(axes, zs):
        ax.imshow(img[zi].detach().cpu().numpy(), cmap="gray")
        if mask3d is not None and mask3d[zi].max() > 0:
            m2 = mask3d[zi].detach().cpu().numpy()
            ax.imshow(np.ma.masked_where(m2 == 0, m2), alpha=0.35)
        ax.set_title(f"z={zi}")
        ax.axis("off")
    out2 = os.path.join(out_dir, f"montage_case{case_idx}_{bg_key}_{label_group}.png")
    plt.savefig(out2, bbox_inches="tight", dpi=160)
    plt.close(fig)

    # ---- FIG 3: intensity histogram (“graph”) ----
    fig = plt.figure(figsize=(6,4))
    vox = img.detach().cpu().numpy().ravel()
    plt.hist(vox, bins=256, alpha=0.6, label="all voxels")
    if mask3d is not None and mask3d.max() > 0:
        tumor_vox = img[mask3d > 0].detach().cpu().numpy().ravel()
        plt.hist(tumor_vox, bins=256, alpha=0.6, label=label_group)
        plt.legend()
    plt.xlabel("intensity"); plt.ylabel("count"); plt.title(f"{bg_key} intensity histogram")
    out3 = os.path.join(out_dir, f"hist_case{case_idx}_{bg_key}.png")
    plt.savefig(out3, bbox_inches="tight", dpi=160)
    plt.close(fig)

    print("Saved:\n ", out1, "\n ", out2, "\n ", out3)

export_case_images(0, ds=train_ds, which_img="bilinear", label_group="tumor", use_consensus=True)


from monai.transforms import (
    RandCropByPosNegLabeld, RandFlipd, RandRotate90d,
    RandShiftIntensityd, RandGaussianNoised, AsDiscreted
)
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.data import DataLoader, CacheDataset


# Choose which image channels to use (fixed order for the network)
SELECTED_IMG_KEYS = [k for k in ["bilinear", "adc", "dwi"] if k in IMG_KEYS] or IMG_KEYS[:1]
print("Training with channels:", SELECTED_IMG_KEYS)

# All label keys that belong to the desired group
def label_keys_for(group="tumor"):
    return [k for k in LBL_KEYS if group in k.lower()]

class BuildSupervisedd(MapTransform):
    """
    Create 'image' by stacking the chosen modalities (fixed order).
    Create 'label' by consensus across all label keys matching label_group.
    Missing image channels are zero-padded to keep a constant #channels.
    """
    def __init__(self, img_keys, label_group="tumor"):
        super().__init__(keys=None)
        self.img_keys = list(img_keys)
        self.label_group = label_group

    def __call__(self, data):
        d = dict(data)
        # image channels (each expected as (1,Z,Y,X) after EnsureChannelFirstd)
        chans = []
        shape_ref = None
        for k in self.img_keys:
            if k in d:
                t = d[k]  # (1,Z,Y,X)
                chans.append(t)
                shape_ref = t.shape
            else:
                # lazily set shape_ref from any available key
                if shape_ref is None:
                    for kk in d.keys():
                        if isinstance(d[kk], torch.Tensor) and d[kk].ndim == 4:
                            shape_ref = d[kk].shape
                            break
                # zero channel if missing
                if shape_ref is None:
                    raise RuntimeError("Cannot infer shape for zero-filled channel.")
                chans.append(torch.zeros(shape_ref, dtype=torch.float32))

        d["image"] = torch.cat(chans, dim=0)  # (C,Z,Y,X)

        # build label consensus across all *tumor* (or *anatomy*) keys
        keys = [k for k in label_keys_for(self.label_group) if k in d]
        masks = []
        for k in keys:
            # ensure tensor and single channel (1,Z,Y,X)
            t = d[k]
            if t.dtype != torch.uint8:
                t = (t > 0).to(torch.uint8)
            if t.ndim == 3:
                t = t.unsqueeze(0)
            masks.append(t)

        if masks:
            cons = build_consensus(masks)  # (1,Z,Y,X), uint8 {0,1}
            d["label"] = cons.to(torch.float32)  # loss expects float
        else:
            # no label available -> mark unusable for supervised crop
            d["label"] = torch.zeros_like(d["image"][:1])  # (1,Z,Y,X)

        return d


# Patch size for 3D training (adjust to your GPU memory)
ROI_SIZE = (96, 96, 96)
BATCH_SIZE = 2
NUM_WORKERS = 4

# Only keep cases that have at least one label of the chosen group
label_group = "tumor"
def has_group_label(d):
    return any(k in d for k in label_keys_for(label_group))

train_sup = [d for d in train_dicts if has_group_label(d)]
val_sup   = [d for d in test_dicts  if has_group_label(d)]
print(f"Supervised: train {len(train_sup)} | val {len(val_sup)}")

train_transforms_full = Compose([
    # reuse your preprocessing pipeline
    LoadImaged(keys=ALL_KEYS, allow_missing_keys=True),
    ChooseBackgroundd(PREFERRED_BG_ORDER, IMG_KEYS),
    EnsureChannelFirstd(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),
    Orientationd(keys=ALL_KEYS + ["bg"], axcodes="RAS", allow_missing_keys=True),
    Spacingd(keys=IMG_KEYS + ["bg"], pixdim=VOX_SPACING, mode="bilinear", allow_missing_keys=True),
    Spacingd(keys=LBL_KEYS,           pixdim=VOX_SPACING, mode="nearest",  allow_missing_keys=True),
    CropForegroundd(keys=ALL_KEYS + ["bg"], source_key="bg", allow_missing_keys=True),
    # intensity
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if k.lower() in {"bilinear","t2","t2w"}],
                         a_min=0, a_max=2000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "adc" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "dwi" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    EnsureTyped(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),

    # build supervised tensors
    BuildSupervisedd(img_keys=SELECTED_IMG_KEYS, label_group=label_group),

    # sample class-balanced patches for training
    RandCropByPosNegLabeld(
        keys=["image", "label"], label_key="label",
        spatial_size=ROI_SIZE, pos=1, neg=1, num_samples=2, image_key="image"
    ),

    # simple spatial + intensity aug
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
    RandRotate90d(keys=["image", "label"], prob=0.2, max_k=3),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.01),

    EnsureTyped(keys=["image", "label"]),
])

val_transforms_full = Compose([
    LoadImaged(keys=ALL_KEYS, allow_missing_keys=True),
    ChooseBackgroundd(PREFERRED_BG_ORDER, IMG_KEYS),
    EnsureChannelFirstd(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),
    Orientationd(keys=ALL_KEYS + ["bg"], axcodes="RAS", allow_missing_keys=True),
    Spacingd(keys=IMG_KEYS + ["bg"], pixdim=VOX_SPACING, mode="bilinear", allow_missing_keys=True),
    Spacingd(keys=LBL_KEYS,           pixdim=VOX_SPACING, mode="nearest",  allow_missing_keys=True),
    CropForegroundd(keys=ALL_KEYS + ["bg"], source_key="bg", allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if k.lower() in {"bilinear","t2","t2w"}],
                         a_min=0, a_max=2000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "adc" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    ScaleIntensityRanged(keys=[k for k in IMG_KEYS if "dwi" in k.lower()],
                         a_min=0, a_max=3000, b_min=0.0, b_max=1.0, clip=True, allow_missing_keys=True),
    EnsureTyped(keys=ALL_KEYS + ["bg"], allow_missing_keys=True),

    BuildSupervisedd(img_keys=SELECTED_IMG_KEYS, label_group=label_group),
    EnsureTyped(keys=["image", "label"]),
])

# cache for speed (change CacheDataset to Dataset if RAM is tight)
train_ds_sup = CacheDataset(data=train_sup, transform=train_transforms_full, cache_rate=0.5, num_workers=NUM_WORKERS)
val_ds_sup   = CacheDataset(data=val_sup,   transform=val_transforms_full,   cache_rate=0.5, num_workers=NUM_WORKERS)

train_loader = DataLoader(train_ds_sup, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds_sup,   batch_size=1,         shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
in_channels = len(SELECTED_IMG_KEYS)

model = UNet(
    spatial_dims=3,
    in_channels=in_channels,
    out_channels=1,          # binary segmentation
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
).to(device)

loss_fn = DiceCELoss(sigmoid=True, to_onehot_y=False, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
dice_metric = DiceMetric(include_background=False, reduction="mean")

max_epochs = 100
val_every = 2
best_dice = -1
ckpt_path = "best_unet.pt"

post_pred = AsDiscreted(sigmoid=True, threshold=0.5)
post_label = AsDiscreted(threshold=0.5)

for epoch in range(1, max_epochs + 1):
    model.train()
    epoch_loss = 0.0
    for batch in train_loader:
        images = batch["image"].to(device)        # (B,C,Z,Y,X)
        labels = batch["label"].to(device)        # (B,1,Z,Y,X)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)                    # (B,1,Z,Y,X)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    epoch_loss /= max(1, len(train_loader))
    print(f"[{epoch:03d}/{max_epochs}] train loss: {epoch_loss:.4f}")

    # ---- validation ----
    if epoch % val_every == 0:
        model.eval()
        dice_metric.reset()
        with torch.no_grad():
            for vbatch in val_loader:
                vimg = vbatch["image"].to(device)
                vlab = vbatch["label"].to(device)

                # sliding-window to fit big volumes on GPU
                vout = sliding_window_inference(
                    vimg, ROI_SIZE, sw_batch_size=2, predictor=model
                )

                vout = post_pred(vout)
                vlab = post_label(vlab)
                dice_metric(y_pred=vout, y=vlab)

        mean_dice = dice_metric.aggregate().item()
        print(f"         val dice: {mean_dice:.4f}")
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "best_dice": best_dice, "in_channels": in_channels,
                        "channels": SELECTED_IMG_KEYS, "roi": ROI_SIZE}, ckpt_path)
            print(f"         ✅ new best dice={best_dice:.4f} | saved -> {ckpt_path}")


def predict_and_show(case_idx=0, which_img=None):
    sample = val_ds_sup[case_idx]
    model.eval()
    with torch.no_grad():
        img = sample["image"].unsqueeze(0).to(device)  # (1,C,Z,Y,X)
        pred = sliding_window_inference(img, ROI_SIZE, sw_batch_size=2, predictor=model)
        pred = (torch.sigmoid(pred) > 0.5).float()[0,0].cpu().numpy()  # (Z,Y,X)
        bg_key = which_img or (SELECTED_IMG_KEYS[0] if SELECTED_IMG_KEYS else "bg")
        # Reuse your visualize util on a single slice
        from math import floor
        z = choose_slice(sample["image"][0], torch.from_numpy(pred).unsqueeze(0))  # picks a good slice
        img2d = sample["image"][0, z].cpu().numpy()
        overlay(img2d, [pred[z]], titlestr=f"Prediction on {bg_key} | z={z}")

# Example:
predict_and_show(0)
