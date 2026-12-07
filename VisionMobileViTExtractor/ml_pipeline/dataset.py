"""
Dataset utilities for training the TensorFlow MobileViT document classifier.

Supports two modes:
  1. Custom directory dataset (--data-dir) structured as:
       dataset_dir/
         invoice/*.png|jpg
         receipt/*.png|jpg
         ...
  2. Built-in procedural document layout generator (--synthetic) that synthesizes
     distinct document page visuals across 6 document types so the TensorFlow
     MobileViT model can be trained, validated, and exported to .mlmodel out of the box.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_DOCUMENT_CLASSES: List[str] = [
    "invoice",
    "receipt",
    "contract",
    "form",
    "id_document",
    "report",
]


def _draw_text_lines(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    num_lines: int,
    line_height: int,
    gap: int,
    rng: np.random.Generator,
    color: Tuple[int, int, int] = (45, 48, 55),
) -> int:
    y = y0
    for i in range(num_lines):
        width_frac = rng.uniform(0.55, 0.98) if i == num_lines - 1 else rng.uniform(0.82, 1.0)
        end_x = int(x0 + (x1 - x0) * width_frac)
        draw.rectangle([x0, y, end_x, y + line_height], fill=color)
        y += line_height + gap
    return y


def _render_invoice(rng: np.random.Generator, size: int) -> Image.Image:
    bg = int(rng.integers(244, 255))
    img = Image.new("RGB", (size, size), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    accent = (int(rng.integers(20, 65)), int(rng.integers(60, 130)), int(rng.integers(150, 225)))
    # Top brand banner + right-aligned invoice metadata block
    draw.rectangle([16, 16, 115, 42], fill=accent)
    _draw_text_lines(draw, 155, 18, 240, num_lines=3, line_height=4, gap=4, rng=rng)

    # Bill-to block
    _draw_text_lines(draw, 16, 56, 120, num_lines=3, line_height=4, gap=4, rng=rng, color=(70, 70, 75))

    # Line-item table header + rows
    draw.rectangle([16, 94, 240, 108], fill=accent)
    y = 114
    num_rows = int(rng.integers(4, 7))
    for r in range(num_rows):
        if r % 2 == 1:
            draw.rectangle([16, y - 2, 240, y + 10], fill=(234, 238, 246))
        draw.rectangle([20, y + 2, 128, y + 6], fill=(60, 62, 68))
        draw.rectangle([144, y + 2, 175, y + 6], fill=(80, 82, 88))
        draw.rectangle([194, y + 2, 236, y + 6], fill=(40, 42, 48))
        y += 14

    # Bottom-right totals box
    tot_y = min(max(y + 8, 186), 205)
    draw.line([(135, tot_y), (240, tot_y)], fill=accent, width=2)
    draw.rectangle([138, tot_y + 8, 240, tot_y + 24], fill=(228, 235, 248), outline=accent)
    draw.rectangle([145, tot_y + 13, 185, tot_y + 18], fill=(30, 35, 45))
    draw.rectangle([202, tot_y + 13, 234, tot_y + 18], fill=accent)
    return img


def _render_receipt(rng: np.random.Generator, size: int) -> Image.Image:
    # Dark/neutral background surface around a narrow thermal paper slip
    desk = int(rng.integers(145, 210))
    img = Image.new("RGB", (size, size), (desk, desk - 4, desk - 8))
    draw = ImageDraw.Draw(img)

    margin_x = int(rng.integers(48, 66))
    paper = int(rng.integers(242, 254))
    draw.rectangle([margin_x, 10, size - margin_x, size - 10], fill=(paper, paper, paper - 3))

    cx = size // 2
    # Centered store header
    draw.rectangle([cx - 32, 20, cx + 32, 30], fill=(35, 35, 35))
    draw.rectangle([cx - 24, 35, cx + 24, 39], fill=(95, 95, 95))
    draw.line([(margin_x + 8, 47), (size - margin_x - 8, 47)], fill=(120, 120, 120), width=1)

    # Itemized rows (left description, right price)
    y = 55
    for _ in range(int(rng.integers(7, 11))):
        draw.rectangle([margin_x + 10, y, cx + 10, y + 4], fill=(55, 55, 55))
        draw.rectangle([size - margin_x - 32, y, size - margin_x - 10, y + 4], fill=(40, 40, 40))
        y += 11

    draw.line([(margin_x + 8, y + 4), (size - margin_x - 8, y + 4)], fill=(90, 90, 90), width=1)
    # Bold total row
    draw.rectangle([margin_x + 10, y + 10, margin_x + 48, y + 16], fill=(20, 20, 20))
    draw.rectangle([size - margin_x - 38, y + 10, size - margin_x - 10, y + 16], fill=(20, 20, 20))

    # Bottom barcode strip
    bc_y = size - 44
    x = margin_x + 16
    while x < size - margin_x - 16:
        bar_w = int(rng.integers(1, 4))
        draw.rectangle([x, bc_y, x + bar_w, bc_y + 22], fill=(25, 25, 25))
        x += bar_w + int(rng.integers(2, 5))
    return img


def _render_contract(rng: np.random.Generator, size: int) -> Image.Image:
    bg = int(rng.integers(246, 255))
    img = Image.new("RGB", (size, size), (bg, bg, bg - 2))
    draw = ImageDraw.Draw(img)

    # Formal centered title + double underline
    draw.rectangle([62, 18, 194, 26], fill=(25, 25, 30))
    draw.line([(24, 32), (232, 32)], fill=(40, 40, 45), width=2)
    draw.line([(24, 36), (232, 36)], fill=(120, 120, 125), width=1)

    # Dense numbered legal paragraphs
    y = 46
    for _ in range(3):
        draw.rectangle([24, y, 76, y + 5], fill=(35, 35, 40))
        y += 9
        y = _draw_text_lines(draw, 24, y, 232, num_lines=4, line_height=3, gap=4, rng=rng, color=(65, 65, 70))
        y += 7

    # Two-column signature block at bottom
    sig_y = 204
    draw.line([(24, sig_y + 18), (110, sig_y + 18)], fill=(30, 30, 35), width=2)
    draw.line([(146, sig_y + 18), (232, sig_y + 18)], fill=(30, 30, 35), width=2)
    # Cursive-like signature squiggle
    pts_left = [(32 + i * 7, sig_y + 12 + int(5 * math.sin(i * 1.1))) for i in range(9)]
    pts_right = [(154 + i * 7, sig_y + 12 + int(5 * math.cos(i * 1.0))) for i in range(9)]
    draw.line(pts_left, fill=(30, 55, 130), width=2)
    draw.line(pts_right, fill=(30, 55, 130), width=2)
    draw.rectangle([24, sig_y + 23, 86, sig_y + 27], fill=(90, 90, 95))
    draw.rectangle([146, sig_y + 23, 210, sig_y + 27], fill=(90, 90, 95))
    return img


def _render_form(rng: np.random.Generator, size: int) -> Image.Image:
    bg = int(rng.integers(244, 255))
    img = Image.new("RGB", (size, size), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    # Outer border & section header
    draw.rectangle([14, 14, size - 14, size - 14], outline=(70, 80, 95), width=2)
    draw.rectangle([14, 14, size - 14, 38], fill=(60, 75, 95))
    draw.rectangle([26, 23, 135, 30], fill=(240, 244, 250))

    # Grid of labeled input boxes
    y = 48
    for _ in range(4):
        draw.rectangle([24, y, 82, y + 4], fill=(65, 70, 80))
        draw.rectangle([24, y + 7, 120, y + 23], fill=(255, 255, 255), outline=(110, 120, 135), width=1)
        draw.rectangle([134, y, 195, y + 4], fill=(65, 70, 80))
        draw.rectangle([134, y + 7, 232, y + 23], fill=(255, 255, 255), outline=(110, 120, 135), width=1)
        # Filled text inside boxes
        draw.rectangle([29, y + 13, 86, y + 17], fill=(45, 50, 60))
        draw.rectangle([139, y + 13, 206, y + 17], fill=(45, 50, 60))
        y += 32

    # Checkboxes row
    cb_y = 186
    for idx in range(4):
        bx = 24 + idx * 52
        draw.rectangle([bx, cb_y, bx + 12, cb_y + 12], outline=(50, 60, 75), width=2)
        if idx % 2 == 0:
            draw.line([(bx + 2, cb_y + 6), (bx + 5, cb_y + 10), (bx + 10, cb_y + 2)], fill=(35, 115, 70), width=2)
        draw.rectangle([bx + 16, cb_y + 4, bx + 44, cb_y + 8], fill=(70, 75, 85))

    # Wide remarks box
    draw.rectangle([24, 210, 232, 234], outline=(110, 120, 135), width=1)
    draw.rectangle([30, 218, 178, 222], fill=(65, 70, 80))
    return img


def _render_id_document(rng: np.random.Generator, size: int) -> Image.Image:
    # Surface around landscape ID card
    bg = int(rng.integers(190, 235))
    img = Image.new("RGB", (size, size), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    # Rounded card rectangle centered vertically
    top, bottom = 46, 210
    left, right = 14, 242
    card_tint = (int(rng.integers(222, 242)), int(rng.integers(234, 248)), int(rng.integers(244, 255)))
    draw.rounded_rectangle([left, top, right, bottom], radius=14, fill=card_tint, outline=(65, 95, 130), width=2)

    # Top authority header stripe
    stripe = (int(rng.integers(20, 70)), int(rng.integers(85, 145)), int(rng.integers(140, 210)))
    draw.rectangle([left + 2, top + 12, right - 2, top + 34], fill=stripe)
    draw.rectangle([left + 16, top + 20, left + 128, top + 26], fill=(245, 248, 252))

    # Portrait photo frame on left
    px0, py0, px1, py1 = left + 14, top + 46, left + 76, top + 122
    draw.rectangle([px0, py0, px1, py1], fill=(185, 200, 215), outline=(70, 85, 105), width=2)
    # Silhouette head + shoulders inside portrait
    draw.ellipse([px0 + 18, py0 + 12, px1 - 18, py0 + 40], fill=(95, 105, 120))
    draw.pieslice([px0 + 6, py0 + 42, px1 - 6, py1 + 20], start=180, end=360, fill=(75, 85, 100))

    # Personal fields on right
    fy = top + 48
    for _ in range(5):
        draw.rectangle([left + 88, fy, left + 126, fy + 4], fill=(100, 115, 135))
        draw.rectangle([left + 132, fy, right - 18, fy + 5], fill=(35, 42, 52))
        fy += 14

    # Machine-Readable Zone (MRZ) lines at bottom of card
    draw.rectangle([left + 14, bottom - 26, right - 14, bottom - 21], fill=(30, 35, 45))
    draw.rectangle([left + 14, bottom - 16, right - 14, bottom - 11], fill=(30, 35, 45))
    return img


def _render_report(rng: np.random.Generator, size: int) -> Image.Image:
    bg = int(rng.integers(246, 255))
    img = Image.new("RGB", (size, size), (bg, bg, bg))
    draw = ImageDraw.Draw(img)

    # Left colored sidebar + large report title
    accent = (int(rng.integers(140, 210)), int(rng.integers(45, 95)), int(rng.integers(40, 85)))
    draw.rectangle([0, 0, 18, size], fill=accent)
    draw.rectangle([30, 18, 210, 32], fill=(28, 32, 38))
    draw.rectangle([30, 38, 145, 44], fill=accent)

    # Embedded bar chart box
    cx0, cy0, cx1, cy1 = 30, 58, 232, 132
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(238, 240, 244), outline=(170, 175, 185), width=1)
    bar_colors = [accent, (55, 115, 180), (65, 155, 110), (210, 145, 45), (125, 85, 165)]
    for i in range(5):
        bx0 = cx0 + 16 + i * 36
        bh = int(rng.integers(18, 56))
        draw.rectangle([bx0, cy1 - 8 - bh, bx0 + 22, cy1 - 8], fill=bar_colors[i])

    # Two-column body text below chart
    _draw_text_lines(draw, 30, 146, 124, num_lines=9, line_height=4, gap=5, rng=rng, color=(55, 58, 65))
    _draw_text_lines(draw, 138, 146, 232, num_lines=9, line_height=4, gap=5, rng=rng, color=(55, 58, 65))
    return img


RENDERERS = {
    "invoice": _render_invoice,
    "receipt": _render_receipt,
    "contract": _render_contract,
    "form": _render_form,
    "id_document": _render_id_document,
    "report": _render_report,
}


def _augment_document_image(img: Image.Image, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic camera/scan perturbations: slight rotation, blur, brightness & noise."""
    angle = float(rng.uniform(-4.5, 4.5))
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(235, 235, 235))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    contrast = float(rng.uniform(0.88, 1.12))
    brightness = float(rng.uniform(-0.06, 0.06))
    arr = (arr - 0.5) * contrast + 0.5 + brightness
    noise = rng.normal(0.0, 0.018, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0)


def generate_synthetic_dataset(
    samples_per_class: int = 80,
    image_size: int = 256,
    val_split: float = 0.2,
    seed: int = 42,
    save_sample_dir: Path | None = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str], np.ndarray, np.ndarray]:
    """
    Generate synthetic document images across DEFAULT_DOCUMENT_CLASSES.

    Returns:
        train_ds, val_ds, class_names, x_val, y_val
    """
    rng = np.random.default_rng(seed)
    class_names = list(DEFAULT_DOCUMENT_CLASSES)

    images = []
    labels = []

    if save_sample_dir is not None:
        save_sample_dir.mkdir(parents=True, exist_ok=True)

    for class_idx, cls_name in enumerate(class_names):
        renderer = RENDERERS[cls_name]
        for sample_i in range(samples_per_class):
            pil_img = renderer(rng, image_size)
            if save_sample_dir is not None and sample_i == 0:
                pil_img.save(save_sample_dir / f"sample_{cls_name}.png")
            images.append(_augment_document_image(pil_img, rng))
            labels.append(class_idx)

    x_all = np.stack(images, axis=0)
    y_all = np.array(labels, dtype=np.int32)

    perm = rng.permutation(len(x_all))
    x_all = x_all[perm]
    y_all = y_all[perm]

    val_count = max(len(class_names), int(len(x_all) * val_split))
    x_val, y_val = x_all[:val_count], y_all[:val_count]
    x_train, y_train = x_all[val_count:], y_all[val_count:]

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=len(x_train), seed=seed)
        .batch(16)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(16)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds, class_names, x_val, y_val


def load_directory_dataset(
    data_dir: Path,
    image_size: int = 256,
    batch_size: int = 16,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Load an ImageFolder-style dataset using TensorFlow's native image loader."""
    train_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
    )
    class_names = list(train_raw.class_names)

    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.03),
            tf.keras.layers.RandomContrast(0.1),
            tf.keras.layers.RandomZoom(0.05),
        ],
        name="data_augmentation",
    )

    train_ds = train_raw.map(
        lambda x, y: (augment(rescale(x), training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = val_raw.map(
        lambda x, y: (rescale(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names
