"""Synthetic document generation & programmatic tampering pipeline (invoices, salary slips, receipts, IDs)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _get_font(size: int = 18) -> ImageFont.ImageFont:
    """Load a clean TrueType font if available on Windows/Linux, else default bitmap font."""
    candidates = [
        "arial.ttf",
        "consola.ttf",
        "DejaVuSans.ttf",
        "DejaVuSansMono.ttf",
        "LiberationSans-Regular.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _add_paper_noise(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add subtle realistic scanner/paper grain."""
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    noise = np_rng.normal(0, rng.uniform(1.0, 2.8), size=arr.shape).astype(np.float32)
    return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _jpeg_roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def _render_invoice_base(rng: random.Random, doc_kind: str = "invoice") -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
    """Render a clean synthetic financial document and return (rgb_array, editable_boxes)."""
    w, h = 640, 800
    bg_tone = rng.randint(244, 253)
    img = Image.new("RGB", (w, h), (bg_tone, bg_tone, bg_tone - rng.randint(0, 4)))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(26)
    f_sub = _get_font(17)
    f_body = _get_font(16)
    f_bold = _get_font(20)

    # Header bar
    accent = rng.choice([(24, 58, 108), (22, 92, 74), (72, 42, 110), (140, 40, 35)])
    draw.rectangle([0, 0, w, 92], fill=accent)

    titles = {
        "invoice": "TAX INVOICE / GST BILL",
        "salary_slip": "MONTHLY SALARY SLIP",
        "receipt": "PAYMENT RECEIPT",
        "id_card": "VERIFIED EMPLOYEE ID",
    }
    draw.text((28, 28), titles.get(doc_kind, "TAX INVOICE"), fill=(255, 255, 255), font=f_title)

    inv_no = f"DOC-{rng.randint(10000, 99999)}"
    date_str = f"Date: {rng.randint(1,28):02d}-{rng.randint(1,12):02d}-2026"
    draw.text((430, 24), inv_no, fill=(220, 235, 255), font=f_sub)
    draw.text((430, 50), date_str, fill=(220, 235, 255), font=f_sub)

    # Metadata block
    vendors = ["Apex FinTech Pvt Ltd", "BharatCloud Services", "NovaPay Solutions", "Indus Logistics Co."]
    draw.text((28, 114), f"Issuer: {rng.choice(vendors)}", fill=(25, 25, 30), font=f_sub)
    draw.text((28, 142), f"GSTIN: 27AABCU{rng.randint(1000,9999)}R1Z5", fill=(60, 60, 70), font=f_body)
    draw.text((28, 168), f"Account Ref: XXXX-XXXX-{rng.randint(1000,9999)}", fill=(60, 60, 70), font=f_body)
    draw.line([(28, 202), (w - 28, 202)], fill=(190, 195, 205), width=2)

    boxes: Dict[str, Tuple[int, int, int, int]] = {}

    if doc_kind == "id_card":
        # Photo box + ID number + DOB
        draw.rectangle([36, 230, 196, 410], fill=(210, 220, 232), outline=accent, width=3)
        draw.ellipse([80, 260, 152, 332], fill=(130, 145, 165))
        draw.chord([62, 336, 170, 415], start=180, end=360, fill=(110, 125, 145))

        name = rng.choice(["Rohan Sharma", "Priya Nair", "Arjun Mehta", "Ananya Iyer"])
        id_val = f"ID: EMP-{rng.randint(100000, 999999)}"
        dob_val = f"DOB: {rng.randint(1,28):02d}/0{rng.randint(1,9)}/199{rng.randint(2,9)}"
        draw.text((225, 240), f"Name: {name}", fill=(20, 20, 25), font=f_bold)
        draw.text((225, 285), id_val, fill=(20, 20, 25), font=f_bold)
        boxes["id_number"] = (220, 280, 450, 315)
        draw.text((225, 330), dob_val, fill=(40, 40, 50), font=f_sub)
        boxes["dob"] = (220, 325, 420, 360)
        draw.text((225, 375), "Clearance: LEVEL-2 VERIFIED", fill=(20, 110, 60), font=f_sub)
    else:
        # Line items table
        draw.rectangle([28, 220, w - 28, 258], fill=(230, 235, 242))
        draw.text((40, 230), "Description", fill=(30, 30, 40), font=f_sub)
        draw.text((460, 230), "Amount (INR)", fill=(30, 30, 40), font=f_sub)

        items = [
            ("Base Service / Basic Pay", rng.randint(12000, 45000)),
            ("Platform / HRA Allowance", rng.randint(4000, 18000)),
            ("Processing / Tax Deduction", rng.randint(1500, 6000)),
        ]
        y = 278
        subtotal = 0
        for idx, (label, amt) in enumerate(items):
            draw.text((40, y), label, fill=(40, 40, 45), font=f_body)
            amt_txt = f"Rs. {amt:,}.00"
            draw.text((460, y), amt_txt, fill=(25, 25, 30), font=f_body)
            if idx == 0:
                boxes["line_item"] = (452, y - 4, 595, y + 26)
            subtotal += amt
            y += 46

        draw.line([(28, y + 12), (w - 28, y + 12)], fill=(170, 175, 185), width=2)
        total_y = y + 32
        draw.rectangle([300, total_y - 8, w - 28, total_y + 38], fill=(238, 244, 252), outline=accent, width=1)
        draw.text((316, total_y + 4), "TOTAL:", fill=accent, font=f_bold)
        total_txt = f"Rs. {subtotal:,}.00"
        draw.text((448, total_y + 4), total_txt, fill=(15, 15, 20), font=f_bold)
        boxes["total_amount"] = (442, total_y - 4, w - 34, total_y + 34)

    # Signature / stamp area at bottom
    sig_y = 620
    draw.text((40, sig_y + 42), "Authorized Signatory", fill=(70, 70, 80), font=f_body)
    draw.line([(40, sig_y + 36), (240, sig_y + 36)], fill=(90, 90, 100), width=1)
    # Draw authentic cursive-like signature strokes
    pts = [(60, sig_y + 22), (85, sig_y + 4), (105, sig_y + 28), (135, sig_y + 8), (170, sig_y + 24), (210, sig_y + 14)]
    draw.line(pts, fill=(25, 45, 120), width=2)
    boxes["signature"] = (45, sig_y - 4, 235, sig_y + 36)

    # Official round stamp
    draw.ellipse([430, sig_y - 18, 560, sig_y + 112], outline=(160, 40, 40), width=2)
    draw.text((456, sig_y + 36), "APPROVED", fill=(160, 40, 40), font=f_body)

    arr = np.array(img, dtype=np.uint8)
    arr = _add_paper_noise(arr, rng)
    base_q = rng.randint(85, 95)
    arr = _jpeg_roundtrip(arr, base_q)
    return arr, boxes


def apply_tampering(
    base_rgb: np.ndarray,
    boxes: Dict[str, Tuple[int, int, int, int]],
    rng: random.Random,
    tamper_mode: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Apply realistic digital tampering and return (tampered_rgb, binary_mask_uint8, mode_used)."""
    h, w, _ = base_rgb.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    if tamper_mode is None:
        tamper_mode = rng.choice(["amount_splice", "copy_move", "pasted_signature", "authentic"])

    if tamper_mode == "authentic":
        out = _jpeg_roundtrip(base_rgb, rng.randint(82, 95))
        return out, mask, "authentic"

    work = base_rgb.copy()

    if tamper_mode == "amount_splice":
        target_key = "total_amount" if "total_amount" in boxes else list(boxes.keys())[0]
        x1, y1, x2, y2 = boxes[target_key]
        # Erase region with local background color and draw forged text at different quality
        patch = work[y1:y2, x1:x2].copy()
        bg_color = tuple(int(c) for c in np.median(patch.reshape(-1, 3), axis=0))
        pil_patch = Image.new("RGB", (x2 - x1, y2 - y1), bg_color)
        d = ImageDraw.Draw(pil_patch)
        forged_txt = f"Rs. {rng.randint(85000, 295000):,}.00" if target_key == "total_amount" else f"ID: EMP-{rng.randint(700000,999999)}"
        d.text((6, 6), forged_txt, fill=(10, 10, 15), font=_get_font(19))
        forged_arr = np.array(pil_patch, dtype=np.uint8)
        # Re-compress patch at lower JPEG quality to simulate splicing artifact
        forged_arr = _jpeg_roundtrip(forged_arr, rng.randint(52, 72))
        work[y1:y2, x1:x2] = forged_arr
        mask[y1:y2, x1:x2] = 1

    elif tamper_mode == "copy_move":
        src_key = "line_item" if "line_item" in boxes else list(boxes.keys())[0]
        dst_key = "total_amount" if "total_amount" in boxes else list(boxes.keys())[-1]
        sx1, sy1, sx2, sy2 = boxes[src_key]
        dx1, dy1, dx2, dy2 = boxes[dst_key]
        src_patch = work[sy1:sy2, sx1:sx2].copy()
        resized_patch = cv2.resize(src_patch, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_LINEAR)
        # Slight brightness/blur mismatch typical of manual copy-paste
        resized_patch = cv2.GaussianBlur(resized_patch, (3, 3), 0.6)
        work[dy1:dy2, dx1:dx2] = resized_patch
        mask[dy1:dy2, dx1:dx2] = 1

    elif tamper_mode == "pasted_signature":
        x1, y1, x2, y2 = boxes.get("signature", (45, 616, 235, 656))
        pil_sig = Image.new("RGB", (x2 - x1, y2 - y1), (252, 252, 252))
        d = ImageDraw.Draw(pil_sig)
        pts = [(14, 28), (42, 8), (68, 30), (98, 6), (132, 26), (168, 12)]
        d.line(pts, fill=(15, 30, 145), width=3)
        sig_arr = _jpeg_roundtrip(np.array(pil_sig, dtype=np.uint8), rng.randint(50, 70))
        work[y1:y2, x1:x2] = sig_arr
        mask[y1:y2, x1:x2] = 1

    # Final save at random JPEG quality
    out = _jpeg_roundtrip(work, rng.randint(75, 92))
    return out, mask, tamper_mode


def create_demo_samples(output_dir: str | Path = "assets/samples", seed: int = 2026) -> List[Dict[str, str]]:
    """Create 4 tampered + 1 authentic sample documents for one-click recruiter testing."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    specs = [
        ("tampered_invoice.jpg", "invoice", "amount_splice", "Forged Invoice (Altered Total)"),
        ("tampered_salary_slip.jpg", "salary_slip", "copy_move", "Forged Salary Slip (Copy-Move)"),
        ("tampered_receipt.jpg", "receipt", "pasted_signature", "Forged Receipt (Pasted Signature)"),
        ("tampered_id_card.jpg", "id_card", "amount_splice", "Forged Employee ID (Altered ID)"),
        ("authentic_invoice.jpg", "invoice", "authentic", "Authentic Invoice (Clean)"),
    ]

    manifest = []
    for fname, doc_kind, mode, label in specs:
        base_rgb, boxes = _render_invoice_base(rng, doc_kind=doc_kind)
        doc_rgb, mask, used_mode = apply_tampering(base_rgb, boxes, rng, tamper_mode=mode)
        img_path = out_path / fname
        Image.fromarray(doc_rgb).save(img_path, quality=92)
        manifest.append(
            {
                "id": fname.replace(".jpg", ""),
                "filename": fname,
                "label": label,
                "ground_truth": "Authentic" if used_mode == "authentic" else "Tampered",
                "tamper_type": used_mode,
                "path": str(img_path),
            }
        )

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_synthetic_split(
    output_dir: str | Path,
    num_samples: int = 120,
    seed: int = 42,
) -> List[Tuple[str, str, str]]:
    """Generate a synthetic dataset of (image_path, mask_path, label) tuples on disk."""
    out_path = Path(output_dir)
    img_dir = out_path / "images"
    mask_dir = out_path / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    records: List[Tuple[str, str, str]] = []
    doc_kinds = ["invoice", "salary_slip", "receipt", "id_card"]
    modes = ["amount_splice", "copy_move", "pasted_signature", "authentic"]

    for i in range(num_samples):
        doc_kind = doc_kinds[i % len(doc_kinds)]
        mode = modes[i % len(modes)]
        base_rgb, boxes = _render_invoice_base(rng, doc_kind=doc_kind)
        doc_rgb, mask, used_mode = apply_tampering(base_rgb, boxes, rng, tamper_mode=mode)

        img_file = img_dir / f"sample_{i:04d}.jpg"
        mask_file = mask_dir / f"sample_{i:04d}.png"
        Image.fromarray(doc_rgb).save(img_file, quality=90)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_file)
        records.append((str(img_file), str(mask_file), used_mode))

    return records
