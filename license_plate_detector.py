import argparse
import csv
import json
import os
import platform
import re
import subprocess
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

import logging
logging.getLogger("open_image_models").setLevel(logging.ERROR)
logging.getLogger("fast_plate_ocr").setLevel(logging.ERROR)
logging.getLogger("onnxruntime").setLevel(logging.ERROR)

if platform.system() == "Windows":
    import winsound
else:
    winsound = None

try:
    from open_image_models import create_detector as _create_plate_detector
except ImportError:
    _create_plate_detector = None

try:
    from open_image_models import LicensePlateDetector as _LegacyPlateDetector
except ImportError:
    _LegacyPlateDetector = None

try:
    from fast_plate_ocr import LicensePlateRecognizer as _FastPlateOCR
except ImportError:
    _FastPlateOCR = None

try:
    import easyocr as _easyocr_mod
except ImportError:
    _easyocr_mod = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "license_plate_dataset")
DEFAULT_CLIPS_DIR = os.path.join(BASE_DIR, "clips")
DEFAULT_LP_LOG_PATH = os.path.join(BASE_DIR, "license_plates_log.csv")
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
LP_CSV_HEADER = [
    "timestamp",
    "camera_id",
    "status",
    "plate_text",
    "matched_file",
    "det_conf",
    "ocr_conf",
    "source_mode",
    "snapshot_path",
    "clip_path",
    "details",
]

# COCO vehicle + mobile screen class IDs (optional context cue)
VEHICLE_CLASS_IDS = (2, 3, 5, 7)  # car, motorcycle, bus, truck
CELL_PHONE_CLASS_ID = 67

# Valid Indian state/UT prefixes for stronger Indian plate validation
INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB", "BH",
}

_CONFUSABLE_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"})
_CONFUSABLE_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"})
_CONFUSABLE_GROUPS = [
    {"0", "O", "Q", "D"},
    {"1", "I", "L", "T"},
    {"2", "Z"},
    {"5", "S"},
    {"6", "G"},
    {"8", "B"},
    {"H", "M", "N"},
]

_INDIAN_STD_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}$")
_INDIAN_STRICT_RE = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$")
_INDIAN_BH_RE = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")
_INTL_PLATE_RE = re.compile(r"^[A-Z0-9]{5,10}$")


def normalize_plate_text(raw: str) -> str:
    """Keep only uppercase A-Z and 0-9 characters."""
    if not raw:
        return ""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _canonical_indian_fix(text: str) -> str:
    """
    Repairs common OCR character swaps inside Indian plate positions ONLY if the
    resulting string matches a strict Indian plate pattern (state code + digits + series + digits).
    """
    t = normalize_plate_text(text)
    if len(t) < 8 or len(t) > 10:
        return t
    if _INDIAN_STD_RE.match(t) and t[:2] in INDIAN_STATE_CODES:
        return t
    if _INDIAN_BH_RE.match(t):
        return t

    # Try repairing first 2 chars as letters, next 2 as digits, last 4 as digits
    chars = list(t)
    chars[0] = chars[0].translate(_CONFUSABLE_TO_ALPHA)
    chars[1] = chars[1].translate(_CONFUSABLE_TO_ALPHA)
    chars[2] = chars[2].translate(_CONFUSABLE_TO_DIGIT)
    if len(chars) >= 9:
        chars[3] = chars[3].translate(_CONFUSABLE_TO_DIGIT)
    for idx in range(max(4, len(chars) - 4), len(chars)):
        chars[idx] = chars[idx].translate(_CONFUSABLE_TO_DIGIT)
    repaired = "".join(chars)
    if _INDIAN_STD_RE.match(repaired) and repaired[:2] in INDIAN_STATE_CODES:
        return repaired

    # Try BH series: YY BH #### AA
    if len(t) in (9, 10):
        bh = list(t)
        bh[0] = bh[0].translate(_CONFUSABLE_TO_DIGIT)
        bh[1] = bh[1].translate(_CONFUSABLE_TO_DIGIT)
        bh[2] = bh[2].translate(_CONFUSABLE_TO_ALPHA)
        bh[3] = bh[3].translate(_CONFUSABLE_TO_ALPHA)
        for idx in range(4, 8):
            bh[idx] = bh[idx].translate(_CONFUSABLE_TO_DIGIT)
        for idx in range(8, len(bh)):
            bh[idx] = bh[idx].translate(_CONFUSABLE_TO_ALPHA)
        bh_str = "".join(bh)
        if _INDIAN_BH_RE.match(bh_str):
            return bh_str

    return t


def is_valid_car_plate(text: str) -> Tuple[bool, str, str]:
    """
    Validates whether OCR text is a genuine car license plate (and NOT a phone number,
    date, price, OTP, invoice number, or plain word).

    Returns (is_valid, cleaned_text, reason).
    """
    raw = normalize_plate_text(text)
    if len(raw) < 5 or len(raw) > 10:
        return False, raw, "bad_length"

    # Reject pure digits (phone numbers, OTPs, prices, dates) or pure letters (words)
    digits = sum(c.isdigit() for c in raw)
    alphas = sum(c.isalpha() for c in raw)
    if digits == 0:
        return False, raw, "no_digits"
    if alphas == 0:
        return False, raw, "digits_only"

    fixed = _canonical_indian_fix(raw)
    if _INDIAN_STD_RE.match(fixed) and fixed[:2] in INDIAN_STATE_CODES:
        return True, fixed, "indian_std"
    if _INDIAN_BH_RE.match(fixed):
        return True, fixed, "indian_bh"

    # Strict general international plate format: 5-10 alphanumeric, >=2 letters AND >=2 digits
    if _INTL_PLATE_RE.match(raw) and alphas >= 2 and digits >= 2:
        # Reject repeated dummy strings like AA1111 or 0000AA
        if len(set(raw)) <= 2:
            return False, raw, "low_entropy"
        return True, raw, "intl_plate"

    return False, raw, "not_plate_pattern"


def _chars_confusable(a: str, b: str) -> bool:
    if a == b:
        return True
    return any((a in grp and b in grp) for grp in _CONFUSABLE_GROUPS)


def _plates_match_fuzzy(cand: str, ref: str) -> Tuple[bool, float]:
    """
    Returns (is_match, match_score).
    Handles exact matches, 1-2 confusable OCR swaps (e.g. MM02DZ4891 / MMO2DZ4891 -> MH02DZ4891),
    and Levenshtein distance <= 1 (or <= 2 when the trailing 4-digit serial matches exactly).
    """
    if cand == ref:
        return True, 1.0
    if len(cand) == len(ref) and len(cand) >= 5:
        diffs = [(a, b) for a, b in zip(cand, ref) if a != b]
        if len(diffs) == 1 and _chars_confusable(diffs[0][0], diffs[0][1]):
            return True, 0.95
        if len(diffs) == 2 and all(_chars_confusable(a, b) for a, b in diffs) and len(cand) >= 8:
            return True, 0.90
        if len(diffs) <= 2 and len(cand) >= 9 and cand[-4:] == ref[-4:]:
            return True, 0.87
    if len(cand) >= 7 and len(ref) >= 7 and abs(len(cand) - len(ref)) <= 1:
        prev = list(range(len(ref) + 1))
        for i, ca in enumerate(cand, 1):
            cur = [i]
            for j, cb in enumerate(ref, 1):
                cost = 0 if ca == cb else 1
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
            prev = cur
        if prev[-1] <= 1:
            return True, 0.88
    return False, 0.0


def _ensure_lp_csv_header(log_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    if (not os.path.exists(log_path)) or (os.path.getsize(log_path) == 0):
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LP_CSV_HEADER)


def _log_plate_csv(
    log_path: str,
    camera_id: str,
    status: str,
    plate_text: str,
    matched_file: str,
    det_conf: float,
    ocr_conf: float,
    source_mode: str,
    snapshot_path: str,
    clip_path: str,
    details: str,
) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        _ensure_lp_csv_header(log_path)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    ts,
                    camera_id,
                    status,
                    plate_text,
                    matched_file,
                    f"{det_conf:.3f}",
                    f"{ocr_conf:.3f}",
                    source_mode,
                    snapshot_path,
                    clip_path,
                    details,
                ]
            )
    except Exception as exc:
        print(f"[ERROR] Failed to write license plate CSV '{log_path}': {exc}", flush=True)


def _play_plate_sound(status: str) -> None:
    if winsound is not None:
        played = False
        try:
            if status in ("PLATE_DETECTED", "CONFIRMED"):
                # Clear 2-tone notification chime for detected license plate
                winsound.Beep(980, 160)
                time.sleep(0.05)
                winsound.Beep(1420, 260)
            else:
                # Subtle single tone for non-plate notice
                winsound.Beep(520, 120)
            played = True
        except Exception:
            pass
        if not played:
            try:
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                print("\a", end="", flush=True)
    else:
        print("\a", end="", flush=True)


def _notify_plate_async(status: str, plate_text: str, details: str, clip_path: str) -> None:
    def _toast() -> None:
        if platform.system() != "Windows":
            return
        title = "License plate detected"
        msg = f"{plate_text} | Clip: {os.path.basename(clip_path)}" if clip_path else plate_text
        safe_title = title.replace("'", "''")
        safe_msg = msg.replace("'", "''")
        ps = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
            "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
            "$n = $t.GetElementsByTagName('text'); "
            f"$n.Item(0).AppendChild($t.CreateTextNode('{safe_title}')) > $null; "
            f"$n.Item(1).AppendChild($t.CreateTextNode('{safe_msg}')) > $null; "
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('AlertEye').Show([Windows.UI.Notifications.ToastNotification]::new($t));"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass

    threading.Thread(target=_play_plate_sound, args=(status,), daemon=True).start()
    if status in ("PLATE_DETECTED", "CONFIRMED"):
        threading.Thread(target=_toast, daemon=True).start()


def _extract_plate_visual_sig(bgr_crop: np.ndarray) -> Optional[np.ndarray]:
    """Lightweight normalized grayscale visual descriptor for blurry plate fallback matching."""
    if bgr_crop is None or bgr_crop.size == 0:
        return None
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= float(np.mean(g))
    norm = float(np.linalg.norm(g))
    if norm < 1e-3:
        return None
    return (g.flatten() / norm).astype(np.float32)


def _enhance_plate_crop(bgr_crop: np.ndarray) -> np.ndarray:
    """CLAHE contrast boost helps with glare on mobile screens and night/shadow real plates."""
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


@dataclass
class VerifiedPlateEntry:
    plate_text: str
    filename: str
    visual_sig: Optional[List[float]] = None


@dataclass
class PlateVoteBuffer:
    reads: Deque[Tuple[float, str, float, float]] = field(default_factory=lambda: deque(maxlen=12))


class LicensePlateDetector:
    """
    Real-Time License Plate Detection, OCR & Dataset Verification Module.

    Features:
      - Uses cached offline ONNX models (ZERO network downloads):
          * `yolo-v9-t-384-license-plate-end2end` (open_image_models)
          * `cct-xs-v2-global-model` (fast_plate_ocr)
          * Optional lazy offline `easyocr` reader for catching non-plate numbers
            (phone numbers, dates, prices, random text) and labeling `NOT_A_CAR_PLATE`.
      - Works on BOTH real cars AND images/videos displayed on a mobile phone screen.
      - Dataset folder: `license_plate_dataset/verified/`
          * Match found -> status `VERIFIED` (green chime + CSV + 10s clip)
          * Valid car plate, NOT in folder -> status `UNVERIFIED` (red alarm + CSV + 10s clip)
          * Random non-plate number/text -> status `NOT_A_CAR_PLATE` (orange notice + CSV)
    """

    def __init__(
        self,
        dataset_dir: str = DEFAULT_DATASET_DIR,
        log_path: str = DEFAULT_LP_LOG_PATH,
        det_conf_thresh: float = 0.42,
        min_ocr_conf: float = 0.55,
        vote_window_sec: float = 2.5,
        min_confirm_votes: int = 2,
        high_conf_single_read: float = 0.99,
        cooldown_sec: float = 20.0,
        non_plate_check_interval_sec: float = 1.2,
        enable_non_plate_ocr: bool = True,
        enable_easyocr: bool = False,
        visual_fallback_thresh: float = 0.86,
        max_kaggle_images: int = 350,
        phone_model: Optional[object] = None,
        **_: Any,
    ):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.verified_dir = os.path.join(self.dataset_dir, "verified")
        self.log_path = os.path.abspath(log_path)
        self.det_conf_thresh = float(det_conf_thresh)
        self.min_ocr_conf = float(min_ocr_conf)
        self.vote_window_sec = float(vote_window_sec)
        self.min_confirm_votes = int(min_confirm_votes)
        self.high_conf_single_read = float(high_conf_single_read)
        self.cooldown_sec = float(cooldown_sec)
        self.non_plate_check_interval_sec = float(non_plate_check_interval_sec)
        self.enable_non_plate_ocr = bool(enable_non_plate_ocr)
        self.enable_easyocr = bool(enable_easyocr)
        self.visual_fallback_thresh = float(visual_fallback_thresh)
        self.max_kaggle_images = int(max_kaggle_images)
        self.obj_model = phone_model  # Optional shared YOLO object model for car/phone context tag
        self.kaggle_image_count: int = 0

        # Initialize offline ONNX license plate detector
        self.plate_det = None
        if _create_plate_detector is not None:
            try:
                self.plate_det = _create_plate_detector("yolo-v9-t-384-license-plate-end2end")
            except Exception as exc:
                print(f"[WARN] create_detector failed ({exc}); trying legacy wrapper.", flush=True)
        if self.plate_det is None and _LegacyPlateDetector is not None:
            try:
                self.plate_det = _LegacyPlateDetector(detection_model="yolo-v9-t-384-license-plate-end2end")
            except Exception as exc:
                print(f"[ERROR] License plate detector failed to load: {exc}", flush=True)

        # Initialize offline ONNX fast-plate-ocr recognizer
        self.plate_ocr = None
        if _FastPlateOCR is not None:
            try:
                self.plate_ocr = _FastPlateOCR("cct-xs-v2-global-model")
            except Exception as exc:
                print(f"[ERROR] fast-plate-ocr failed to load: {exc}", flush=True)

        # Lazy EasyOCR reader (used only for non-plate number detection on CPU when needed)
        self._easyocr_reader = None
        self._easyocr_failed = False
        self._last_non_plate_check = -1e9
        self._last_non_plate_result: Optional[Dict[str, Any]] = None
        self._non_plate_display_until = -1e9

        # Verified plate index
        self.verified_entries: List[VerifiedPlateEntry] = []
        self.verified_count: int = 0

        # Temporal voting & cooldown state
        self._vote_buffer = PlateVoteBuffer()
        self._last_alert_by_plate: Dict[str, float] = {}
        self._display_until = -1e9
        self._last_confirmed_item: Optional[Dict[str, Any]] = None

        self.load_verified_dataset(self.dataset_dir) if False else None

    # ------------------------------------------------------------------
    # Dataset Loading (Cars & Number Plates in `verified/`)
    # ------------------------------------------------------------------
    def _list_images(self, folder: str) -> List[str]:
        if not os.path.isdir(folder):
            return []
        return [
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
            if name.lower().endswith(SUPPORTED_IMAGE_EXTS)
        ]

    def _compute_dataset_signature(self, verified_files: List[str], dataset_dir: str) -> str:
        parts = [f"lp_v5|mk={self.max_kaggle_images}"]
        for fp in verified_files:
            try:
                st = os.stat(fp)
                parts.append(f"V:{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
            except OSError:
                continue
        for split in ("train", "val"):
            img_dir = os.path.join(dataset_dir, "images", split)
            lbl_dir = os.path.join(dataset_dir, "labels", split)
            if not os.path.isdir(img_dir):
                continue
            imgs = sorted(n for n in os.listdir(img_dir) if n.lower().endswith(SUPPORTED_IMAGE_EXTS))
            parts.append(f"K_{split}={len(imgs)}")
            if imgs:
                for fn in (imgs[0], imgs[len(imgs) // 2], imgs[-1]):
                    try:
                        st = os.stat(os.path.join(img_dir, fn))
                        parts.append(f"{split}:{fn}:{st.st_size}:{int(st.st_mtime)}")
                    except OSError:
                        pass
            if os.path.isdir(lbl_dir):
                parts.append(f"L_{split}={len(os.listdir(lbl_dir))}")
        return "|".join(parts)

    def _collect_kaggle_plate_pairs(self, dataset_dir: str) -> List[Tuple[str, str, str]]:
        """Collects (img_path, lbl_path, split_label) from YOLO-format `images/{train,val}` + `labels/{train,val}`."""
        pairs: List[Tuple[str, str, str]] = []
        for split in ("train", "val"):
            img_dir = os.path.join(dataset_dir, "images", split)
            lbl_dir = os.path.join(dataset_dir, "labels", split)
            if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
                continue
            for fn in sorted(os.listdir(img_dir)):
                if not fn.lower().endswith(SUPPORTED_IMAGE_EXTS):
                    continue
                stem = os.path.splitext(fn)[0]
                lp = os.path.join(lbl_dir, f"{stem}.txt")
                if os.path.isfile(lp):
                    pairs.append((os.path.join(img_dir, fn), lp, f"{split}/{fn}"))
        return pairs

    def _detect_plate_boxes(self, bgr_img: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        boxes: List[Tuple[int, int, int, int, float]] = []
        if self.plate_det is None or bgr_img is None or bgr_img.size == 0:
            return boxes
        h, w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        preds = self.plate_det.predict(rgb)
        for det in preds:
            conf = float(getattr(det, "confidence", 0.0))
            if conf < self.det_conf_thresh:
                continue
            bb = det.bounding_box
            x1 = max(0, min(w - 1, int(round(float(bb.x1)))))
            y1 = max(0, min(h - 1, int(round(float(bb.y1)))))
            x2 = max(x1 + 1, min(w, int(round(float(bb.x2)))))
            y2 = max(y1 + 1, min(h, int(round(float(bb.y2)))))
            if (x2 - x1) >= 24 and (y2 - y1) >= 10:
                boxes.append((x1, y1, x2, y2, conf))
        boxes.sort(key=lambda x: x[4], reverse=True)
        return boxes

    def _best_ocr_for_box(
        self,
        bgr_img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        multi_pad: bool = False,
    ) -> Tuple[str, float, str, np.ndarray]:
        """
        Tests clean padding variants around a detected plate box (handles angled cars
        with blue IND strips & phone-screen bezels) and picks the highest-ranked valid read.
        """
        h_img, w_img = bgr_img.shape[:2]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_specs = (
            [(0.02, 0.06, 0.06), (0.05, 0.05, 0.06), (0.12, 0.08, 0.10), (0.00, 0.00, 0.00)]
            if multi_pad
            else [(0.02, 0.06, 0.06), (0.06, 0.06, 0.08)]
        )
        best = ("", 0.0, "Unknown", bgr_img[y1:y2, x1:x2], (-1, -1, -1, -1, 0.0))
        for pl, pr, py in pad_specs:
            cx1 = max(0, int(round(x1 - pl * bw)))
            cx2 = min(w_img, int(round(x2 + pr * bw)))
            cy1 = max(0, int(round(y1 - py * bh)))
            cy2 = min(h_img, int(round(y2 + py * bh)))
            crop = bgr_img[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            txt, conf, reg = self._ocr_plate_crop(crop)
            is_val, clean_txt, reason = is_valid_car_plate(txt)
            is_strict_ind = 1 if (_INDIAN_STRICT_RE.match(clean_txt) or _INDIAN_BH_RE.match(clean_txt)) and clean_txt[:2] in (INDIAN_STATE_CODES | {clean_txt[:2]} if _INDIAN_BH_RE.match(clean_txt) else INDIAN_STATE_CODES) else 0
            is_ind = 1 if reason in ("indian_std", "indian_bh") else 0
            # Rank: valid > strict Indian (SS##AA#### / BH) > loose Indian > length (up to 10) > OCR conf
            rank = (1 if is_val else 0, is_strict_ind, is_ind, min(len(clean_txt), 10) if is_val else 0, round(conf, 2))
            if rank > best[4]:
                best = (clean_txt if is_val else txt, conf, reg, crop, rank)
        return best[0], best[1], best[2], best[3]

    def _ocr_plate_crop(self, bgr_crop: np.ndarray) -> Tuple[str, float, str]:
        """
        Runs fast-plate-ocr on BOTH raw RGB crop and CLAHE-enhanced crop (helps with
        phone-screen glare & dark CCTV lighting) and picks the best result.
        Returns (cleaned_text, ocr_confidence, region).
        """
        if self.plate_ocr is None or bgr_crop is None or bgr_crop.size == 0:
            return "", 0.0, "Unknown"

        candidates: List[Tuple[str, float, str]] = []
        for variant in (bgr_crop, _enhance_plate_crop(bgr_crop)):
            rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
            try:
                preds = self.plate_ocr.run(rgb, return_confidence=True)
            except TypeError:
                preds = self.plate_ocr.run(rgb)
            if not preds:
                continue
            pred = preds[0]
            txt = normalize_plate_text(getattr(pred, "plate", "") or "")
            if not txt:
                continue
            char_probs = getattr(pred, "char_probs", None)
            if char_probs is not None and len(char_probs) > 0:
                arr = np.asarray(char_probs, dtype=np.float32)
                # Keep only non-pad positions
                n_use = min(len(txt), len(arr))
                if n_use > 0:
                    if arr.ndim == 2:
                        conf = float(np.mean(np.max(arr[:n_use], axis=1)))
                    else:
                        conf = float(np.mean(arr[:n_use]))
                else:
                    conf = 0.0
            else:
                conf = 0.70
            region = str(getattr(pred, "region", "Unknown") or "Unknown")
            candidates.append((txt, float(np.clip(conf, 0.0, 1.0)), region))

        if not candidates:
            return "", 0.0, "Unknown"

        # Prefer valid plate pattern with highest confidence
        def _rank(item: Tuple[str, float, str]) -> Tuple[int, float]:
            valid, _, _ = is_valid_car_plate(item[0])
            return (1 if valid else 0, item[1])

        candidates.sort(key=_rank, reverse=True)
        best_txt, best_conf, best_reg = candidates[0]
        _, norm_txt, _ = is_valid_car_plate(best_txt)
        return norm_txt, best_conf, best_reg

    def load_verified_dataset(self, dataset_dir: Optional[str] = None) -> None:
        if dataset_dir:
            self.dataset_dir = os.path.abspath(dataset_dir)
            self.verified_dir = os.path.join(self.dataset_dir, "verified")
        os.makedirs(self.verified_dir, exist_ok=True)

        files = self._list_images(self.verified_dir)
        kaggle_pairs = self._collect_kaggle_plate_pairs(self.dataset_dir)
        self.kaggle_image_count = len(kaggle_pairs)
        self.verified_count = len(files) + len(kaggle_pairs)
        cache_path = os.path.join(self.dataset_dir, ".plates_cache.json")
        sig = self._compute_dataset_signature(files, self.dataset_dir)

        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("signature") == sig:
                    self.verified_entries = [
                        VerifiedPlateEntry(
                            plate_text=e["plate_text"],
                            filename=e["filename"],
                            visual_sig=e.get("visual_sig"),
                        )
                        for e in data.get("entries", [])
                    ]
                    unique_plates = sorted({e.plate_text for e in self.verified_entries if e.plate_text})
                    preview = unique_plates[:10]
                    more = f" (+{len(unique_plates) - 10} more)" if len(unique_plates) > 10 else ""
                    print(
                        f"[INFO] LicensePlateDetector loaded cache: {len(self.verified_entries)} verified plates "
                        f"(manual={len(files)}, kaggle={len(kaggle_pairs)}) | Sample={preview}{more}",
                        flush=True,
                    )
                    return
            except Exception:
                pass

        entries: List[VerifiedPlateEntry] = []
        seen_plates: set = set()

        # 1. Index ALL manual/user verified car images in `verified/` first (highest priority)
        if files:
            print(f"[INFO] Indexing {len(files)} verified car/plate image(s) in verified/...", flush=True)
        for fp in files:
            fname = os.path.basename(fp)
            stem = os.path.splitext(fname)[0]
            img = cv2.imread(fp)
            if img is None:
                print(f"[WARN] Could not read dataset image: {fname}", flush=True)
                continue

            boxes = self._detect_plate_boxes(img)
            if boxes:
                x1, y1, x2, y2, _ = boxes[0]
                ocr_txt, ocr_conf, _, crop = self._best_ocr_for_box(img, x1, y1, x2, y2, multi_pad=True)
                is_valid, clean_txt, _ = is_valid_car_plate(ocr_txt)
            else:
                crop = img
                ocr_txt, ocr_conf, _ = self._ocr_plate_crop(crop)
                is_valid, clean_txt, _ = is_valid_car_plate(ocr_txt)

            fn_valid, fn_txt, _ = is_valid_car_plate(stem)
            plate_text = ""
            if is_valid and ocr_conf >= 0.40:
                plate_text = clean_txt
            elif fn_valid:
                plate_text = fn_txt
            elif clean_txt and len(clean_txt) >= 5:
                plate_text = clean_txt

            vis_sig = _extract_plate_visual_sig(crop)
            if plate_text:
                seen_plates.add(plate_text)
                entries.append(
                    VerifiedPlateEntry(
                        plate_text=plate_text,
                        filename=fname,
                        visual_sig=vis_sig.tolist() if vis_sig is not None else None,
                    )
                )
                print(f"[INFO]   Indexed verified plate: {fname} -> '{plate_text}' (ocr_conf={ocr_conf:.2f})", flush=True)
            else:
                print(f"[WARN]   Could not read a valid plate from '{fname}' (tip: rename file like MH12AB1234.jpg).", flush=True)

        # 2. Index Kaggle YOLO-format dataset (`images/{train,val}` + `labels/{train,val}`)
        # Uses ground-truth boxes directly (no slow detector pass needed on indexing!)
        if kaggle_pairs:
            if len(kaggle_pairs) > self.max_kaggle_images:
                idxs = np.linspace(0, len(kaggle_pairs) - 1, num=self.max_kaggle_images).astype(int)
                selected = [kaggle_pairs[int(i)] for i in idxs]
            else:
                selected = kaggle_pairs
            print(
                f"[INFO] Indexing Kaggle license plate dataset: {len(selected)}/{len(kaggle_pairs)} images (YOLO boxes + OCR)...",
                flush=True,
            )
            k_added = 0
            for ip, lp, rel_name in selected:
                img = cv2.imread(ip)
                if img is None or img.size == 0:
                    continue
                h, w = img.shape[:2]
                try:
                    with open(lp, "r", encoding="utf-8") as f:
                        lines = [ln.strip() for ln in f if ln.strip()]
                except OSError:
                    continue
                for ln in lines[:3]:
                    ps = ln.split()
                    if len(ps) < 5:
                        continue
                    try:
                        xc, yc, bw, bh = map(float, ps[1:5])
                    except ValueError:
                        continue
                    pad_x, pad_y = bw * 0.06, bh * 0.08
                    x1 = max(0, int(round((xc - bw * 0.5 - pad_x) * w)))
                    y1 = max(0, int(round((yc - bh * 0.5 - pad_y) * h)))
                    x2 = min(w, int(round((xc + bw * 0.5 + pad_x) * w)))
                    y2 = min(h, int(round((yc + bh * 0.5 + pad_y) * h)))
                    if (x2 - x1) < 48 or (y2 - y1) < 18:
                        continue
                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    ocr_txt, ocr_conf, _ = self._ocr_plate_crop(crop)
                    is_valid, clean_txt, _ = is_valid_car_plate(ocr_txt)
                    if is_valid and ocr_conf >= 0.72 and clean_txt not in seen_plates:
                        seen_plates.add(clean_txt)
                        vis_sig = _extract_plate_visual_sig(crop)
                        entries.append(
                            VerifiedPlateEntry(
                                plate_text=clean_txt,
                                filename=rel_name,
                                visual_sig=vis_sig.tolist() if vis_sig is not None else None,
                            )
                        )
                        k_added += 1
            print(
                f"[INFO] Kaggle license plate index ready: +{k_added} unique valid plates (from {len(selected)}/{len(kaggle_pairs)} images)",
                flush=True,
            )

        self.verified_entries = entries
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "signature": sig,
                        "entries": [
                            {
                                "plate_text": e.plate_text,
                                "filename": e.filename,
                                "visual_sig": e.visual_sig,
                            }
                            for e in entries
                        ],
                    },
                    f,
                )
        except Exception as exc:
            print(f"[WARN] Could not save plates cache: {exc}", flush=True)

        unique_plates = sorted({e.plate_text for e in entries if e.plate_text})
        print(
            f"[INFO] LicensePlateDetector dataset ready: {len(entries)}/{len(files)} verified plate(s) | {unique_plates}",
            flush=True,
        )

    def _match_against_verified(
        self, plate_text: str, crop: np.ndarray
    ) -> Tuple[bool, str, float]:
        """
        Matches a valid detected car plate against `verified/`.
        Returns (is_verified, matched_filename, match_score).
        """
        best_file = ""
        best_score = 0.0
        for entry in self.verified_entries:
            ok, sc = _plates_match_fuzzy(plate_text, entry.plate_text)
            if ok and sc > best_score:
                best_score = sc
                best_file = entry.filename

        if best_score > 0.0:
            return True, best_file, best_score

        # Visual similarity fallback (only if OCR confidence dropped slightly on a real plate)
        q_sig = _extract_plate_visual_sig(crop)
        if q_sig is not None:
            for entry in self.verified_entries:
                if entry.visual_sig is None:
                    continue
                ref_sig = np.asarray(entry.visual_sig, dtype=np.float32)
                if ref_sig.shape != q_sig.shape:
                    continue
                sim = float(np.dot(q_sig, ref_sig))
                if sim >= self.visual_fallback_thresh and sim > best_score:
                    best_score = sim
                    best_file = entry.filename
            if best_score >= self.visual_fallback_thresh:
                return True, best_file, best_score

        return False, "", 0.0

    # ------------------------------------------------------------------
    # Non-Plate Number Detection (EasyOCR, lazy-loaded & throttled)
    # ------------------------------------------------------------------
    def _ensure_easyocr(self) -> bool:
        if not self.enable_easyocr:
            return False
        if self._easyocr_reader is not None:
            return True
        if self._easyocr_failed or _easyocr_mod is None or not self.enable_non_plate_ocr:
            return False
        try:
            self._easyocr_reader = _easyocr_mod.Reader(["en"], gpu=False, download_enabled=False, verbose=False)
            return True
        except Exception as exc:
            self._easyocr_failed = True
            print(f"[WARN] EasyOCR offline reader unavailable (non-plate text check disabled): {exc}", flush=True)
            return False

    def _scan_non_plate_number(self, frame: np.ndarray, now: float) -> Optional[Dict[str, Any]]:
        """
        Throttled scan to catch random numbers/text held in front of the camera (e.g. phone
        number, bill, date, random digits on paper or phone screen) so the user gets explicit
        `NOT_A_CAR_PLATE` feedback instead of silence or a false plate alarm.
        """
        if not self.enable_non_plate_ocr:
            return None
        if (now - self._last_non_plate_check) < self.non_plate_check_interval_sec:
            return self._last_non_plate_result if now <= self._non_plate_display_until else None

        self._last_non_plate_check = now
        h, w = frame.shape[:2]

        # Primary: EasyOCR (reads arbitrary text/numbers anywhere in the frame)
        if self._ensure_easyocr():
            scale = min(1.0, 480.0 / float(max(w, h)))
            small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 0.99 else frame
            try:
                results = self._easyocr_reader.readtext(small, detail=1, paragraph=False)
            except Exception:
                results = []
            for bbox_pts, raw_txt, conf in results:
                if float(conf) < 0.55:
                    continue
                cleaned = normalize_plate_text(raw_txt)
                digit_cnt = sum(c.isdigit() for c in cleaned)
                if len(cleaned) < 4 or digit_cnt < 2:
                    continue
                is_valid, _, reason = is_valid_car_plate(cleaned)
                if is_valid:
                    continue
                xs = [p[0] / scale for p in bbox_pts]
                ys = [p[1] / scale for p in bbox_pts]
                box = (
                    max(0, int(round(min(xs)))),
                    max(0, int(round(min(ys)))),
                    min(w, int(round(max(xs)))),
                    min(h, int(round(max(ys)))),
                )
                item = {
                    "bbox": box,
                    "plate_text": cleaned,
                    "raw_text": raw_txt.strip()[:24],
                    "status": "NOT_A_CAR_PLATE",
                    "det_conf": round(float(conf), 3),
                    "ocr_conf": round(float(conf), 3),
                    "matched_file": "",
                    "source_mode": "non_plate_text",
                    "reason": reason,
                    "confirmed": False,
                }
                self._last_non_plate_result = item
                self._non_plate_display_until = now + 2.0
                return item

        # Fallback: OpenCV text-region finder + fast-plate-ocr (works even if EasyOCR is unavailable)
        if self.plate_ocr is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Find compact high-contrast horizontal text bands via Sobel/Morphology
            grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            grad = cv2.convertScaleAbs(grad)
            grad = cv2.GaussianBlur(grad, (5, 5), 0)
            _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kx = max(15, w // 28)
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 5)))
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw < 60 or ch < 16 or cw > int(w * 0.92) or ch > int(h * 0.45):
                    continue
                ar = cw / float(max(ch, 1))
                if 2.0 <= ar <= 10.5:
                    candidates.append((cw * ch, x, y, cw, ch))
            candidates.sort(reverse=True)
            for _, x, y, cw, ch in candidates[:3]:
                pad_x = max(6, int(cw * 0.08))
                pad_y = max(6, int(ch * 0.25))
                rx1, ry1 = max(0, x - pad_x), max(0, y - pad_y)
                rx2, ry2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
                crop = frame[ry1:ry2, rx1:rx2]
                ocr_txt, ocr_conf, _ = self._ocr_plate_crop(crop)
                cleaned = normalize_plate_text(ocr_txt)
                digit_cnt = sum(c.isdigit() for c in cleaned)
                if ocr_conf >= 0.65 and len(cleaned) >= 4 and digit_cnt >= 2:
                    is_valid, _, reason = is_valid_car_plate(cleaned)
                    if not is_valid:
                        item = {
                            "bbox": (rx1, ry1, rx2, ry2),
                            "plate_text": cleaned,
                            "raw_text": cleaned,
                            "status": "NOT_A_CAR_PLATE",
                            "det_conf": round(ocr_conf, 3),
                            "ocr_conf": round(ocr_conf, 3),
                            "matched_file": "",
                            "source_mode": "non_plate_text",
                            "reason": reason,
                            "confirmed": False,
                        }
                        self._last_non_plate_result = item
                        self._non_plate_display_until = now + 2.0
                        return item

        self._last_non_plate_result = None
        return None

    def _detect_source_mode(self, frame: np.ndarray, plate_box: Tuple[int, int, int, int]) -> str:
        """Identifies whether the plate appears on a REAL_CAR or a MOBILE_SCREEN."""
        if self.obj_model is None:
            return "AUTO"
        try:
            res = self.obj_model(
                frame,
                classes=list(VEHICLE_CLASS_IDS) + [CELL_PHONE_CLASS_ID],
                conf=0.25,
                verbose=False,
            )
            if not res or res[0].boxes is None or len(res[0].boxes) == 0:
                return "AUTO"
            px = 0.5 * (plate_box[0] + plate_box[2])
            py = 0.5 * (plate_box[1] + plate_box[3])
            for bb, cls in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.cls.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = bb
                if x1 <= px <= x2 and y1 <= py <= y2:
                    return "MOBILE_SCREEN" if int(cls) == CELL_PHONE_CLASS_ID else "REAL_CAR"
        except Exception:
            pass
        return "AUTO"

    # ------------------------------------------------------------------
    # Main Frame Processing Interface
    # ------------------------------------------------------------------
    def detect(
        self,
        frame: np.ndarray,
        now: Optional[float] = None,
        check_non_plate: bool = True,
        **_: Any,
    ) -> Dict[str, Any]:
        t_now = time.monotonic() if now is None else float(now)
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "event_type": "LICENSE_PLATE",
                "detected": False,
                "suspicious": False,
                "confirmed": False,
                "confidence": 0.0,
                "status": "ERROR",
                "timestamp": t_now,
                "details": "invalid frame",
                "plates": [],
                "boxes": [],
                "involved_ids": [],
                "metrics": {},
                "error": "Invalid input frame",
            }

        if self.plate_det is None or self.plate_ocr is None:
            return {
                "event_type": "LICENSE_PLATE",
                "detected": False,
                "suspicious": False,
                "confirmed": False,
                "confidence": 0.0,
                "status": "ERROR",
                "timestamp": t_now,
                "details": "plate detector/OCR model not loaded",
                "plates": [],
                "boxes": [],
                "involved_ids": [],
                "metrics": {},
                "error": "plate detector/OCR model not loaded",
            }

        raw_boxes = self._detect_plate_boxes(frame)
        plates_out: List[Dict[str, Any]] = []
        boxes_out: List[Tuple[int, int, int, int]] = []
        any_confirmed = False
        any_plate_detected = False
        any_not_plate = False
        primary: Optional[Dict[str, Any]] = None
        max_conf = 0.0

        # Prune old OCR votes
        cutoff = t_now - self.vote_window_sec
        while self._vote_buffer.reads and self._vote_buffer.reads[0][0] < cutoff:
            self._vote_buffer.reads.popleft()

        for x1, y1, x2, y2, det_conf in raw_boxes:
            ocr_txt, ocr_conf, region, crop = self._best_ocr_for_box(frame, x1, y1, x2, y2, multi_pad=False)
            is_valid, clean_txt, reason = is_valid_car_plate(ocr_txt)
            boxes_out.append((x1, y1, x2, y2))

            if not is_valid:
                any_not_plate = True
                item = {
                    "bbox": (x1, y1, x2, y2),
                    "plate_text": clean_txt or "UNKNOWN",
                    "raw_text": ocr_txt,
                    "status": "NOT_A_CAR_PLATE",
                    "det_conf": round(det_conf, 3),
                    "ocr_conf": round(ocr_conf, 3),
                    "region": region,
                    "matched_file": "",
                    "source_mode": "plate_box_invalid",
                    "reason": reason,
                    "confirmed": False,
                }
                plates_out.append(item)
                if primary is None:
                    primary = item
                continue

            if ocr_conf < self.min_ocr_conf:
                continue

            # Temporal voting eliminates 1-frame blurry OCR misreads
            self._vote_buffer.reads.append((t_now, clean_txt, det_conf, ocr_conf))
            vote_counts = Counter(r[1] for r in self._vote_buffer.reads)
            voted_txt, voted_n = vote_counts.most_common(1)[0]

            stable = voted_n >= self.min_confirm_votes or (
                det_conf >= 0.70 and ocr_conf >= self.high_conf_single_read
            )

            plate_status = "PLATE_DETECTED"
            source_mode = self._detect_source_mode(frame, (x1, y1, x2, y2))

            last_t = self._last_alert_by_plate.get(voted_txt, -1e9)
            global_last = self._last_alert_by_plate.get("__GLOBAL__", -1e9)
            triggered = False
            if stable and (t_now - last_t) >= self.cooldown_sec and (t_now - global_last) >= 6.0:
                self._last_alert_by_plate[voted_txt] = t_now
                self._last_alert_by_plate["__GLOBAL__"] = t_now
                triggered = True
                self._display_until = t_now + 3.5

            comb_conf = round(float(np.clip(0.5 * det_conf + 0.5 * ocr_conf, 0.0, 0.99)), 3)
            item = {
                "bbox": (x1, y1, x2, y2),
                "plate_text": voted_txt,
                "status": plate_status,
                "det_conf": round(det_conf, 3),
                "ocr_conf": round(ocr_conf, 3),
                "region": region,
                "source_mode": source_mode,
                "votes": voted_n,
                "confidence": comb_conf,
                "confirmed": triggered,
            }
            plates_out.append(item)
            max_conf = max(max_conf, comb_conf)
            any_plate_detected = True

            if triggered:
                any_confirmed = True
                primary = item
                self._last_confirmed_item = item
            elif primary is None or primary.get("status") == "NOT_A_CAR_PLATE":
                primary = item

        # If NO valid car plate was detected, optionally check for random non-plate numbers
        if check_non_plate and not any_plate_detected and not any_not_plate:
            np_item = self._scan_non_plate_number(frame, t_now)
            if np_item is not None:
                any_not_plate = True
                plates_out.append(np_item)
                boxes_out.append(np_item["bbox"])
                primary = np_item
                np_key = f"NONPLATE:{np_item['plate_text']}"
                if (t_now - self._last_alert_by_plate.get(np_key, -1e9)) >= self.cooldown_sec:
                    self._last_alert_by_plate[np_key] = t_now
                    np_item["not_plate_logged"] = True

        # Determine overall module status
        if any_plate_detected:
            status = "PLATE_DETECTED"
        elif any_not_plate:
            status = "NOT_A_CAR_PLATE"
        elif t_now <= self._display_until and self._last_confirmed_item is not None:
            status = "PLATE_DETECTED"
        else:
            status = "NORMAL"

        details = ""
        if primary is not None:
            if primary["status"] == "PLATE_DETECTED":
                details = (
                    f"plate={primary['plate_text']};"
                    f"mode={primary['source_mode']};"
                    f"det={primary['det_conf']:.2f};ocr={primary['ocr_conf']:.2f}"
                )
            else:
                details = f"text={primary['plate_text']};status=NOT_A_CAR_PLATE;reason={primary.get('reason', '')}"

        return {
            "event_type": "LICENSE_PLATE",
            "detected": any_plate_detected or any_not_plate,
            "suspicious": False,
            "confirmed": any_confirmed,
            "plate_status": primary["status"] if primary is not None else status,
            "plate_text": primary["plate_text"] if primary is not None else "",
            "matched_file": "",
            "source_mode": primary.get("source_mode", "") if primary is not None else "",
            "confidence": round(max_conf, 3),
            "status": status,
            "timestamp": t_now,
            "details": details,
            "plates": plates_out,
            "boxes": boxes_out,
            "involved_ids": [],
            "metrics": {
                "plates_found": len(plates_out),
            },
            "error": None,
        }

    def annotate(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        if not result:
            return frame

        for item in result.get("plates", []):
            x1, y1, x2, y2 = item["bbox"]
            st = item["status"]
            txt = item.get("plate_text", "")

            if st == "PLATE_DETECTED":
                color = (0, 210, 80)
                lbl = f"LICENSE PLATE: {txt} ({item.get('ocr_conf', 0.0):.2f})"
            else:
                color = (0, 185, 255)
                lbl = f"NOT A CAR PLATE: {txt}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if st == "PLATE_DETECTED" else 2)
            pos_y = max(24, y1 - 10)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

        return frame

    def close(self) -> None:
        pass


LicensePlateMonitor = LicensePlateDetector


# ==============================================================================
# Standalone runner: `python license_plate_detector.py`
# Runs ONLY License Plate Detection + exact 10s MP4 clip + sound
# ==============================================================================
def run_standalone(source: Any = 0, camera_id: str = "CAM_01", display: bool = True) -> None:
    dataset_dir = DEFAULT_DATASET_DIR
    clips_dir = DEFAULT_CLIPS_DIR
    os.makedirs(clips_dir, exist_ok=True)

    obj_model = None
    yolo_path = os.path.join(BASE_DIR, "yolo26n.pt")
    if YOLO is not None and os.path.isfile(yolo_path):
        try:
            obj_model = YOLO(yolo_path)
        except Exception:
            obj_model = None

    detector = LicensePlateDetector(dataset_dir=dataset_dir, phone_model=obj_model)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    buf: Deque[Tuple[float, np.ndarray]] = deque()
    pre_sec, post_sec = 5.0, 5.0
    out_fps = 10.0
    active_rec: Optional[Dict[str, Any]] = None

    def _export_exact_10s_clip(frames_ts: List[Tuple[float, np.ndarray]], out_no_ext: str, t_det: float) -> str:
        if not frames_ts:
            return ""
        h, w = frames_ts[0][1].shape[:2]
        t_start = t_det - pre_sec
        total_out = int(round((pre_sec + post_sec) * out_fps))
        writer = None
        clip_path = f"{out_no_ext}.mp4"
        for codec, ext in (("mp4v", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")):
            cand = f"{out_no_ext}{ext}"
            wr = cv2.VideoWriter(cand, cv2.VideoWriter_fourcc(*codec), out_fps, (w, h))
            if wr.isOpened():
                writer, clip_path = wr, cand
                break
            try:
                wr.release()
            except Exception:
                pass
        if writer is None:
            print(f"[ERROR] Could not open VideoWriter for {clip_path}", flush=True)
            return ""

        ts_arr = [t for t, _ in frames_ts]
        idx = 0
        n = len(frames_ts)
        for k in range(total_out):
            target_t = t_start + (k / out_fps)
            while idx + 1 < n and abs(ts_arr[idx + 1] - target_t) <= abs(ts_arr[idx] - target_t):
                idx += 1
            f_out = frames_ts[idx][1]
            if f_out.shape[:2] != (h, w):
                f_out = cv2.resize(f_out, (w, h))
            writer.write(f_out)
        writer.release()
        return clip_path

    print("AlertEye License Plate Detector started | Press 'q' to quit.", flush=True)
    bad_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                bad_frames += 1
                if bad_frames >= (30 if isinstance(source, int) else 2):
                    break
                time.sleep(0.03)
                continue
            bad_frames = 0
            now = time.monotonic()
            orig = frame.copy()
            buf.append((now, orig))
            while buf and buf[0][0] < now - pre_sec - 0.5:
                buf.popleft()

            lp_res = detector.detect(orig, now=now)

            if active_rec is not None:
                active_rec["frames"].append((now, orig))
                if now >= active_rec["end_time"]:
                    _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
                    active_rec = None

            if lp_res["confirmed"]:
                plate_txt = lp_res["plate_text"]
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base = os.path.join(clips_dir, f"plate_{plate_txt}_{stamp}")
                expected_clip = f"{base}.mp4"
                if active_rec is None:
                    active_rec = {
                        "base": base,
                        "t_det": now,
                        "end_time": now + post_sec,
                        "label": f"PLATE: {plate_txt}",
                        "frames": [(t, bf) for t, bf in buf if t >= now - pre_sec],
                    }
                    rec_clip = expected_clip
                else:
                    rec_clip = f"{active_rec['base']}.mp4"

                rel_clip = os.path.relpath(rec_clip, BASE_DIR)
                print(f"[ALERT] License plate detected ({plate_txt}) | Clip: {rel_clip}", flush=True)
                _notify_plate_async("PLATE_DETECTED", plate_txt, "", rec_clip)
            else:
                pass

            if display:
                ann = orig.copy()
                detector.annotate(ann, lp_res)
                st = lp_res["status"]
                col = (
                    (0, 210, 80)
                    if st == "PLATE_DETECTED"
                    else ((0, 185, 255) if st == "NOT_A_CAR_PLATE" else (220, 220, 220))
                )
                cv2.rectangle(ann, (0, 0), (ann.shape[1], 36), (18, 18, 18), -1)
                cv2.putText(
                    ann,
                    f"AlertEye PLATE ONLY [{camera_id}] | {st}",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    col,
                    2,
                )
                if active_rec is not None:
                    rem = max(0.0, active_rec["end_time"] - now)
                    if int(now * 2) % 2 == 0:
                        cv2.circle(ann, (20, 56), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(ann, f"REC (10s): {active_rec['label']} (+{rem:.1f}s)", (35, 62),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(ann, "[q]/ESC Quit",
                            (max(180, ann.shape[1] - 125), ann.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.imshow("AlertEye - License Plate Detection Only", ann)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        if active_rec is not None:
            _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
        detector.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlertEye - Standalone License Plate Detection")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), video file path, or RTSP URL")
    parser.add_argument("--camera-id", default="CAM_01")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_standalone(source=src, camera_id=args.camera_id, display=not args.no_display)
