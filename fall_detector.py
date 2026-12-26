import argparse
import csv
import os
import platform
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

if platform.system() == "Windows":
    import winsound
else:
    winsound = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FALL_DATASET_DIR = os.path.join(BASE_DIR, "fall_dataset")
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# COCO 17 Pose keypoint indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


@dataclass
class KeypointPoseSample:
    t: float
    torso_angle_deg: float
    shoulder_center: Tuple[float, float]
    hip_center: Tuple[float, float]
    nose_pt: Optional[Tuple[float, float]]
    torso_len: float
    torso_dy_ratio: float
    bbox_w: float
    bbox_h: float
    bbox_cy: float
    aspect_ratio: float
    knee_ankle_y: Optional[float]
    min_req_conf: float
    mean_req_conf: float
    has_pose_torso: bool
    is_fall_cue_now: bool


@dataclass
class FallTrackState:
    last_seen: float = 0.0
    history: Deque[KeypointPoseSample] = field(default_factory=lambda: deque(maxlen=400))

    # Upright baseline learned when person is standing/upright with visible hips & shoulders
    baseline_height: Optional[float] = None
    baseline_width: Optional[float] = None
    baseline_aspect_ratio: Optional[float] = None
    baseline_hip_y: Optional[float] = None
    baseline_shoulder_y: Optional[float] = None
    baseline_nose_y: Optional[float] = None
    baseline_bbox_cy: Optional[float] = None
    baseline_ankle_y: Optional[float] = None
    baseline_torso_len: Optional[float] = None
    baseline_samples: int = 0

    # Fall transition & confirmation state
    fall_candidate_time: Optional[float] = None
    fall_peak_angle_delta: float = 0.0
    fall_shoulder_drop_norm: float = 0.0
    fall_hip_drop_norm: float = 0.0
    fall_reasons: List[str] = field(default_factory=list)
    confirm_window: Deque[Tuple[float, bool, float, List[str]]] = field(default_factory=lambda: deque(maxlen=400))

    last_alert_time: float = -1e9
    confirmed_display_until: float = -1e9
    last_confirmed_reasons: List[str] = field(default_factory=list)


def _reliable_midpoint(
    kp_xy: np.ndarray,
    kp_conf: Optional[np.ndarray],
    idx_a: int,
    idx_b: int,
    min_conf: float,
    require_both: bool = False,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """
    Computes midpoint of (idx_a, idx_b) from keypoints with confidence > min_conf.
    When `require_both=False`, falls back to the single visible keypoint so sideways
    falls (where the lower shoulder/hip is occluded by the body) are still detected.
    Returns None when neither keypoint is reliably visible (e.g. close-up webcam).
    """
    if kp_xy is None or len(kp_xy) <= max(idx_a, idx_b):
        return None
    if kp_conf is None or len(kp_conf) <= max(idx_a, idx_b):
        return None

    pts: List[Tuple[float, float]] = []
    confs: List[float] = []
    for idx in (idx_a, idx_b):
        c = float(kp_conf[idx])
        if c <= min_conf:
            continue
        x, y = float(kp_xy[idx][0]), float(kp_xy[idx][1])
        if x <= 0.0 and y <= 0.0:
            continue
        pts.append((x, y))
        confs.append(c)

    if require_both and len(pts) < 2:
        return None
    if not pts:
        return None

    mx = float(np.mean([p[0] for p in pts]))
    my = float(np.mean([p[1] for p in pts]))
    return ((mx, my), min(confs), float(np.mean(confs)))


def _reliable_point(
    kp_xy: np.ndarray,
    kp_conf: Optional[np.ndarray],
    idx: int,
    min_conf: float = 0.35,
) -> Optional[Tuple[float, float]]:
    if kp_xy is None or kp_conf is None or len(kp_xy) <= idx or len(kp_conf) <= idx:
        return None
    if float(kp_conf[idx]) <= min_conf:
        return None
    x, y = float(kp_xy[idx][0]), float(kp_xy[idx][1])
    if x <= 0.0 and y <= 0.0:
        return None
    return (x, y)


def _support_lower_y(
    kp_xy: np.ndarray,
    kp_conf: Optional[np.ndarray],
    min_conf: float = 0.30,
) -> Optional[float]:
    """Optional knee/ankle vertical ground-reference cue."""
    if kp_xy is None or kp_conf is None:
        return None
    ys: List[float] = []
    for idx in (LEFT_ANKLE, RIGHT_ANKLE):
        pt = _reliable_point(kp_xy, kp_conf, idx, min_conf)
        if pt is not None:
            ys.append(pt[1])
    if ys:
        return float(np.mean(ys))
    for idx in (LEFT_KNEE, RIGHT_KNEE):
        pt = _reliable_point(kp_xy, kp_conf, idx, min_conf)
        if pt is not None:
            ys.append(pt[1])
    return float(np.mean(ys)) if ys else None


def compute_hip_shoulder_angle(
    kp_xy: np.ndarray,
    kp_conf: Optional[np.ndarray] = None,
    min_conf: float = 0.42,
) -> Optional[Tuple[float, Tuple[int, int], Tuple[int, int]]]:
    """
    Computes torso angle (0 deg = upright, 90 deg = lying flat) from vertical using
    shoulders (5,6) and hips (11,12) with confidence > min_conf.
    """
    sh = _reliable_midpoint(kp_xy, kp_conf, LEFT_SHOULDER, RIGHT_SHOULDER, min_conf)
    hp = _reliable_midpoint(kp_xy, kp_conf, LEFT_HIP, RIGHT_HIP, min_conf)
    if sh is None or hp is None:
        return None
    (sx, sy), _, _ = sh
    (hx, hy), _, _ = hp
    vx = sx - hx
    vy = sy - hy
    norm = float(np.hypot(vx, vy))
    if norm < 1e-3:
        return None
    angle_deg = float(np.degrees(np.arccos(np.clip((-vy) / norm, -1.0, 1.0))))
    return angle_deg, (int(round(sx)), int(round(sy))), (int(round(hx)), int(round(hy)))


def _play_fall_alarm_sound() -> None:
    """Loud multi-tone alarm sound with safe Windows fallback."""
    if winsound is not None:
        played = False
        try:
            for freq, dur in ((1200, 220), (850, 200), (1300, 220), (850, 200), (1450, 320)):
                winsound.Beep(freq, dur)
                time.sleep(0.04)
            played = True
        except Exception:
            pass
        if not played:
            try:
                winsound.MessageBeep(winsound.MB_ICONHAND)
                time.sleep(0.25)
                winsound.MessageBeep(winsound.MB_ICONHAND)
            except Exception:
                print("\a", end="", flush=True)
    else:
        print("\a\a", end="", flush=True)


def _notify_fall_async(details: str, clip_path: str) -> None:
    def _toast() -> None:
        if platform.system() != "Windows":
            return
        safe_msg = f"Clip: {os.path.basename(clip_path) if clip_path else 'N/A'}".replace("'", "''")
        ps = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
            "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
            "$n = $t.GetElementsByTagName('text'); "
            "$n.Item(0).AppendChild($t.CreateTextNode('Fall detected')) > $null; "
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

    threading.Thread(target=_play_fall_alarm_sound, daemon=True).start()
    threading.Thread(target=_toast, daemon=True).start()


class FallDetector:
    """
    Multi-Method Real-Time Fall Detector (YOLO-Pose 17 keypoints + BBox Dynamics).

    Combines 4 complementary methods so real falls are caught from ANY camera angle:
      1. `TORSO_ANGLE`: Hip-to-shoulder waist angle change (angle >= 38 deg OR rapid
         >= 18 deg jump within ~2.0s reaching >= 35 deg). Catches sideways & bending falls.
      2. `HEAD_DROP`: Rapid downward drop of shoulder/nose center or sharp torso
         foreshortening. Catches falls straight TOWARD or AWAY from the camera where
         2D torso angle barely changes!
      3. `HORIZONTAL_BODY`: Shoulders and hips collapse near the same vertical level
         (torso_dy_ratio <= 0.52 / angle >= 55 deg) or shoulders drop near upright hip height.
      4. `BBOX_COLLAPSE`: Sudden body-height collapse + bounding-box widening (w/h jump)
         with downward center drop. Even works if keypoints briefly blur out mid-fall
         for a track that previously had an upright standing baseline!

    Close-up webcam protection:
      - Tracks that have NEVER had visible hips (e.g. face/shoulders at laptop desk)
        always return status `'uncertain'` and NEVER raise a false fall alarm.
    """

    def __init__(
        self,
        min_keypoint_conf: float = 0.42,
        upright_angle_deg: float = 30.0,
        waist_angle_deg: float = 48.0,
        min_angle_delta_deg: float = 18.0,
        waist_confirm_sec: float = 0.55,
        waist_grace_sec: float = 0.30,
        fallen_angle_deg: float = 55.0,
        sudden_window_sec: float = 2.0,
        min_shoulder_drop_norm: float = 0.14,
        min_hip_drop_norm: float = 0.06,
        min_head_drop_norm: float = 0.22,
        min_down_vel_norm: float = 0.42,
        torso_foreshorten_ratio: float = 0.62,
        max_torso_dy_ratio_fallen: float = 0.56,
        min_aspect_ratio_secondary: float = 0.90,
        bbox_collapse_ratio: float = 0.64,
        post_fall_confirm_sec: float = 1.2,
        min_stability_ratio: float = 0.62,
        cooldown_sec: float = 15.0,
        history_sec: float = 8.0,
        stale_track_sec: float = 8.0,
        allow_static_collapsed: bool = True,
        dataset_dir: Optional[str] = DEFAULT_FALL_DATASET_DIR,
        obj_model: Optional[object] = None,
        sim_embed_imgsz: int = 192,
        sim_feature_layer: int = 9,
        sim_min_pos: float = 0.16,
        sim_min_margin: float = 0.08,
        sim_ridge_thresh: float = 0.25,
        max_dataset_samples_per_class: int = 300,
        embed_batch_size: int = 32,
        **_: Any,
    ):
        self.min_keypoint_conf = float(min_keypoint_conf)
        self.upright_angle_deg = float(upright_angle_deg)
        self.waist_angle_deg = float(waist_angle_deg)
        self.min_angle_delta_deg = float(min_angle_delta_deg)
        self.waist_confirm_sec = float(waist_confirm_sec)
        self.waist_grace_sec = float(waist_grace_sec)
        self.fallen_angle_deg = float(fallen_angle_deg)
        self.sudden_window_sec = float(sudden_window_sec)
        self.min_shoulder_drop_norm = float(min_shoulder_drop_norm)
        self.min_hip_drop_norm = float(min_hip_drop_norm)
        self.min_head_drop_norm = float(min_head_drop_norm)
        self.min_down_vel_norm = float(min_down_vel_norm)
        self.torso_foreshorten_ratio = float(torso_foreshorten_ratio)
        self.max_torso_dy_ratio_fallen = float(max_torso_dy_ratio_fallen)
        self.min_aspect_ratio_secondary = float(min_aspect_ratio_secondary)
        self.bbox_collapse_ratio = float(bbox_collapse_ratio)
        self.post_fall_confirm_sec = float(post_fall_confirm_sec)
        self.min_stability_ratio = float(min_stability_ratio)
        self.cooldown_sec = float(cooldown_sec)
        self.history_sec = float(history_sec)
        self.stale_track_sec = float(stale_track_sec)
        self.allow_static_collapsed = bool(allow_static_collapsed)

        self.dataset_dir = os.path.abspath(dataset_dir) if dataset_dir else None
        self.obj_model = obj_model
        self.sim_embed_imgsz = int(sim_embed_imgsz)
        self.sim_feature_layer = int(sim_feature_layer)
        self.sim_min_pos = float(sim_min_pos)
        self.sim_min_margin = float(sim_min_margin)
        self.sim_ridge_thresh = float(sim_ridge_thresh)
        self.max_dataset_samples_per_class = int(max_dataset_samples_per_class)
        self.embed_batch_size = max(1, int(embed_batch_size))

        self._feat_store: Dict[str, Any] = {}
        self._hook_handle = None
        self._dataset_ready: bool = False
        self._emb_mean: Optional[np.ndarray] = None
        self._ridge_w: Optional[np.ndarray] = None
        self._pos_bank: Optional[np.ndarray] = None
        self._neg_bank: Optional[np.ndarray] = None
        self.dataset_pos_count: int = 0
        self.dataset_neg_count: int = 0

        self.states: Dict[int, FallTrackState] = {}

        if self.dataset_dir and self.obj_model is not None:
            self.load_reference_dataset(self.dataset_dir)

    # ------------------------------------------------------------------
    # Kaggle Fall Dataset Index (`fall_dataset/`)
    # Supports YOLO detection layout (`images/{train,val}` + `labels/{train,val}`,
    # class 0 = FALL, classes 1/2 = NOT FALL) AND simple `positive/` + `negative/`
    # ------------------------------------------------------------------
    @property
    def dataset_ready(self) -> bool:
        return self._dataset_ready

    def _attach_embed_hook(self) -> bool:
        if self.obj_model is None or torch is None:
            return False
        if self._hook_handle is not None:
            return True
        try:
            layer = self.obj_model.model.model[self.sim_feature_layer]

            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                self._feat_store["f"] = out.detach()

            self._hook_handle = layer.register_forward_hook(_hook)
            return True
        except Exception as exc:
            print(f"[WARN] FallDetector could not attach embedding hook: {exc}", flush=True)
            return False

    def _detach_embed_hook(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None

    def close(self) -> None:
        self._detach_embed_hook()
        self.states.clear()

    def _embed_batch(self, bgr_crops: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        if not bgr_crops or self.obj_model is None or torch is None or F is None:
            return [None] * len(bgr_crops)
        if not self._attach_embed_hook():
            return [None] * len(bgr_crops)
        out_embs: List[Optional[np.ndarray]] = [None] * len(bgr_crops)
        valid_indices: List[int] = []
        tensors: List[torch.Tensor] = []
        for idx, crop in enumerate(bgr_crops):
            if crop is None or crop.size == 0:
                continue
            try:
                img_r = cv2.resize(crop, (self.sim_embed_imgsz, self.sim_embed_imgsz), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
                tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
                valid_indices.append(idx)
            except Exception:
                continue
        if not tensors:
            return out_embs
        try:
            for start in range(0, len(tensors), self.embed_batch_size):
                batch_t = torch.stack(tensors[start:start + self.embed_batch_size], dim=0)
                self._feat_store.clear()
                with torch.no_grad():
                    self.obj_model.model(batch_t)
                fmap = self._feat_store.get("f")
                if fmap is None:
                    continue
                pooled = F.adaptive_avg_pool2d(fmap, (2, 2)).flatten(1).cpu().numpy().astype(np.float32)
                for j in range(pooled.shape[0]):
                    out_embs[valid_indices[start + j]] = pooled[j]
        except Exception as exc:
            print(f"[WARN] FallDetector batch embed failed: {exc}", flush=True)
        return out_embs

    @staticmethod
    def _collect_yolo_crops(dataset_dir: str) -> Tuple[List[np.ndarray], List[np.ndarray], int, int]:
        """Reads YOLO-format `images/{train,val}` + `labels/{train,val}` (cls 0=fall, cls 1/2=not-fall)."""
        pos_crops: List[np.ndarray] = []
        neg_crops: List[np.ndarray] = []
        pos_boxes, neg_boxes = 0, 0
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
                if not os.path.isfile(lp):
                    continue
                ip = os.path.join(img_dir, fn)
                img = cv2.imread(ip)
                if img is None or img.size == 0:
                    continue
                h, w = img.shape[:2]
                try:
                    with open(lp, "r", encoding="utf-8") as f:
                        lines = [ln.strip() for ln in f if ln.strip()]
                except OSError:
                    continue
                for ln in lines:
                    parts = ln.split()
                    if len(parts) < 5:
                        continue
                    try:
                        cls_id = int(float(parts[0]))
                        xc, yc, bw, bh = map(float, parts[1:5])
                    except ValueError:
                        continue
                    pad_x, pad_y = bw * 0.08, bh * 0.08
                    x1 = max(0, int(round((xc - bw * 0.5 - pad_x) * w)))
                    y1 = max(0, int(round((yc - bh * 0.5 - pad_y) * h)))
                    x2 = min(w, int(round((xc + bw * 0.5 + pad_x) * w)))
                    y2 = min(h, int(round((yc + bh * 0.5 + pad_y) * h)))
                    if (x2 - x1) < 20 or (y2 - y1) < 20:
                        continue
                    crop = img[y1:y2, x1:x2]
                    if cls_id == 0:
                        pos_crops.append(crop)
                        pos_boxes += 1
                    else:
                        neg_crops.append(crop)
                        neg_boxes += 1
        return pos_crops, neg_crops, pos_boxes, neg_boxes

    @staticmethod
    def _dataset_signature(dataset_dir: str, imgsz: int, layer: int, max_per_cls: int) -> str:
        parts = [f"f_v1|sz={imgsz}|ly={layer}|mpc={max_per_cls}"]
        for sub in (
            os.path.join("images", "train"),
            os.path.join("images", "val"),
            os.path.join("labels", "train"),
            os.path.join("labels", "val"),
            "positive",
            "negative",
        ):
            d = os.path.join(dataset_dir, sub)
            if not os.path.isdir(d):
                continue
            files = sorted(os.listdir(d))
            parts.append(f"{sub}={len(files)}")
            if files:
                for fn in (files[0], files[len(files) // 2], files[-1]):
                    try:
                        st = os.stat(os.path.join(d, fn))
                        parts.append(f"{fn}:{st.st_size}:{int(st.st_mtime)}")
                    except OSError:
                        pass
        return "|".join(parts)

    def _fit_similarity(self, raw_pos: List[np.ndarray], raw_neg: List[np.ndarray]) -> None:
        if not raw_pos:
            self._dataset_ready = False
            return
        pos_mat = np.stack(raw_pos, axis=0).astype(np.float32)
        neg_mat = np.stack(raw_neg, axis=0).astype(np.float32) if raw_neg else None
        all_mat = np.concatenate([pos_mat, neg_mat], axis=0) if neg_mat is not None else pos_mat
        mu = all_mat.mean(axis=0).astype(np.float32)

        def _norm(mat: np.ndarray) -> np.ndarray:
            c = mat - mu
            return (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

        pos_n = _norm(pos_mat)
        neg_n = _norm(neg_mat) if neg_mat is not None else None
        self._emb_mean = mu

        def _compact(mat: np.ndarray, cap: int = 160) -> np.ndarray:
            if len(mat) <= cap:
                return mat
            idxs = np.linspace(0, len(mat) - 1, num=cap).astype(int)
            return mat[idxs]

        self._pos_bank = _compact(pos_n, 160)
        self._neg_bank = _compact(neg_n, 160) if neg_n is not None else None

        if neg_n is not None and len(neg_n) >= 1:
            X = np.concatenate([pos_n, neg_n], axis=0)
            y = np.concatenate([np.ones(len(pos_n), dtype=np.float32), -np.ones(len(neg_n), dtype=np.float32)])
            n_pos, n_neg = float(len(pos_n)), float(len(neg_n))
            w_diag = np.array([1.0 / n_pos] * len(pos_n) + [1.0 / n_neg] * len(neg_n), dtype=np.float32)
            w_diag *= (n_pos + n_neg) * 0.5
            sw = np.sqrt(w_diag)
            Xw = X * sw[:, None]
            yw = y * sw
            dim = Xw.shape[1]
            if len(X) > dim:
                A = (Xw.T @ Xw) + 2.5 * np.eye(dim, dtype=np.float32)
                self._ridge_w = np.linalg.solve(A, Xw.T @ yw).astype(np.float32)
            else:
                K = (Xw @ Xw.T) + 2.5 * np.eye(len(X), dtype=np.float32)
                alpha = np.linalg.solve(K, yw)
                self._ridge_w = (Xw.T @ alpha).astype(np.float32)
        else:
            proto = pos_n.mean(axis=0)
            self._ridge_w = (proto / (np.linalg.norm(proto) + 1e-8)).astype(np.float32)
        self._dataset_ready = True

    def load_reference_dataset(self, dataset_dir: str) -> None:
        if not dataset_dir or not os.path.isdir(dataset_dir) or self.obj_model is None or torch is None:
            self._dataset_ready = False
            return

        cache_path = os.path.join(dataset_dir, ".fall_cache.npz")
        sig = self._dataset_signature(
            dataset_dir, self.sim_embed_imgsz, self.sim_feature_layer, self.max_dataset_samples_per_class
        )
        if os.path.isfile(cache_path):
            try:
                data = np.load(cache_path, allow_pickle=False)
                if str(data["signature"].item()) == sig:
                    self._emb_mean = data["emb_mean"].astype(np.float32)
                    self._ridge_w = data["ridge_w"].astype(np.float32)
                    self._pos_bank = data["pos_bank"].astype(np.float32)
                    self._neg_bank = (
                        data["neg_bank"].astype(np.float32)
                        if "neg_bank" in data and data["neg_bank"].size > 0
                        else None
                    )
                    self.dataset_pos_count = int(data["pos_count"].item())
                    self.dataset_neg_count = int(data["neg_count"].item())
                    self._dataset_ready = True
                    return
            except Exception:
                pass

        pos_crops, neg_crops, pos_n, neg_n = self._collect_yolo_crops(dataset_dir)
        # Also support optional simple positive/ and negative/ folders if present
        for label, target in (("positive", pos_crops), ("negative", neg_crops)):
            sub = os.path.join(dataset_dir, label)
            if os.path.isdir(sub):
                for fn in sorted(os.listdir(sub)):
                    if fn.lower().endswith(SUPPORTED_IMAGE_EXTS):
                        img = cv2.imread(os.path.join(sub, fn))
                        if img is not None and img.size > 0:
                            target.append(img)
                            if label == "positive":
                                pos_n += 1
                            else:
                                neg_n += 1

        self.dataset_pos_count = pos_n
        self.dataset_neg_count = neg_n
        if not pos_crops:
            self._dataset_ready = False
            return

        if len(pos_crops) > self.max_dataset_samples_per_class:
            idxs = np.linspace(0, len(pos_crops) - 1, num=self.max_dataset_samples_per_class).astype(int)
            pos_crops = [pos_crops[int(i)] for i in idxs]
        if len(neg_crops) > self.max_dataset_samples_per_class:
            idxs = np.linspace(0, len(neg_crops) - 1, num=self.max_dataset_samples_per_class).astype(int)
            neg_crops = [neg_crops[int(i)] for i in idxs]

        def _embed_with_flips(crops: List[np.ndarray]) -> List[np.ndarray]:
            aug: List[np.ndarray] = []
            for c in crops:
                aug.append(c)
                aug.append(cv2.flip(c, 1))
            embs: List[np.ndarray] = []
            chunk = max(self.embed_batch_size * 4, 64)
            for s in range(0, len(aug), chunk):
                for e in self._embed_batch(aug[s:s + chunk]):
                    if e is not None:
                        embs.append(e)
            return embs

        raw_pos = _embed_with_flips(pos_crops)
        raw_neg = _embed_with_flips(neg_crops)
        self._fit_similarity(raw_pos, raw_neg)
        if self._dataset_ready:
            try:
                np.savez_compressed(
                    cache_path,
                    signature=np.array(sig),
                    emb_mean=self._emb_mean,
                    ridge_w=self._ridge_w,
                    pos_bank=self._pos_bank,
                    neg_bank=self._neg_bank if self._neg_bank is not None else np.empty((0, 1), dtype=np.float32),
                    pos_count=np.array(self.dataset_pos_count),
                    neg_count=np.array(self.dataset_neg_count),
                )
            except Exception:
                pass

    def _score_crop_dataset_sim(self, bgr_crop: np.ndarray) -> Tuple[bool, float]:
        if not self._dataset_ready or self._emb_mean is None or self._pos_bank is None:
            return False, 0.0
        embs = self._embed_batch([bgr_crop])
        emb = embs[0] if embs else None
        if emb is None:
            return False, 0.0
        u = emb - self._emb_mean
        u = u / (float(np.linalg.norm(u)) + 1e-8)
        max_pos = float(np.max(self._pos_bank @ u))
        if self._neg_bank is not None and len(self._neg_bank) > 0:
            max_neg = float(np.max(self._neg_bank @ u))
            margin = max_pos - max_neg
            ridge = float(np.dot(self._ridge_w, u)) if self._ridge_w is not None else margin
            conf = float(np.clip(0.5 + 0.5 * ridge, 0.0, 0.98))
            hit = max_pos >= self.sim_min_pos and margin >= self.sim_min_margin and ridge >= self.sim_ridge_thresh
            return hit, conf
        return max_pos >= max(0.35, self.sim_min_pos), float(np.clip(max_pos, 0.0, 0.95))

    def _prune(self, now: float) -> None:
        cutoff = now - self.history_sec
        stale_ids: List[int] = []
        for tid, st in self.states.items():
            if (now - st.last_seen) > self.stale_track_sec:
                stale_ids.append(tid)
                continue
            while st.history and st.history[0].t < cutoff:
                st.history.popleft()
            if st.fall_candidate_time is not None:
                c_cut = st.fall_candidate_time - 0.5
                while st.confirm_window and st.confirm_window[0][0] < c_cut:
                    st.confirm_window.popleft()
        for tid in stale_ids:
            del self.states[tid]

    def _update_baseline(self, st: FallTrackState, sample: KeypointPoseSample) -> None:
        if not sample.has_pose_torso:
            return
        if sample.torso_angle_deg >= 28.0 or sample.aspect_ratio >= 0.82 or sample.bbox_h < 60.0:
            return
        if st.baseline_height is None:
            st.baseline_height = sample.bbox_h
            st.baseline_width = sample.bbox_w
            st.baseline_aspect_ratio = sample.aspect_ratio
            st.baseline_hip_y = sample.hip_center[1]
            st.baseline_shoulder_y = sample.shoulder_center[1]
            st.baseline_nose_y = sample.nose_pt[1] if sample.nose_pt is not None else None
            st.baseline_bbox_cy = sample.bbox_cy
            st.baseline_ankle_y = sample.knee_ankle_y
            st.baseline_torso_len = sample.torso_len
            st.baseline_samples = 1
        else:
            alpha = 0.05 if st.baseline_samples >= 10 else 0.22
            st.baseline_height = (1.0 - alpha) * st.baseline_height + alpha * sample.bbox_h
            st.baseline_width = (1.0 - alpha) * st.baseline_width + alpha * sample.bbox_w
            st.baseline_aspect_ratio = (1.0 - alpha) * st.baseline_aspect_ratio + alpha * sample.aspect_ratio
            st.baseline_hip_y = (1.0 - alpha) * st.baseline_hip_y + alpha * sample.hip_center[1]
            st.baseline_shoulder_y = (1.0 - alpha) * st.baseline_shoulder_y + alpha * sample.shoulder_center[1]
            st.baseline_bbox_cy = (1.0 - alpha) * st.baseline_bbox_cy + alpha * sample.bbox_cy
            st.baseline_torso_len = (1.0 - alpha) * st.baseline_torso_len + alpha * sample.torso_len
            if sample.nose_pt is not None:
                if st.baseline_nose_y is None:
                    st.baseline_nose_y = sample.nose_pt[1]
                else:
                    st.baseline_nose_y = (1.0 - alpha) * st.baseline_nose_y + alpha * sample.nose_pt[1]
            if sample.knee_ankle_y is not None:
                if st.baseline_ankle_y is None:
                    st.baseline_ankle_y = sample.knee_ankle_y
                else:
                    st.baseline_ankle_y = (1.0 - alpha) * st.baseline_ankle_y + alpha * sample.knee_ankle_y
            st.baseline_samples += 1

    def _evaluate_fall_methods(
        self,
        st: FallTrackState,
        cur: KeypointPoseSample,
    ) -> Tuple[List[str], float, float, float, float, float]:
        """
        Evaluates all 4 complementary fall methods on the current sample.
        Returns: (reasons, angle_change_1s, max_angle_rise, s_drop_norm, h_drop_norm, down_vel_norm)
        """
        reasons: List[str] = []
        ref_h = max(st.baseline_height or (cur.torso_len * 2.8 if cur.has_pose_torso else cur.bbox_h), 60.0)

        angle_change_1s = 0.0
        max_angle_rise = 0.0
        max_s_drop = 0.0
        max_h_drop = 0.0
        max_head_drop = 0.0
        max_down_vel = 0.0
        sudden_drop_angle_hit = False

        for past in st.history:
            if past is cur:
                continue
            dt = cur.t - past.t
            if dt < 0.05 or dt > self.sudden_window_sec:
                continue

            if cur.has_pose_torso and past.has_pose_torso:
                rise = cur.torso_angle_deg - past.torso_angle_deg
                if rise > max_angle_rise:
                    max_angle_rise = rise
                if 0.55 <= dt <= 1.35:
                    angle_change_1s = rise

                s_drop = (cur.shoulder_center[1] - past.shoulder_center[1]) / ref_h
                h_drop = (cur.hip_center[1] - past.hip_center[1]) / ref_h
                if s_drop > max_s_drop:
                    max_s_drop = s_drop
                if h_drop > max_h_drop:
                    max_h_drop = h_drop

                s_vel = s_drop / dt
                if s_vel > max_down_vel:
                    max_down_vel = s_vel

                if cur.nose_pt is not None and past.nose_pt is not None:
                    n_drop = (cur.nose_pt[1] - past.nose_pt[1]) / ref_h
                    if n_drop > max_head_drop:
                        max_head_drop = n_drop

                if (
                    past.torso_angle_deg < self.upright_angle_deg
                    and cur.torso_angle_deg >= self.fallen_angle_deg
                    and s_drop >= self.min_shoulder_drop_norm
                    and h_drop >= self.min_hip_drop_norm
                ):
                    sudden_drop_angle_hit = True
            else:
                cy_drop = (cur.bbox_cy - past.bbox_cy) / ref_h
                if cy_drop > 0.0:
                    max_down_vel = max(max_down_vel, cy_drop / dt)

        # Also compare against upright baseline (helps when transition spans > 2s or on slow CPU FPS)
        base_s_drop = (
            (cur.shoulder_center[1] - st.baseline_shoulder_y) / ref_h
            if (cur.has_pose_torso and st.baseline_shoulder_y is not None)
            else 0.0
        )
        base_h_drop = (
            (cur.hip_center[1] - st.baseline_hip_y) / ref_h
            if (cur.has_pose_torso and st.baseline_hip_y is not None)
            else 0.0
        )
        base_head_drop = (
            (cur.nose_pt[1] - st.baseline_nose_y) / ref_h
            if (cur.nose_pt is not None and st.baseline_nose_y is not None)
            else 0.0
        )
        best_s_drop = max(max_s_drop, base_s_drop)
        best_h_drop = max(max_h_drop, base_h_drop)
        best_head_drop = max(max_head_drop, base_head_drop)

        foreshortened = (
            cur.has_pose_torso
            and st.baseline_torso_len is not None
            and st.baseline_torso_len >= 25.0
            and (cur.torso_len / st.baseline_torso_len) <= self.torso_foreshorten_ratio
        )
        # Anti-sitting / vertical-translation guard:
        # Sitting down smoothly in a chair (or camera/phone shifting down) drops shoulders and hips
        # together while keeping the torso upright, narrow, and un-foreshortened.
        shoulders_faster_than_hips = (best_s_drop - best_h_drop) >= 0.14
        is_upright_chair_sit = (
            cur.has_pose_torso
            and cur.torso_angle_deg < 30.0
            and cur.aspect_ratio < 0.88
            and (not foreshortened)
            and (not shoulders_faster_than_hips)
        )

        # Method 1: Hip-to-shoulder waist angle change (`TORSO_ANGLE`)
        if cur.has_pose_torso:
            if (
                cur.torso_angle_deg >= self.waist_angle_deg
                or (
                    max_angle_rise >= self.min_angle_delta_deg
                    and cur.torso_angle_deg >= 40.0
                    and (best_s_drop >= 0.05 or cur.aspect_ratio >= 0.88)
                )
                or sudden_drop_angle_hit
            ):
                reasons.append("TORSO_ANGLE")

        # Method 2: Rapid head/shoulder downward drop or torso foreshortening (`HEAD_DROP`)
        # Catches forward/backward falls straight toward/away from the camera — ignores upright chair sitting!
        if cur.has_pose_torso and not is_upright_chair_sit:
            shoulder_dropped_hard = best_s_drop >= (self.min_shoulder_drop_norm * 1.65)
            head_dropped_hard = best_head_drop >= self.min_head_drop_norm
            fast_down = max_down_vel >= self.min_down_vel_norm and best_s_drop >= 0.16
            tilt_or_collapse = (
                foreshortened
                or cur.torso_angle_deg >= 32.0
                or cur.aspect_ratio >= 0.90
                or shoulders_faster_than_hips
            )
            if tilt_or_collapse and (
                (shoulder_dropped_hard and (head_dropped_hard or foreshortened or best_h_drop >= 0.10))
                or (fast_down and (foreshortened or head_dropped_hard or cur.torso_angle_deg >= 32.0))
            ):
                reasons.append("HEAD_DROP")

        # Method 3: Shoulders & hips collapsed/horizontal near ground or knee level (`HORIZONTAL_BODY`)
        if cur.has_pose_torso and not is_upright_chair_sit:
            horizontal_torso = (
                cur.torso_angle_deg >= self.fallen_angle_deg
                and cur.torso_dy_ratio <= self.max_torso_dy_ratio_fallen
            )
            shoulder_near_upright_hip = (
                st.baseline_hip_y is not None
                and st.baseline_height is not None
                and cur.shoulder_center[1] >= (st.baseline_hip_y - 0.08 * st.baseline_height)
            )
            strongly_flat = (
                self.allow_static_collapsed
                and cur.torso_angle_deg >= 62.0
                and cur.torso_dy_ratio <= 0.45
                and cur.aspect_ratio >= 1.20
            )
            non_upright_collapse = (
                cur.torso_angle_deg >= 38.0
                or cur.aspect_ratio >= 0.90
                or cur.torso_dy_ratio <= 0.72
                or foreshortened
            )
            if strongly_flat or (horizontal_torso and (cur.aspect_ratio >= self.min_aspect_ratio_secondary or shoulder_near_upright_hip)):
                reasons.append("HORIZONTAL_BODY")
            elif shoulder_near_upright_hip and non_upright_collapse and (best_s_drop >= 0.22):
                reasons.append("HORIZONTAL_BODY")

        # Method 4: Body bounding-box collapse + widening (`BBOX_COLLAPSE`)
        # Even catches fast blurry falls where keypoints briefly drop out after an upright baseline!
        if st.baseline_height is not None and st.baseline_bbox_cy is not None and st.baseline_aspect_ratio is not None:
            height_ratio = cur.bbox_h / max(st.baseline_height, 1.0)
            cy_drop_ratio = (cur.bbox_cy - st.baseline_bbox_cy) / max(st.baseline_height, 1.0)
            ar_jump = cur.aspect_ratio / max(st.baseline_aspect_ratio, 0.2)
            widened = cur.aspect_ratio >= 0.95 or ar_jump >= 1.45
            if height_ratio <= self.bbox_collapse_ratio and cy_drop_ratio >= 0.12 and widened:
                reasons.append("BBOX_COLLAPSE")

        return (
            reasons,
            float(angle_change_1s),
            float(max_angle_rise),
            float(best_s_drop),
            float(best_h_drop),
            float(max_down_vel),
        )

    def _build_angle_graph(self, st: FallTrackState, now: float, span_sec: float = 5.0) -> List[Dict[str, float]]:
        cutoff = now - span_sec
        pts = [
            {"dt": round(s.t - now, 2), "angle_deg": round(s.torso_angle_deg, 1)}
            for s in st.history
            if s.t >= cutoff and s.has_pose_torso
        ]
        if len(pts) > 25:
            step = max(1, len(pts) // 25)
            pts = pts[::step]
        return pts

    def detect(
        self,
        frame: np.ndarray,
        now: Optional[float] = None,
        pose_tracks: Optional[List[Dict[str, Any]]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        t_now = time.monotonic() if now is None else float(now)
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "event_type": "FALL",
                "detected": False,
                "suspicious": False,
                "confirmed": False,
                "confidence": 0.0,
                "status": "ERROR",
                "timestamp": t_now,
                "details": "invalid frame",
                "persons": [],
                "boxes": [],
                "keypoints": [],
                "annotations": [],
                "involved_ids": [],
                "torso_angle_graph": [],
                "reasons": [],
                "metrics": {},
                "error": "Invalid input frame",
            }

        tracks = pose_tracks if pose_tracks is not None else []
        persons: List[Dict[str, Any]] = []
        boxes: List[Tuple[int, int, int, int]] = []
        annotations: List[Dict[str, Any]] = []
        involved_ids: List[int] = []

        any_confirmed = False
        any_display_confirmed = False
        any_confirming = False
        any_uncertain = False
        max_conf = 0.0
        primary: Optional[Dict[str, Any]] = None

        for tr in tracks:
            tid = int(tr["track_id"])
            bbox = tr.get("bbox")
            kp_xy = tr.get("keypoints")
            kp_conf = tr.get("keypoints_conf")
            if bbox is None:
                continue

            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            bbox_cy = 0.5 * (y1 + y2)
            aspect_ratio = bw / bh
            bbox_int = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))

            st = self.states.setdefault(tid, FallTrackState(last_seen=t_now))
            st.last_seen = t_now

            sh = _reliable_midpoint(kp_xy, kp_conf, LEFT_SHOULDER, RIGHT_SHOULDER, self.min_keypoint_conf)
            hp = _reliable_midpoint(kp_xy, kp_conf, LEFT_HIP, RIGHT_HIP, self.min_keypoint_conf)
            nose_pt = _reliable_point(kp_xy, kp_conf, NOSE, min_conf=0.35)
            knee_ankle_y = _support_lower_y(kp_xy, kp_conf, min_conf=0.30)

            has_pose_torso = sh is not None and hp is not None
            has_established_baseline = st.baseline_height is not None and st.baseline_samples >= 2

            # Close-up webcam safety gate: if hips are NOT visible AND this person never stood upright
            # in front of the camera, return 'uncertain' and NEVER raise a false alarm!
            if not has_pose_torso and not has_established_baseline:
                any_uncertain = True
                if st.fall_candidate_time is not None:
                    st.confirm_window.append((t_now, False, 0.0, []))
                persons.append(
                    {
                        "track_id": tid,
                        "bbox": bbox_int,
                        "keypoints": kp_xy,
                        "keypoints_conf": kp_conf,
                        "status": "uncertain",
                        "confidence": 0.0,
                        "torso_angle_deg": None,
                        "torso_angle_change_deg": None,
                        "shoulder_center": None,
                        "hip_center": None,
                        "reasons": [],
                        "confirmed": False,
                        "display_confirmed": t_now <= st.confirmed_display_until,
                        "post_fall_elapsed": 0.0,
                        "stability_ratio": 0.0,
                    }
                )
                boxes.append(bbox_int)
                continue

            if has_pose_torso:
                (sx, sy), sh_min_c, sh_mean_c = sh
                (hx, hy), hp_min_c, hp_mean_c = hp
                vx, vy = sx - hx, sy - hy
                torso_len = float(np.hypot(vx, vy))
                if torso_len < 1e-3:
                    any_uncertain = True
                    continue
                torso_angle = float(np.degrees(np.arccos(np.clip((-vy) / torso_len, -1.0, 1.0))))
                torso_dy_ratio = abs(vy) / torso_len
                min_req_c = min(sh_min_c, hp_min_c)
                mean_req_c = 0.5 * (sh_mean_c + hp_mean_c)
                sc_tuple = (sx, sy)
                hc_tuple = (hx, hy)
            else:
                # Temporary blur/occlusion mid-fall after upright baseline was already learned:
                # rely strictly on Method 4 (`BBOX_COLLAPSE`)
                torso_angle = 0.0
                torso_len = 0.0
                torso_dy_ratio = 1.0
                min_req_c = 0.55
                mean_req_c = 0.60
                sc_tuple = (0.5 * (x1 + x2), y1 + 0.25 * bh)
                hc_tuple = (0.5 * (x1 + x2), y1 + 0.60 * bh)

            sample = KeypointPoseSample(
                t=t_now,
                torso_angle_deg=torso_angle,
                shoulder_center=sc_tuple,
                hip_center=hc_tuple,
                nose_pt=nose_pt,
                torso_len=torso_len,
                torso_dy_ratio=torso_dy_ratio,
                bbox_w=bw,
                bbox_h=bh,
                bbox_cy=bbox_cy,
                aspect_ratio=aspect_ratio,
                knee_ankle_y=knee_ankle_y,
                min_req_conf=min_req_c,
                mean_req_conf=mean_req_c,
                has_pose_torso=has_pose_torso,
                is_fall_cue_now=False,
            )
            st.history.append(sample)
            self._update_baseline(st, sample)

            reasons, angle_change_1s, max_angle_rise, s_drop, h_drop, down_vel = self._evaluate_fall_methods(st, sample)

            # Method 5: Optional Kaggle `fall_dataset` visual classifier (`DATASET_SIM`)
            # Never fires alone on an upright seated person — requires non-upright posture
            # (wide/collapsed box or bent torso >= 42 deg) OR an existing fall method signal.
            dataset_fall_conf = 0.0
            if self._dataset_ready and (
                len(reasons) > 0
                or aspect_ratio >= 0.95
                or (has_pose_torso and torso_angle >= 42.0)
            ):
                fh, fw = frame.shape[:2]
                px_pad = max(4, int(round(bw * 0.08)))
                py_pad = max(4, int(round(bh * 0.08)))
                cx1, cy1 = max(0, bbox_int[0] - px_pad), max(0, bbox_int[1] - py_pad)
                cx2, cy2 = min(fw, bbox_int[2] + px_pad), min(fh, bbox_int[3] + py_pad)
                if (cx2 - cx1) >= 24 and (cy2 - cy1) >= 24:
                    ds_hit, ds_conf = self._score_crop_dataset_sim(frame[cy1:cy2, cx1:cx2])
                    if ds_hit and (len(reasons) > 0 or (ds_conf >= 0.72 and (aspect_ratio >= 1.05 or (has_pose_torso and torso_angle >= 45.0)))):
                        dataset_fall_conf = ds_conf
                        if "DATASET_SIM" not in reasons:
                            reasons.append("DATASET_SIM")

            fall_cue_now = len(reasons) > 0
            sample.is_fall_cue_now = fall_cue_now

            if fall_cue_now:
                if st.fall_candidate_time is None:
                    st.fall_candidate_time = t_now
                    st.fall_peak_angle_delta = max_angle_rise
                    st.fall_shoulder_drop_norm = s_drop
                    st.fall_hip_drop_norm = h_drop
                    st.fall_reasons = list(reasons)
                    st.confirm_window.clear()
                else:
                    st.fall_peak_angle_delta = max(st.fall_peak_angle_delta, max_angle_rise)
                    st.fall_shoulder_drop_norm = max(st.fall_shoulder_drop_norm, s_drop)
                    st.fall_hip_drop_norm = max(st.fall_hip_drop_norm, h_drop)
                    st.fall_reasons = sorted(set(st.fall_reasons) | set(reasons))

            post_fall_elapsed = 0.0
            stability_ratio = 0.0
            triggered = False

            if st.fall_candidate_time is not None:
                st.confirm_window.append((t_now, fall_cue_now, mean_req_c, reasons))
                post_fall_elapsed = t_now - st.fall_candidate_time

                total_f = len(st.confirm_window)
                ok_f = sum(1 for _, ok_flag, _, _ in st.confirm_window if ok_flag)
                stability_ratio = ok_f / float(max(total_f, 1))
                last_ok_t = max((ts for ts, ok_flag, _, _ in st.confirm_window if ok_flag), default=st.fall_candidate_time)

                # Faster confirmation when multiple methods agree or waist-angle jump is clear;
                # slightly longer confirmation (1.2s) for static lying-only detections.
                fast_methods = {"TORSO_ANGLE", "HEAD_DROP", "BBOX_COLLAPSE"}
                is_dynamic = bool(set(st.fall_reasons) & fast_methods) or len(st.fall_reasons) >= 2
                req_confirm_sec = self.waist_confirm_sec if is_dynamic else self.post_fall_confirm_sec

                if (t_now - last_ok_t) > self.waist_grace_sec and (not has_pose_torso or torso_angle < (self.upright_angle_deg - 2.0)):
                    st.fall_candidate_time = None
                    st.confirm_window.clear()
                    st.fall_reasons.clear()
                    post_fall_elapsed = 0.0
                elif post_fall_elapsed >= req_confirm_sec:
                    if stability_ratio >= self.min_stability_ratio and (t_now - st.last_alert_time) >= self.cooldown_sec:
                        st.last_alert_time = t_now
                        st.confirmed_display_until = t_now + 3.5
                        st.last_confirmed_reasons = list(st.fall_reasons)
                        triggered = True
                    st.fall_candidate_time = None
                    st.confirm_window.clear()
                    if not triggered:
                        st.fall_reasons.clear()

            display_confirmed = triggered or (t_now <= st.confirmed_display_until)
            confirming = st.fall_candidate_time is not None

            if display_confirmed:
                p_status = "CONFIRMED"
                active_reasons = st.last_confirmed_reasons or st.fall_reasons
                method_bonus = min(0.18, 0.06 * max(0, len(active_reasons) - 1))
                p_conf = round(float(np.clip(0.45 * stability_ratio + 0.45 * mean_req_c + method_bonus, 0.72, 0.99)), 3)
                any_display_confirmed = True
                involved_ids.append(tid)
            elif confirming:
                p_status = "CONFIRMING"
                active_reasons = list(st.fall_reasons)
                p_conf = round(
                    float(
                        np.clip(
                            0.40 * stability_ratio
                            + 0.35 * mean_req_c
                            + 0.25 * (post_fall_elapsed / max(self.waist_confirm_sec, 0.1)),
                            0.0,
                            0.95,
                        )
                    ),
                    3,
                )
                any_confirming = True
                involved_ids.append(tid)
            else:
                p_status = "NORMAL"
                active_reasons = []
                p_conf = round(mean_req_c, 3)

            angle_graph = self._build_angle_graph(st, t_now, span_sec=5.0)
            p_entry = {
                "track_id": tid,
                "bbox": bbox_int,
                "keypoints": kp_xy,
                "keypoints_conf": kp_conf,
                "shoulder_center": (int(round(sc_tuple[0])), int(round(sc_tuple[1]))) if has_pose_torso else None,
                "hip_center": (int(round(hc_tuple[0])), int(round(hc_tuple[1]))) if has_pose_torso else None,
                "nose_pt": (int(round(nose_pt[0])), int(round(nose_pt[1]))) if nose_pt is not None else None,
                "knee_ankle_y": int(round(knee_ankle_y)) if knee_ankle_y is not None else None,
                "torso_angle_deg": round(torso_angle, 1) if has_pose_torso else None,
                "torso_angle_change_deg": round(angle_change_1s, 1),
                "shoulder_drop_norm": round(st.fall_shoulder_drop_norm, 2),
                "hip_drop_norm": round(st.fall_hip_drop_norm, 2),
                "down_vel_norm": round(down_vel, 2),
                "aspect_ratio": round(aspect_ratio, 2),
                "post_fall_elapsed": round(post_fall_elapsed, 2),
                "stability_ratio": round(stability_ratio, 2),
                "reasons": active_reasons,
                "torso_angle_graph": angle_graph,
                "confirmed": triggered,
                "display_confirmed": display_confirmed,
                "confidence": p_conf,
                "status": p_status,
            }
            persons.append(p_entry)
            boxes.append(bbox_int)
            max_conf = max(max_conf, p_conf)

            if triggered:
                any_confirmed = True
                primary = p_entry
            elif confirming and primary is None:
                primary = p_entry
            elif p_status != "NORMAL" and primary is None:
                primary = p_entry

            if p_status in ("CONFIRMED", "CONFIRMING"):
                annotations.append(
                    {
                        "track_id": tid,
                        "bbox": bbox_int,
                        "label": f"ID {tid} | FALL {p_status}",
                        "reasons": active_reasons,
                        "status": p_status,
                    }
                )

        self._prune(t_now)

        if any_confirmed or any_display_confirmed:
            status = "CONFIRMED"
        elif any_confirming:
            status = "CONFIRMING"
        elif any_uncertain and not persons:
            status = "uncertain"
        elif any_uncertain and all(p["status"] == "uncertain" for p in persons):
            status = "uncertain"
        else:
            status = "NORMAL"

        details = ""
        angle_graph_out: List[Dict[str, float]] = []
        reasons_out: List[str] = []
        metrics: Dict[str, Any] = {}
        if primary is not None:
            angle_graph_out = primary.get("torso_angle_graph", [])
            reasons_out = list(primary.get("reasons", []))
            ang_str = f"{primary['torso_angle_deg']:.1f}deg" if primary["torso_angle_deg"] is not None else "N/A"
            details = (
                f"track_id={primary['track_id']};"
                f"conf={primary['confidence']:.2f};"
                f"reasons={'+'.join(reasons_out) if reasons_out else 'FALL'};"
                f"angle={ang_str};"
                f"s_drop={primary['shoulder_drop_norm']:.2f};"
                f"h_drop={primary['hip_drop_norm']:.2f};"
                f"ar={primary['aspect_ratio']:.2f};"
                f"stab={primary['stability_ratio']:.2f}"
            )
            metrics = {
                "torso_angle_deg": primary["torso_angle_deg"],
                "torso_angle_change_deg": primary["torso_angle_change_deg"],
                "post_fall_elapsed": primary["post_fall_elapsed"],
                "stability_ratio": primary["stability_ratio"],
                "shoulder_drop_norm": primary["shoulder_drop_norm"],
                "hip_drop_norm": primary["hip_drop_norm"],
                "down_vel_norm": primary["down_vel_norm"],
                "aspect_ratio": primary["aspect_ratio"],
            }

        return {
            "event_type": "FALL",
            "detected": any_confirmed or any_display_confirmed or any_confirming,
            "suspicious": any_confirming,
            "confirmed": any_confirmed,
            "confidence": round(max_conf, 3),
            "status": status,
            "timestamp": t_now,
            "details": details,
            "persons": persons,
            "boxes": boxes,
            "keypoints": [],
            "annotations": annotations,
            "involved_ids": sorted(set(involved_ids)),
            "reasons": reasons_out,
            "torso_angle_graph": angle_graph_out,
            "metrics": metrics,
            "error": None,
        }

    def annotate(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        if not result:
            return frame

        for p in result.get("persons", []):
            tid = p["track_id"]
            x1, y1, x2, y2 = p["bbox"]
            st = p["status"]
            reasons = p.get("reasons", [])
            reason_tag = "+".join(reasons[:2]) if reasons else ""

            if st == "CONFIRMED":
                color = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                lbl = f"ID {tid} | FALL ALARM [{reason_tag}] ({p['confidence']:.2f})"
                cv2.putText(frame, lbl, (max(8, x1), max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, lbl, (max(8, x1), max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)
            elif st == "CONFIRMING":
                color = (0, 140, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                ang = p.get("torso_angle_deg")
                ang_txt = f"{ang:.0f}d, " if ang is not None else ""
                lbl = f"ID {tid} | FALL CHECK [{reason_tag}] ({ang_txt}{p['post_fall_elapsed']:.1f}s)"
                cv2.putText(frame, lbl, (max(8, x1), max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, lbl, (max(8, x1), max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
            elif st == "uncertain":
                cv2.putText(
                    frame,
                    f"ID {tid} | Fall: uncertain (show full body)",
                    (max(8, x1), min(frame.shape[0] - 12, y2 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (170, 170, 170),
                    1,
                    cv2.LINE_AA,
                )
                continue

            s_pt = p.get("shoulder_center")
            h_pt = p.get("hip_center")
            nose_pt = p.get("nose_pt")
            if s_pt is not None and h_pt is not None:
                lcolor = (0, 0, 255) if st == "CONFIRMED" else ((0, 140, 255) if st == "CONFIRMING" else (0, 220, 100))
                # Vertical upright reference line from hip upward
                ref_len = max(30, int(round(np.hypot(s_pt[0] - h_pt[0], s_pt[1] - h_pt[1]))))
                cv2.line(frame, h_pt, (h_pt[0], max(0, h_pt[1] - ref_len)), (200, 200, 200), 1, cv2.LINE_AA)
                # Hip -> Shoulder torso axis
                cv2.line(frame, h_pt, s_pt, lcolor, 2 if st == "NORMAL" else 3, cv2.LINE_AA)
                cv2.circle(frame, s_pt, 5, (255, 200, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, h_pt, 5, (255, 100, 255), -1, cv2.LINE_AA)
                if nose_pt is not None:
                    cv2.line(frame, s_pt, nose_pt, lcolor, 1, cv2.LINE_AA)
                    cv2.circle(frame, nose_pt, 3, (0, 255, 255), -1, cv2.LINE_AA)
                angle = p.get("torso_angle_deg")
                if angle is not None:
                    cv2.putText(
                        frame,
                        f"{angle:.0f}d ar={p['aspect_ratio']:.2f}",
                        (h_pt[0] + 6, h_pt[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.44,
                        lcolor,
                        1,
                        cv2.LINE_AA,
                    )

        return frame


class HipShoulderFallMonitor(FallDetector):
    """Backward-compatible alias."""
    pass


# ==============================================================================
# Standalone runner: `python fall_detector.py` runs ONLY Fall Detection
# Saves exact 10s MP4 clip (5s BEFORE + 5s AFTER detection) + CSV + alarm sound
# ==============================================================================
def run_standalone(source: Any = 0, camera_id: str = "CAM_01", display: bool = True) -> None:
    from ultralytics import YOLO

    base_dir = os.path.dirname(os.path.abspath(__file__))
    pose_path = os.path.join(base_dir, "yolo26n-pose.pt")
    obj_path = os.path.join(base_dir, "yolo26n.pt")
    clips_dir = os.path.join(base_dir, "clips")
    log_path = os.path.join(base_dir, "events_log.csv")
    os.makedirs(clips_dir, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    pose_model = YOLO(pose_path)
    obj_model = YOLO(obj_path) if os.path.isfile(obj_path) else None
    detector = FallDetector(dataset_dir=DEFAULT_FALL_DATASET_DIR, obj_model=obj_model)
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
        n, idx = len(frames_ts), 0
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

    print("AlertEye Fall Detector started | Press 'q' to quit.", flush=True)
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

            res = pose_model.track(orig, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
            tracks: List[Dict[str, Any]] = []
            if res and res[0].boxes is not None and res[0].keypoints is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes.xyxy.cpu().numpy()
                ids = res[0].boxes.id.cpu().numpy().astype(int) if res[0].boxes.id is not None else np.arange(len(boxes))
                kxy = res[0].keypoints.xy.cpu().numpy()
                kcf = (
                    res[0].keypoints.conf.cpu().numpy()
                    if res[0].keypoints.conf is not None
                    else np.ones((len(boxes), kxy.shape[1]), dtype=np.float32)
                )
                for i, (tid, bb) in enumerate(zip(ids, boxes)):
                    tracks.append(
                        {
                            "track_id": int(tid),
                            "bbox": tuple(float(v) for v in bb),
                            "keypoints": kxy[i],
                            "keypoints_conf": kcf[i],
                        }
                    )

            fall_res = detector.detect(orig, now=now, pose_tracks=tracks)

            if active_rec is not None:
                active_rec["frames"].append((now, orig))
                if now >= active_rec["end_time"]:
                    _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
                    active_rec = None

            if fall_res["confirmed"]:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                tid0 = fall_res["involved_ids"][0] if fall_res["involved_ids"] else 0
                base = os.path.join(clips_dir, f"fall_id{tid0}_{stamp}")
                rec_clip = f"{base}.mp4"
                if active_rec is None:
                    active_rec = {
                        "base": base,
                        "t_det": now,
                        "end_time": now + post_sec,
                        "frames": [(t, bf) for t, bf in buf if t >= now - pre_sec],
                    }
                else:
                    rec_clip = f"{active_rec['base']}.mp4"

                extra = f"cam={camera_id};{fall_res['details']}"
                angle_graph = fall_res.get("torso_angle_graph")
                if angle_graph:
                    angles_str = ",".join(f"{pt['dt']}:{pt['angle_deg']}" for pt in angle_graph[-12:])
                    extra += f";angle_graph=[{angles_str}]"

                rel_clip = os.path.relpath(rec_clip, base_dir)
                print(f"[ALERT] Fall detected | Clip: {rel_clip}", flush=True)
                _notify_fall_async("", rec_clip)

            if display:
                ann = orig.copy()
                for tr in tracks:
                    x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox"]]
                    cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 210, 90), 2)
                    cv2.putText(
                        ann,
                        f"ID {tr['track_id']}",
                        (max(8, x1), max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 210, 90),
                        2,
                    )
                detector.annotate(ann, fall_res)
                st = fall_res["status"]
                col = (
                    (0, 0, 255)
                    if st == "CONFIRMED"
                    else ((0, 140, 255) if st == "CONFIRMING" else ((130, 150, 170) if st == "uncertain" else (0, 200, 90)))
                )
                cv2.rectangle(ann, (0, 0), (ann.shape[1], 36), (18, 18, 18), -1)
                cv2.putText(ann, f"AlertEye FALL ONLY [{camera_id}] | Status: {st}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                if active_rec is not None:
                    rem = max(0.0, active_rec["end_time"] - now)
                    if int(now * 2) % 2 == 0:
                        cv2.circle(ann, (20, 56), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        ann,
                        f"REC (10s): FALL (+{rem:.1f}s)",
                        (35, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.imshow("AlertEye - Fall Detection Only", ann)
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
    parser = argparse.ArgumentParser(description="AlertEye - Standalone Fall Detection")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), video file path, or RTSP URL")
    parser.add_argument("--camera-id", default="CAM_01")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_standalone(source=src, camera_id=args.camera_id, display=not args.no_display)
