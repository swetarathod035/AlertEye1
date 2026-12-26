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

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "violence_dataset")
DEFAULT_CLIPS_DIR = os.path.join(BASE_DIR, "clips")
DEFAULT_LOG_PATH = os.path.join(BASE_DIR, "events_log.csv")
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SUPPORTED_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
SUPPORTED_MEDIA_EXTS = SUPPORTED_IMAGE_EXTS + SUPPORTED_VIDEO_EXTS

# COCO 17 Pose keypoint indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10


@dataclass
class WristSample:
    t: float
    pos: np.ndarray  # shape (2,) -> (x, y)


@dataclass
class SubjectMotionState:
    last_seen: float
    box: Tuple[float, float, float, float]
    wrists: Dict[int, WristSample] = field(default_factory=dict)
    wrist_history: Dict[int, Deque[WristSample]] = field(default_factory=dict)
    center_history: Deque[WristSample] = field(default_factory=lambda: deque(maxlen=12))


def _play_violence_alarm_sound() -> None:
    if winsound is not None:
        played = False
        try:
            for freq, dur in ((1600, 170), (1100, 140), (1600, 170), (1100, 140), (1800, 280)):
                winsound.Beep(freq, dur)
                time.sleep(0.03)
            played = True
        except Exception:
            pass
        if not played:
            try:
                winsound.MessageBeep(winsound.MB_ICONHAND)
            except Exception:
                print("\a", end="", flush=True)
    else:
        print("\a\a", end="", flush=True)


def _notify_violence_async(details: str, clip_path: str) -> None:
    def _toast() -> None:
        if platform.system() != "Windows":
            return
        safe_msg = f"Clip: {os.path.basename(clip_path) if clip_path else 'N/A'}".replace("'", "''")
        ps = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
            "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
            "$n = $t.GetElementsByTagName('text'); "
            "$n.Item(0).AppendChild($t.CreateTextNode('Violence detected')) > $null; "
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

    threading.Thread(target=_play_violence_alarm_sound, daemon=True).start()
    threading.Thread(target=_toast, daemon=True).start()


class ViolenceMonitor:
    """
    MODULE 4: VIOLENCE DETECTION — UNLOCKED multi-signal fight/scuffle detector.

    Combines 3 complementary signals (requires >= 2 tracked people in close proximity):
      1. `WRIST_STRIKE`: Fast, body-relative wrist motion directed toward AND reaching
         into/near the other person's upper body (rejects dancing & arm-swinging walks).
      2. `OPTICAL_FLOW`: Median-subtracted Farneback optical flow burst inside tight pair
         ROIs with opposing/turbulent direction spread (cancels walking, camera pans, and
         moving phones/screens).
      3. `DATASET_SIM` (supporting booster only — never triggers alone at 0 px/s):
         Visual similarity against `violence_dataset/positive/` and `negative/` using
         frozen YOLO backbone SPPF 2x2 features (zero extra downloads).

    Safety against false alarms:
      - Never triggers on a single person (`len(tracks) < 2`).
      - Never triggers on static photos (`DATASET_SIM` requires active aggressive motion).
      - Rejects parallel walking side-by-side and synchronized dancing.
      - Ignores foreground/background scale mismatches (`height_ratio > 2.6`).
      - Temporal confirmation (`confirm_sec=1.0s`, `stability>=0.68`, `cooldown_sec=20s`).
    """

    def __init__(
        self,
        enabled: bool = True,
        locked: bool = False,
        dataset_dir: Optional[str] = DEFAULT_DATASET_DIR,
        obj_model: Optional[object] = None,
        max_pair_dist_px: float = 55.0,
        max_pair_dist_ratio: float = 0.32,
        max_flow_gap_px: float = 50.0,
        max_flow_gap_ratio: float = 0.26,
        max_scale_ratio: float = 2.6,
        min_wrist_speed_h_s: float = 1.05,
        min_wrist_speed_px_s: float = 290.0,
        min_wrist_disp_px: float = 18.0,
        min_approach_alignment: float = 0.48,
        min_keypoint_conf: float = 0.42,
        min_flow_speed_px_s: float = 215.0,
        min_active_flow_ratio: float = 0.11,
        max_flow_uniformity: float = 0.76,
        max_parallel_cos: float = 0.55,
        min_parallel_speed_px_s: float = 35.0,
        max_roi_dim: int = 160,
        confirm_sec: float = 0.85,
        hold_grace_sec: float = 1.65,
        min_stability_ratio: float = 0.65,
        cooldown_sec: float = 20.0,
        sim_min_pos: float = 0.16,
        sim_min_margin: float = 0.10,
        sim_ridge_thresh: float = 0.22,
        sim_embed_imgsz: int = 192,
        sim_feature_layer: int = 9,
        max_dataset_samples_per_class: int = 320,
        embed_batch_size: int = 32,
        **_: Any,
    ):
        self.enabled = bool(enabled) and not bool(locked)
        self.locked = bool(locked)
        self.dataset_dir = os.path.abspath(dataset_dir) if dataset_dir else None
        self.obj_model = obj_model

        self.max_pair_dist_px = float(max_pair_dist_px)
        self.max_pair_dist_ratio = float(max_pair_dist_ratio)
        self.max_flow_gap_px = float(max_flow_gap_px)
        self.max_flow_gap_ratio = float(max_flow_gap_ratio)
        self.max_scale_ratio = float(max_scale_ratio)
        self.min_wrist_speed_h_s = float(min_wrist_speed_h_s)
        self.min_wrist_speed_px_s = float(min_wrist_speed_px_s)
        self.min_wrist_disp_px = float(min_wrist_disp_px)
        self.min_approach_alignment = float(min_approach_alignment)
        self.min_keypoint_conf = float(min_keypoint_conf)
        self.min_flow_speed_px_s = float(min_flow_speed_px_s)
        self.min_active_flow_ratio = float(min_active_flow_ratio)
        self.max_flow_uniformity = float(max_flow_uniformity)
        self.max_parallel_cos = float(max_parallel_cos)
        self.min_parallel_speed_px_s = float(min_parallel_speed_px_s)
        self.max_roi_dim = int(max_roi_dim)
        self.confirm_sec = float(confirm_sec)
        self.hold_grace_sec = float(hold_grace_sec)
        self.min_stability_ratio = float(min_stability_ratio)
        self.cooldown_sec = float(cooldown_sec)
        self.sim_min_pos = float(sim_min_pos)
        self.sim_min_margin = float(sim_min_margin)
        self.sim_ridge_thresh = float(sim_ridge_thresh)
        self.sim_embed_imgsz = int(sim_embed_imgsz)
        self.sim_feature_layer = int(sim_feature_layer)
        self.max_dataset_samples_per_class = int(max_dataset_samples_per_class)
        self.embed_batch_size = max(1, int(embed_batch_size))

        self.states: Dict[int, SubjectMotionState] = {}
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_time: Optional[float] = None

        self.active_since: Optional[float] = None
        self.last_evidence_time: float = -1e9
        self.confirm_window: Deque[Tuple[float, bool]] = deque(maxlen=120)
        self.pair_states: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.last_trigger: float = -1e9
        self.confirmed_display_until: float = -1e9
        self.last_reasons: List[str] = []
        self.last_involved_ids: List[int] = []

        # Optional reference dataset similarity index
        self._feat_store: Dict[str, Any] = {}
        self._hook_handle = None
        self._dataset_ready: bool = False
        self._emb_mean: Optional[np.ndarray] = None
        self._pos_embs: Optional[np.ndarray] = None
        self._neg_embs: Optional[np.ndarray] = None
        self._pos_proto: Optional[np.ndarray] = None
        self._neg_proto: Optional[np.ndarray] = None
        self._ridge_w: Optional[np.ndarray] = None
        self.dataset_pos_count: int = 0
        self.dataset_neg_count: int = 0
        self.dataset_sampled_pos: int = 0
        self.dataset_sampled_neg: int = 0

        if self.is_active and self.dataset_dir:
            self.load_reference_dataset(self.dataset_dir)

    @property
    def is_active(self) -> bool:
        return self.enabled and not self.locked

    # ------------------------------------------------------------------
    # Optional Reference Dataset Index (`violence_dataset/`)
    # ------------------------------------------------------------------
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
            print(f"[WARN] ViolenceMonitor could not attach embedding hook: {exc}", flush=True)
            return False

    def _detach_embed_hook(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None

    def _embed_crop(self, bgr_crop: np.ndarray) -> Optional[np.ndarray]:
        if bgr_crop is None or bgr_crop.size == 0 or torch is None or F is None:
            return None
        if not self._attach_embed_hook():
            return None
        try:
            img_r = cv2.resize(bgr_crop, (self.sim_embed_imgsz, self.sim_embed_imgsz), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            self._feat_store.clear()
            with torch.no_grad():
                self.obj_model.model(tensor)
            fmap = self._feat_store.get("f")
            if fmap is None:
                return None
            return F.adaptive_avg_pool2d(fmap, (2, 2)).flatten().cpu().numpy().astype(np.float32)
        except Exception:
            return None

    def _list_media(self, folder: str) -> List[str]:
        if not os.path.isdir(folder):
            return []
        return [
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
            if name.lower().endswith(SUPPORTED_MEDIA_EXTS)
        ]

    @staticmethod
    def _sample_video_frames(video_path: str, max_frames: int = 8) -> List[np.ndarray]:
        """Evenly sample up to `max_frames` valid BGR frames from a dataset video."""
        frames: List[np.ndarray] = []
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return frames
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                if total <= max_frames:
                    target_indices = list(range(total))
                else:
                    # Skip extreme first/last frame edges (often black/fade)
                    start_idx = min(1, total - 1)
                    end_idx = max(start_idx, total - 2)
                    target_indices = sorted(
                        {int(round(v)) for v in np.linspace(start_idx, end_idx, num=max_frames)}
                    )
                for fi in target_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, frm = cap.read()
                    if ok and frm is not None and frm.size > 0:
                        frames.append(frm)
            # Fallback for streams/codecs with missing frame count or failed seeks
            if not frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                all_frames: List[np.ndarray] = []
                while len(all_frames) < 600:
                    ok, frm = cap.read()
                    if not ok or frm is None or frm.size == 0:
                        break
                    all_frames.append(frm)
                if all_frames:
                    if len(all_frames) <= max_frames:
                        frames = all_frames
                    else:
                        idxs = np.linspace(0, len(all_frames) - 1, num=max_frames).astype(int)
                        frames = [all_frames[int(i)] for i in idxs]
        finally:
            cap.release()
        return frames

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
            print(f"[WARN] ViolenceMonitor batch embed failed: {exc}", flush=True)
        return out_embs

    def _select_stratified_files(self, file_list: List[str], max_count: int) -> List[str]:
        """Select up to `max_count` files, prioritizing custom/user captures then evenly spacing across dataset."""
        if max_count <= 0 or len(file_list) <= max_count:
            return list(file_list)
        priority_prefixes = ("viol_", "user_", "cap_", "sample_neg_dance_")
        priority = [f for f in file_list if os.path.basename(f).lower().startswith(priority_prefixes)]
        rest = [f for f in file_list if f not in set(priority)]
        if len(priority) >= max_count:
            idxs = np.linspace(0, len(priority) - 1, num=max_count).astype(int)
            return [priority[int(i)] for i in idxs]
        need = max_count - len(priority)
        idxs = np.linspace(0, len(rest) - 1, num=need).astype(int)
        chosen_rest = [rest[int(i)] for i in idxs]
        return priority + chosen_rest

    def _dataset_signature(self, pos_files: List[str], neg_files: List[str], max_video_frames: int = 8) -> str:
        parts = [
            f"v_v3|sz={self.sim_embed_imgsz}|ly={self.sim_feature_layer}"
            f"|vf={max_video_frames}|mpc={self.max_dataset_samples_per_class}"
        ]
        for label, flist in (("P", pos_files), ("N", neg_files)):
            parts.append(f"{label}_CNT={len(flist)}")
            # For large Kaggle folders (>400 files), fingerprint count + evenly spaced samples + priority files
            if len(flist) > 400:
                idxs = sorted(set(np.linspace(0, len(flist) - 1, num=20).astype(int).tolist()))
                priority_prefixes = ("viol_", "user_", "cap_", "sample_neg_dance_")
                check_files = [flist[i] for i in idxs] + [
                    f for f in flist if os.path.basename(f).lower().startswith(priority_prefixes)
                ]
            else:
                check_files = flist
            for fp in check_files:
                try:
                    st = os.stat(fp)
                    parts.append(f"{label}:{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
                except OSError:
                    continue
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
        pos_proto = pos_n.mean(axis=0)
        self._pos_proto = (pos_proto / (np.linalg.norm(pos_proto) + 1e-8)).astype(np.float32)
        if neg_n is not None and len(neg_n) > 0:
            neg_proto = neg_n.mean(axis=0)
            self._neg_proto = (neg_proto / (np.linalg.norm(neg_proto) + 1e-8)).astype(np.float32)
        else:
            self._neg_proto = None

        # Keep a compact representative bank (<= 160 per class) for fast cosine neighbor scoring
        def _compact(mat: np.ndarray, cap: int = 160) -> np.ndarray:
            if len(mat) <= cap:
                return mat
            idxs = np.linspace(0, len(mat) - 1, num=cap).astype(int)
            return mat[idxs]

        self._pos_embs = _compact(pos_n, 160)
        self._neg_embs = _compact(neg_n, 160) if neg_n is not None else None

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
                # Fast primal Ridge solve (D x D) — scales effortlessly to 10,000+ Kaggle images!
                A = (Xw.T @ Xw) + 2.5 * np.eye(dim, dtype=np.float32)
                b = Xw.T @ yw
                self._ridge_w = np.linalg.solve(A, b).astype(np.float32)
            else:
                K = (Xw @ Xw.T) + 2.5 * np.eye(len(X), dtype=np.float32)
                alpha = np.linalg.solve(K, yw)
                self._ridge_w = (Xw.T @ alpha).astype(np.float32)
        else:
            self._ridge_w = self._pos_proto.copy()

        self._dataset_ready = True

    def load_reference_dataset(self, dataset_dir: str, max_video_frames: int = 8) -> None:
        pos_dir = os.path.join(dataset_dir, "positive")
        neg_dir = os.path.join(dataset_dir, "negative")
        os.makedirs(pos_dir, exist_ok=True)
        os.makedirs(neg_dir, exist_ok=True)

        pos_files = self._list_media(pos_dir)
        neg_files = self._list_media(neg_dir)
        pos_vids = sum(1 for f in pos_files if f.lower().endswith(SUPPORTED_VIDEO_EXTS))
        neg_vids = sum(1 for f in neg_files if f.lower().endswith(SUPPORTED_VIDEO_EXTS))
        pos_imgs = len(pos_files) - pos_vids
        neg_imgs = len(neg_files) - neg_vids
        self.dataset_pos_count = len(pos_files)
        self.dataset_neg_count = len(neg_files)

        if not pos_files or self.obj_model is None or torch is None:
            self._dataset_ready = False
            return

        cache_path = os.path.join(dataset_dir, ".violence_cache.npz")
        sig = self._dataset_signature(pos_files, neg_files, max_video_frames=max_video_frames)
        if os.path.isfile(cache_path):
            try:
                data = np.load(cache_path, allow_pickle=False)
                if str(data["signature"].item()) == sig:
                    self._emb_mean = data["emb_mean"].astype(np.float32)
                    self._ridge_w = data["ridge_w"].astype(np.float32)
                    self._pos_proto = data["pos_proto"].astype(np.float32)
                    self._neg_proto = (
                        data["neg_proto"].astype(np.float32)
                        if "neg_proto" in data and data["neg_proto"].size > 0
                        else None
                    )
                    self._pos_embs = data["pos_bank"].astype(np.float32)
                    self._neg_embs = (
                        data["neg_bank"].astype(np.float32)
                        if "neg_bank" in data and data["neg_bank"].size > 0
                        else None
                    )
                    self.dataset_sampled_pos = int(data["sampled_pos"].item()) if "sampled_pos" in data else len(self._pos_embs)
                    self.dataset_sampled_neg = int(data["sampled_neg"].item()) if "sampled_neg" in data else (len(self._neg_embs) if self._neg_embs is not None else 0)
                    self._dataset_ready = True
                    return
            except Exception:
                pass

        sel_pos = self._select_stratified_files(pos_files, self.max_dataset_samples_per_class)
        sel_neg = self._select_stratified_files(neg_files, self.max_dataset_samples_per_class)
        self.dataset_sampled_pos = len(sel_pos)
        self.dataset_sampled_neg = len(sel_neg)

        def _extract_embeddings_from_files(file_list: List[str]) -> List[np.ndarray]:
            frames_to_embed: List[np.ndarray] = []
            for fp in file_list:
                if fp.lower().endswith(SUPPORTED_VIDEO_EXTS):
                    sampled = self._sample_video_frames(fp, max_frames=max_video_frames)
                else:
                    img = cv2.imread(fp)
                    sampled = [img] if img is not None else []
                for frm in sampled:
                    if frm is None or frm.size == 0:
                        continue
                    frames_to_embed.append(frm)
                    frames_to_embed.append(cv2.flip(frm, 1))
            if not frames_to_embed:
                return []
            # Process in chunks to keep RAM bounded
            embs: List[np.ndarray] = []
            chunk = max(self.embed_batch_size * 4, 64)
            for s in range(0, len(frames_to_embed), chunk):
                batch_out = self._embed_batch(frames_to_embed[s:s + chunk])
                for e in batch_out:
                    if e is not None:
                        embs.append(e)
            return embs

        raw_pos_list = _extract_embeddings_from_files(sel_pos)
        raw_neg_list = _extract_embeddings_from_files(sel_neg)

        self._fit_similarity(raw_pos_list, raw_neg_list)
        if self._dataset_ready:
            try:
                np.savez_compressed(
                    cache_path,
                    signature=np.array(sig),
                    emb_mean=self._emb_mean,
                    ridge_w=self._ridge_w,
                    pos_proto=self._pos_proto,
                    neg_proto=self._neg_proto if self._neg_proto is not None else np.empty((0,), dtype=np.float32),
                    pos_bank=self._pos_embs,
                    neg_bank=self._neg_embs if self._neg_embs is not None else np.empty((0, 1), dtype=np.float32),
                    sampled_pos=np.array(self.dataset_sampled_pos),
                    sampled_neg=np.array(self.dataset_sampled_neg),
                )
            except Exception:
                pass

    def _score_pair_dataset_sim(self, roi_bgr: np.ndarray) -> Tuple[bool, float]:
        if not self._dataset_ready or self._emb_mean is None or self._pos_embs is None:
            return False, 0.0
        emb = self._embed_crop(roi_bgr)
        if emb is None:
            return False, 0.0
        u = emb - self._emb_mean
        u = u / (float(np.linalg.norm(u)) + 1e-8)
        max_pos = float(np.max(self._pos_embs @ u))
        if self._neg_embs is not None and len(self._neg_embs) > 0:
            max_neg = float(np.max(self._neg_embs @ u))
            margin = max_pos - max_neg
            ridge = float(np.dot(self._ridge_w, u)) if self._ridge_w is not None else margin
            ok = max_pos >= self.sim_min_pos and margin >= self.sim_min_margin and ridge >= self.sim_ridge_thresh
            return ok, float(np.clip(0.5 + 0.5 * ridge, 0.0, 0.98))
        return max_pos >= max(0.35, self.sim_min_pos), float(np.clip(max_pos, 0.0, 0.95))

    # ------------------------------------------------------------------
    # Geometry & Optical Flow Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _pair_distance(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
        dy = max(0.0, max(ay1 - by2, by1 - ay2))
        return 0.0 if (dx == 0.0 and dy == 0.0) else float(np.hypot(dx, dy))

    @staticmethod
    def _box_center(box: Tuple[float, float, float, float]) -> np.ndarray:
        return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float32)

    @staticmethod
    def _box_height(box: Tuple[float, float, float, float]) -> float:
        return max(1.0, abs(float(box[3]) - float(box[1])))

    def _extract_wrists(
        self,
        kp_xy: Optional[np.ndarray],
        kp_conf: Optional[np.ndarray],
    ) -> Dict[int, np.ndarray]:
        found: Dict[int, np.ndarray] = {}
        if kp_xy is None or len(kp_xy) <= max(LEFT_WRIST, RIGHT_WRIST):
            return found
        for idx in (LEFT_WRIST, RIGHT_WRIST):
            x, y = float(kp_xy[idx][0]), float(kp_xy[idx][1])
            if x <= 0.0 and y <= 0.0:
                continue
            if kp_conf is not None and (idx >= len(kp_conf) or float(kp_conf[idx]) < self.min_keypoint_conf):
                continue
            found[idx] = np.array([x, y], dtype=np.float32)
        return found

    @staticmethod
    def _overlap_ratio_min(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = float((ix2 - ix1) * (iy2 - iy1))
        area_a = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
        area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        return inter / min(area_a, area_b)

    @staticmethod
    def _estimate_velocity(hist: Deque[WristSample], t_now: float, min_dt: float = 0.06, max_dt: float = 1.65) -> Optional[np.ndarray]:
        if len(hist) < 2:
            return None
        cur = hist[-1]
        for prev in reversed(hist):
            dt = t_now - prev.t
            if min_dt <= dt <= max_dt:
                return (cur.pos - prev.pos) / dt
        return None

    @staticmethod
    def _point_near_box(pt: np.ndarray, box: Tuple[float, float, float, float], pad_x_ratio: float = 0.06, pad_y_ratio: float = 0.04) -> bool:
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        px, py = bw * pad_x_ratio, bh * pad_y_ratio
        # Upper 82% of victim's box (must actually reach INTO target's head/torso — rejects swinging arms while walking/dancing!)
        return (box[0] - px) <= float(pt[0]) <= (box[2] + px) and (box[1] - py) <= float(pt[1]) <= (box[1] + bh * 0.82)

    def _analyze_pair_optical_flow(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        dt: float,
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> Tuple[bool, float, float, List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        h_img, w_img = cur_gray.shape[:2]
        pad = 14
        rx1 = max(0, int(round(min(box_a[0], box_b[0]))) - pad)
        ry1 = max(0, int(round(min(box_a[1], box_b[1]))) - pad)
        rx2 = min(w_img, int(round(max(box_a[2], box_b[2]))) + pad)
        ry2 = min(h_img, int(round(max(box_a[3], box_b[3]))) + pad)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 16 or rh < 16:
            return False, 0.0, 0.0, []

        scale = min(1.0, float(self.max_roi_dim) / float(max(rw, rh)))
        if scale < 0.99:
            sw, sh = max(16, int(round(rw * scale))), max(16, int(round(rh * scale)))
            p_roi = cv2.resize(prev_gray[ry1:ry2, rx1:rx2], (sw, sh), interpolation=cv2.INTER_AREA)
            c_roi = cv2.resize(cur_gray[ry1:ry2, rx1:rx2], (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            p_roi = prev_gray[ry1:ry2, rx1:rx2]
            c_roi = cur_gray[ry1:ry2, rx1:rx2]

        flow = cv2.calcOpticalFlowFarneback(p_roi, c_roi, None, 0.5, 3, 13, 2, 5, 1.1, 0)
        fx_raw = flow[..., 0] / max(scale * dt, 1e-3)
        fy_raw = flow[..., 1] / max(scale * dt, 1e-3)

        # Estimate global/camera drift from the OUTER BORDER of the ROI (NOT inside the pair!),
        # so real one-sided punches/shoves keep their full energy while camera pans still cancel out.
        bh_r, bw_r = fx_raw.shape[:2]
        b_mask = np.zeros((bh_r, bw_r), dtype=bool)
        bm = max(2, min(6, min(bh_r, bw_r) // 8))
        b_mask[:bm, :] = True
        b_mask[-bm:, :] = True
        b_mask[:, :bm] = True
        b_mask[:, -bm:] = True
        bg_fx = float(np.median(fx_raw[b_mask]))
        bg_fy = float(np.median(fy_raw[b_mask]))
        fx = fx_raw - bg_fx
        fy = fy_raw - bg_fy
        speed = np.hypot(fx, fy)

        active_mask = speed >= self.min_flow_speed_px_s
        active_ratio = float(np.count_nonzero(active_mask)) / float(max(speed.size, 1))
        peak_speed = float(np.percentile(speed, 97)) if speed.size > 0 else 0.0

        vec_ab = self._box_center(box_b) - self._box_center(box_a)
        norm_ab = float(np.linalg.norm(vec_ab))
        directed_ratio = 0.0
        uniformity = 1.0
        vectors: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        if active_ratio >= self.min_active_flow_ratio and norm_ab > 1e-3:
            dir_ab = vec_ab / norm_ab
            ys, xs = np.where(active_mask)
            if len(xs) > 0:
                af_x, af_y = fx[ys, xs], fy[ys, xs]
                af_s = np.maximum(speed[ys, xs], 1e-3)
                ux, uy = af_x / af_s, af_y / af_s
                uniformity = float(np.hypot(np.mean(ux), np.mean(uy)))
                cos_align = np.abs(ux * dir_ab[0] + uy * dir_ab[1])
                directed_ratio = float(np.mean(cos_align >= 0.30))
                top_k = min(6, len(xs))
                top_idx = np.argpartition(af_s, -top_k)[-top_k:]
                for idx in top_idx:
                    px = int(round(rx1 + xs[idx] / scale))
                    py = int(round(ry1 + ys[idx] / scale))
                    dx = int(round(np.clip(af_x[idx] * dt * 2.0, -50, 50)))
                    dy = int(round(np.clip(af_y[idx] * dt * 2.0, -50, 50)))
                    vectors.append(((px, py), (px + dx, py + dy)))

        hit = (
            active_ratio >= self.min_active_flow_ratio
            and peak_speed >= self.min_flow_speed_px_s * 1.15
            and (
                (uniformity <= self.max_flow_uniformity and (directed_ratio >= 0.30 or active_ratio >= self.min_active_flow_ratio * 1.8))
                or (peak_speed >= self.min_flow_speed_px_s * 2.2 and directed_ratio >= 0.45 and active_ratio >= self.min_active_flow_ratio * 1.4)
            )
        )
        return hit, peak_speed, active_ratio, vectors

    # ------------------------------------------------------------------
    # Main Frame Processing Interface
    # ------------------------------------------------------------------
    def detect(
        self,
        frame: Optional[np.ndarray] = None,
        now: Optional[float] = None,
        pose_tracks: Optional[List[Dict[str, Any]]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        t_now = time.monotonic() if now is None else float(now)
        if not self.is_active:
            return {
                "event_type": "VIOLENCE",
                "detected": False,
                "suspicious": False,
                "confirmed": False,
                "confidence": 0.0,
                "status": "LOCKED/DISABLED",
                "timestamp": t_now,
                "details": "Module locked/disabled by config",
                "persons": [],
                "boxes": [],
                "keypoints": [],
                "annotations": [],
                "involved_ids": [],
                "reasons": [],
                "metrics": {},
                "error": None,
            }

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "event_type": "VIOLENCE",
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
                "reasons": [],
                "metrics": {},
                "error": "Invalid input frame",
            }

        tracks = pose_tracks if pose_tracks is not None else []
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        prev_hist_by_id: Dict[int, Dict[int, List[WristSample]]] = {
            tid: {wi: list(dq) for wi, dq in st.wrist_history.items()}
            for tid, st in self.states.items()
        }
        prev_center_by_id: Dict[int, Optional[np.ndarray]] = {
            tid: (st.center_history[-1].pos.copy() if st.center_history else self._box_center(st.box))
            for tid, st in self.states.items()
        }

        current_ids: List[int] = []
        for tr in tracks:
            tid = int(tr["track_id"])
            bbox = tr.get("bbox")
            if bbox is None:
                continue
            current_ids.append(tid)
            box = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            wrists_pts = self._extract_wrists(tr.get("keypoints"), tr.get("keypoints_conf"))

            prev_st = self.states.get(tid)
            whist: Dict[int, Deque[WristSample]] = prev_st.wrist_history if prev_st is not None else {}
            chist: Deque[WristSample] = prev_st.center_history if prev_st is not None else deque(maxlen=12)
            chist.append(WristSample(t=t_now, pos=self._box_center(box)))
            while chist and (t_now - chist[0].t) > 1.0:
                chist.popleft()

            updated_wrists: Dict[int, WristSample] = {}
            for wi, pt in wrists_pts.items():
                ws = WristSample(t=t_now, pos=pt)
                updated_wrists[wi] = ws
                dq = whist.setdefault(wi, deque(maxlen=8))
                dq.append(ws)
            for wi, dq in list(whist.items()):
                while dq and (t_now - dq[0].t) > 0.75:
                    dq.popleft()

            self.states[tid] = SubjectMotionState(
                last_seen=t_now,
                box=box,
                wrists=updated_wrists,
                wrist_history=whist,
                center_history=chist,
            )

        for tid in [k for k, st in self.states.items() if (t_now - st.last_seen) > 2.8]:
            del self.states[tid]

        involved_set = set()
        reasons_set = set()
        pair_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        strike_vectors: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        speeds_obs: List[float] = []
        min_pair_dist = float("inf")
        pair_evidence_now = False
        best_sim_conf = 0.0

        can_flow = (
            self.prev_gray is not None
            and self.prev_time is not None
            and self.prev_gray.shape == cur_gray.shape
            and 0.02 <= (t_now - self.prev_time) <= 1.60
        )
        flow_dt = float(t_now - self.prev_time) if can_flow else 0.0

        # Requires at least TWO tracked people of compatible scale in close proximity
        for i in range(len(current_ids)):
            for j in range(i + 1, len(current_ids)):
                id_a, id_b = current_ids[i], current_ids[j]
                st_a, st_b = self.states.get(id_a), self.states.get(id_b)
                if st_a is None or st_b is None:
                    continue

                ha, hb = self._box_height(st_a.box), self._box_height(st_b.box)
                if max(ha, hb) / max(min(ha, hb), 1.0) > self.max_scale_ratio:
                    # Skip foreground/background mismatches (e.g. phone holder vs people on screen)
                    continue

                dist = self._pair_distance(st_a.box, st_b.box)
                min_pair_dist = min(min_pair_dist, dist)
                avg_h = 0.5 * (ha + hb)
                eff_max_dist = max(self.max_pair_dist_px, min(140.0, avg_h * self.max_pair_dist_ratio))
                if dist > eff_max_dist:
                    continue

                # Anti-walking filter: skip pairs moving calmly together in the same direction
                vel_a = self._estimate_velocity(st_a.center_history, t_now)
                vel_b = self._estimate_velocity(st_b.center_history, t_now)
                overlap = self._overlap_ratio_min(st_a.box, st_b.box)
                if vel_a is not None and vel_b is not None:
                    sa, sb = float(np.linalg.norm(vel_a)), float(np.linalg.norm(vel_b))
                    if sa >= self.min_parallel_speed_px_s and sb >= self.min_parallel_speed_px_s:
                        cos_v = float(np.dot(vel_a, vel_b) / (sa * sb))
                        if cos_v >= self.max_parallel_cos and overlap < 0.35:
                            continue

                # Anti-dance filter: if both people's wrists swing in the SAME direction while side-by-side
                sync_dance = False
                if overlap < 0.25:
                    def _dominant_wrist_disp(tid: int) -> Optional[np.ndarray]:
                        st = self.states[tid]
                        prev_wh = prev_hist_by_id.get(tid, {})
                        best_d = None
                        best_n = 0.0
                        for wi, cur_ws in st.wrists.items():
                            p_list = prev_wh.get(wi, [])
                            if not p_list:
                                continue
                            for prev_ws in reversed(p_list):
                                dt = t_now - prev_ws.t
                                if 0.04 <= dt <= 1.60:
                                    d = cur_ws.pos - prev_ws.pos
                                    n = float(np.linalg.norm(d))
                                    if n > best_n:
                                        best_n = n
                                        best_d = d / max(dt, 1e-3)
                                    break
                        return best_d if best_n >= 10.0 else None

                    wa, wb = _dominant_wrist_disp(id_a), _dominant_wrist_disp(id_b)
                    if wa is not None and wb is not None:
                        na, nb = float(np.linalg.norm(wa)), float(np.linalg.norm(wb))
                        if na >= 35.0 and nb >= 35.0 and float(np.dot(wa, wb) / (na * nb)) >= 0.50:
                            sync_dance = True
                if sync_dance:
                    continue

                pair_reasons: List[str] = []
                motion_evidence = False

                # Signal 1: Fast body-relative wrist strike reaching into/near target's upper body
                for actor_id, target_st in ((id_a, st_b), (id_b, st_a)):
                    actor_st = self.states[actor_id]
                    actor_vel = self._estimate_velocity(actor_st.center_history, t_now)
                    tbox = target_st.box
                    target_upper = np.array(
                        [(tbox[0] + tbox[2]) * 0.5, tbox[1] + self._box_height(tbox) * 0.36],
                        dtype=np.float32,
                    )
                    prev_wh = prev_hist_by_id.get(actor_id, {})
                    min_speed = min(self.min_wrist_speed_px_s, max(210.0, avg_h * self.min_wrist_speed_h_s))
                    for wi, cur_ws in actor_st.wrists.items():
                        p_hist = prev_wh.get(wi, [])
                        if not p_hist:
                            continue
                        # Compare ONLY against the immediately preceding wrist sample so a single
                        # glitch or one-off arm wave CANNOT replay across 4–5 future frames!
                        prev_ws = p_hist[-1]
                        dt = t_now - prev_ws.t
                        if dt < 0.02 or dt > 1.60:
                            continue
                        # Subtract actor body velocity so walking with swinging arms cancels out
                        raw_disp = cur_ws.pos - prev_ws.pos
                        body_disp = (actor_vel * dt) if actor_vel is not None else np.zeros(2, dtype=np.float32)
                        disp = raw_disp - body_disp
                        d_moved = float(np.linalg.norm(disp))
                        if d_moved < self.min_wrist_disp_px:
                            continue
                        # Reject single-frame ID/keypoint teleport glitches (e.g. 1400 px/s jumps)
                        if d_moved > max(120.0, avg_h * 0.75):
                            continue
                        spd = d_moved / dt
                        to_target_start = target_upper - prev_ws.pos
                        t_norm = float(np.linalg.norm(to_target_start))
                        if t_norm < 1e-3:
                            continue
                        align = float(np.dot(disp, to_target_start) / (d_moved * t_norm))
                        # At fast FPS (>= 3 FPS, dt <= 0.35s), enforce full wrist speed threshold.
                        # At slow CPU FPS inside main.py (dt > 0.35s), a punch aliases into a lower
                        # average speed (disp / dt), so accept a large directed lunge crossing INTO
                        # the opponent's upper body (still rejects slow swaying/walking/dancing!).
                        slow_loop_strike = (
                            dt > 0.35
                            and d_moved >= max(28.0, avg_h * 0.18)
                            and align >= 0.58
                            and self._point_near_box(cur_ws.pos, tbox, pad_x_ratio=0.0, pad_y_ratio=0.0)
                        )
                        if spd < min_speed and not slow_loop_strike:
                            continue
                        end_dist = float(np.linalg.norm(target_upper - cur_ws.pos))
                        if end_dist >= (t_norm - 8.0):
                            continue
                        if not self._point_near_box(cur_ws.pos, tbox):
                            continue
                        # Reject wrist swinging on the actor's OWN body center (e.g. touching chin/dancing)
                        if float(np.linalg.norm(cur_ws.pos - self._box_center(actor_st.box))) < (0.28 * self._box_height(actor_st.box) * 0.35):
                            continue
                        if align >= self.min_approach_alignment:
                            pair_reasons.append("WRIST_STRIKE")
                            motion_evidence = True
                            speeds_obs.append(spd)
                            strike_vectors.append(
                                (
                                    (int(round(float(prev_ws.pos[0]))), int(round(float(prev_ws.pos[1])))),
                                    (int(round(float(cur_ws.pos[0]))), int(round(float(cur_ws.pos[1])))),
                                )
                            )

                # Signal 2: Background-drift-subtracted optical flow in contact zone
                eff_flow_gap = max(self.max_flow_gap_px, min(115.0, avg_h * self.max_flow_gap_ratio))
                flow_peak_for_sim = 0.0
                if can_flow and dist <= eff_flow_gap:
                    flow_hit, peak_spd, _, f_vecs = self._analyze_pair_optical_flow(
                        self.prev_gray, cur_gray, flow_dt, st_a.box, st_b.box
                    )
                    flow_peak_for_sim = peak_spd
                    if flow_hit:
                        pair_reasons.append("OPTICAL_FLOW")
                        motion_evidence = True
                        speeds_obs.append(peak_spd)
                        strike_vectors.extend(f_vecs[:4])

                # Signal 3: Dataset similarity acts ONLY as a supporting booster when REAL fight
                # motion (WRIST_STRIKE or OPTICAL_FLOW) already occurred — NEVER triggers alone on
                # walking, dancing, sitting, or static photos!
                if motion_evidence and self._dataset_ready:
                    h_img, w_img = frame.shape[:2]
                    ux1 = max(0, int(round(min(st_a.box[0], st_b.box[0]))) - 12)
                    uy1 = max(0, int(round(min(st_a.box[1], st_b.box[1]))) - 12)
                    ux2 = min(w_img, int(round(max(st_a.box[2], st_b.box[2]))) + 12)
                    uy2 = min(h_img, int(round(max(st_a.box[3], st_b.box[3]))) + 12)
                    if (ux2 - ux1) >= 24 and (uy2 - uy1) >= 24:
                        sim_ok, sim_conf = self._score_pair_dataset_sim(frame[uy1:uy2, ux1:ux2])
                        if sim_ok:
                            pair_reasons.append("DATASET_SIM")
                            best_sim_conf = max(best_sim_conf, sim_conf)

                pair_key = (min(id_a, id_b), max(id_a, id_b))
                if motion_evidence:
                    pair_evidence_now = True
                    involved_set.add(id_a)
                    involved_set.add(id_b)
                    reasons_set.update(pair_reasons)
                    ca = self._box_center(st_a.box)
                    cb = self._box_center(st_b.box)
                    pair_lines.append(
                        ((int(round(ca[0])), int(round(ca[1]))), (int(round(cb[0])), int(round(cb[1]))))
                    )
                    ps = self.pair_states.get(pair_key)
                    if ps is None:
                        ps = {
                            "since": t_now,
                            "last_t": t_now,
                            "window": deque(maxlen=120),
                            "reasons": set(),
                            "max_speed": 0.0,
                        }
                        self.pair_states[pair_key] = ps
                    ps["last_t"] = t_now
                    ps["reasons"].update(pair_reasons)
                    ps["window"].append((t_now, True))
                    if speeds_obs:
                        ps["max_speed"] = max(ps["max_speed"], speeds_obs[-1])
                elif pair_key in self.pair_states:
                    self.pair_states[pair_key]["window"].append((t_now, False))

        self.prev_gray = cur_gray
        self.prev_time = t_now

        # Per-pair temporal confirmation & stability:
        #   - The SAME pair (id_a, id_b) must sustain real fighting motion!
        #   - NEVER ghost-fires on idle frames (`pair_evidence_now == False`, `ids=[]`, `0 px/s`)!
        triggered = False
        active_duration = 0.0
        stability_ratio = 0.0
        triggered_pair_ids: List[int] = []
        triggered_reasons: List[str] = []
        triggered_speed = 0.0

        stale_pairs: List[Tuple[int, int]] = []
        for pk, ps in self.pair_states.items():
            if (t_now - ps["last_t"]) > self.hold_grace_sec:
                stale_pairs.append(pk)
                continue
            dur = t_now - ps["since"]
            win = ps["window"]
            ok_f = sum(1 for _, flag in win if flag)
            stab = ok_f / float(max(len(win), 1))
            active_duration = max(active_duration, dur)
            stability_ratio = max(stability_ratio, stab)

            # Adaptive frame count for slow multi-module CPU loops (`main.py` at ~0.8–1.5 FPS):
            # fast loops (<= 0.45s/frame) still require >= 3 positive frames; slow loops require >= 2
            # spanning >= confirm_sec (0.85s) so real fights still confirm cleanly in main.py!
            if len(win) >= 2:
                avg_dt = max(0.0, (win[-1][0] - win[0][0]) / float(len(win) - 1))
            else:
                avg_dt = 0.0
            min_ok_frames = 2 if avg_dt >= 0.45 else 3

            if (
                ps["last_t"] == t_now
                and ok_f >= min_ok_frames
                and dur >= self.confirm_sec
                and stab >= self.min_stability_ratio
                and (t_now - self.last_trigger) >= self.cooldown_sec
            ):
                self.last_trigger = t_now
                self.confirmed_display_until = t_now + 3.5
                triggered_pair_ids = [pk[0], pk[1]]
                triggered_reasons = sorted(ps["reasons"]) or ["FIGHT"]
                triggered_speed = float(ps["max_speed"])
                self.last_reasons = list(triggered_reasons)
                self.last_involved_ids = list(triggered_pair_ids)
                triggered = True
                stale_pairs.append(pk)

        for pk in stale_pairs:
            self.pair_states.pop(pk, None)

        # Keep backward-compatible active_since mirror for HUD/external callers
        self.active_since = min((ps["since"] for ps in self.pair_states.values()), default=None)

        display_confirmed = triggered or (t_now <= self.confirmed_display_until)
        involved_ids = triggered_pair_ids if triggered else (sorted(involved_set) or (self.last_involved_ids if display_confirmed else []))
        max_speed = triggered_speed if triggered else max(speeds_obs, default=0.0)
        min_gap = 0.0 if min_pair_dist == float("inf") else min_pair_dist
        active_reasons = triggered_reasons if triggered else (self.last_reasons if display_confirmed and self.last_reasons else sorted(reasons_set))

        if pair_evidence_now or display_confirmed:
            speed_sc = float(np.clip(max_speed / max(self.min_wrist_speed_px_s * 1.8, 1.0), 0.0, 1.0))
            stab_sc = float(np.clip(stability_ratio if stability_ratio > 0 else 0.75, 0.0, 1.0))
            confidence = round(float(np.clip(max(0.45 * speed_sc + 0.35 * stab_sc + 0.20 * (len(active_reasons) / 2.0), best_sim_conf), 0.0, 0.99)), 3)
        else:
            confidence = 0.0

        if display_confirmed:
            status = "CONFIRMED"
        elif pair_evidence_now or self.active_since is not None:
            status = "CONFIRMING"
        else:
            status = "NORMAL"

        persons: List[Dict[str, Any]] = []
        boxes: List[Tuple[int, int, int, int]] = []
        annotations: List[Dict[str, Any]] = []
        for tid in involved_ids:
            if tid not in self.states:
                continue
            b = self.states[tid].box
            bi = (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))
            boxes.append(bi)
            persons.append({"track_id": tid, "bbox": bi, "status": status, "confidence": confidence})
            annotations.append({"track_id": tid, "bbox": bi, "label": f"ID {tid} | VIOLENCE", "status": status})

        details = ""
        if pair_evidence_now or display_confirmed:
            details = (
                f"ids={involved_ids};"
                f"reasons={'+'.join(active_reasons) if active_reasons else 'FIGHT'};"
                f"max_speed={max_speed:.0f}px/s;"
                f"gap={min_gap:.0f}px;"
                f"stab={stability_ratio:.2f}"
            )

        return {
            "event_type": "VIOLENCE",
            "detected": pair_evidence_now or display_confirmed,
            "suspicious": pair_evidence_now and not display_confirmed,
            "confirmed": triggered,
            "confidence": confidence,
            "status": status,
            "timestamp": t_now,
            "details": details,
            "persons": persons,
            "boxes": boxes,
            "keypoints": [],
            "annotations": annotations,
            "involved_ids": involved_ids,
            "reasons": active_reasons,
            "pair_lines": pair_lines,
            "strike_vectors": strike_vectors,
            "metrics": {
                "max_speed_px_s": round(max_speed, 1),
                "min_pair_dist_px": round(min_gap, 1),
                "active_duration": round(active_duration, 2),
                "stability_ratio": round(stability_ratio, 2),
                "persons_in_scene": len(current_ids),
                "dataset_ready": self._dataset_ready,
            },
            "error": None,
        }

    def annotate(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        if not result or result.get("status") not in ("CONFIRMING", "CONFIRMED"):
            return frame

        is_conf = result["status"] == "CONFIRMED"
        color = (0, 0, 255) if is_conf else (0, 130, 255)
        rtag = "+".join(result.get("reasons", [])[:2])
        speed = result.get("metrics", {}).get("max_speed_px_s", 0.0)

        for p1, p2 in result.get("pair_lines", []):
            cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
        for s_pt, e_pt in result.get("strike_vectors", []):
            cv2.arrowedLine(frame, s_pt, e_pt, (0, 255, 255), 2, tipLength=0.35)

        for p in result.get("persons", []):
            tid = p["track_id"]
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_conf else 2)
            lbl = (
                f"ID {tid} | VIOLENCE ALARM [{rtag}]"
                if is_conf
                else f"ID {tid} | VIOLENCE? ({speed:.0f}px/s)"
            )
            pos_y = max(24, y1 - 46)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2, cv2.LINE_AA)

        return frame

    def close(self) -> None:
        self._detach_embed_hook()
        self.states.clear()


ViolenceDetector = ViolenceMonitor


# ==============================================================================
# Standalone runner: `python violence_detector.py`
# Runs ONLY Violence Detection + exact 10s MP4 clip (5s before + 5s after) + sound
# ==============================================================================
def run_standalone(source: Any = 0, camera_id: str = "CAM_01", display: bool = True) -> None:
    pose_path = os.path.join(BASE_DIR, "yolo26n-pose.pt")
    obj_path = os.path.join(BASE_DIR, "yolo26n.pt")
    clips_dir = DEFAULT_CLIPS_DIR
    log_path = DEFAULT_LOG_PATH
    dataset_dir = DEFAULT_DATASET_DIR
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "positive"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "negative"), exist_ok=True)

    pose_model = YOLO(pose_path)
    obj_model = YOLO(obj_path) if os.path.isfile(obj_path) else None
    detector = ViolenceMonitor(enabled=True, locked=False, dataset_dir=dataset_dir, obj_model=obj_model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    buf: Deque[Tuple[float, np.ndarray]] = deque()
    pre_sec, post_sec = 5.0, 5.0
    out_fps = 10.0
    active_rec: Optional[Dict[str, Any]] = None
    toast_text = ""
    toast_until = -1e9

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

    def _save_sample(label: str, raw_frame: np.ndarray) -> None:
        nonlocal toast_text, toast_until
        target = os.path.join(dataset_dir, label)
        os.makedirs(target, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out = os.path.join(target, f"viol_{label[:3]}_{stamp}.jpg")
        cv2.imwrite(out, raw_frame)
        cnt = len([n for n in os.listdir(target) if n.lower().endswith(SUPPORTED_MEDIA_EXTS)])
        toast_text = f"SAVED VIOLENCE {label.upper()} (#{cnt}) - press 'r'"
        toast_until = time.monotonic() + 2.5
        print(f"[INFO] Saved violence {label} photo (#{cnt}): {out}", flush=True)

    print("AlertEye Violence Detector started | Press 'q' to quit.", flush=True)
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
                kcf = res[0].keypoints.conf.cpu().numpy() if res[0].keypoints.conf is not None else np.ones((len(boxes), kxy.shape[1]), dtype=np.float32)
                for i, (tid, bb) in enumerate(zip(ids, boxes)):
                    tracks.append({"track_id": int(tid), "bbox": tuple(float(v) for v in bb), "keypoints": kxy[i], "keypoints_conf": kcf[i]})

            v_res = detector.detect(orig, now=now, pose_tracks=tracks)

            if active_rec is not None:
                active_rec["frames"].append((now, orig))
                if now >= active_rec["end_time"]:
                    _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
                    active_rec = None

            if v_res["confirmed"]:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base = os.path.join(clips_dir, f"violence_{stamp}")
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
                details = f"cam={camera_id};{v_res['details']}"
                rel_clip = os.path.relpath(rec_clip, BASE_DIR)
                print(f"[ALERT] Violence detected | Clip: {rel_clip}", flush=True)
                _notify_violence_async("", rec_clip)

            if display:
                ann = orig.copy()
                for tr in tracks:
                    x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox"]]
                    cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 210, 90), 2)
                    cv2.putText(ann, f"ID {tr['track_id']}", (max(8, x1), max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 90), 2)
                detector.annotate(ann, v_res)
                st = v_res["status"]
                col = (0, 0, 255) if st == "CONFIRMED" else ((0, 140, 255) if st == "CONFIRMING" else (0, 200, 90))
                cv2.rectangle(ann, (0, 0), (ann.shape[1], 36), (18, 18, 18), -1)
                cv2.putText(ann, f"AlertEye VIOLENCE ONLY [{camera_id}] | IDs:{len(tracks)} | {st}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
                if active_rec is not None:
                    rem = max(0.0, active_rec["end_time"] - now)
                    if int(now * 2) % 2 == 0:
                        cv2.circle(ann, (20, 56), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(ann, f"REC (10s): VIOLENCE (+{rem:.1f}s)", (35, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 255), 2, cv2.LINE_AA)
                if toast_text and time.monotonic() <= toast_until:
                    cv2.putText(ann, toast_text, (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)
                cv2.putText(ann, "[p]Pos [n]Neg [r]Reload [q]Quit", (max(180, ann.shape[1] - 255), ann.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.imshow("AlertEye - Violence Detection Only", ann)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("p"), ord("P")):
                    _save_sample("positive", orig)
                elif key in (ord("n"), ord("N")):
                    _save_sample("negative", orig)
                elif key in (ord("r"), ord("R")):
                    detector.load_reference_dataset(dataset_dir)
                    toast_text = f"RELOADED: {detector.dataset_pos_count} pos / {detector.dataset_neg_count} neg"
                    toast_until = time.monotonic() + 2.5
    finally:
        if active_rec is not None:
            _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
        detector.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlertEye - Standalone Violence Detection")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), video file path, or RTSP URL")
    parser.add_argument("--camera-id", default="CAM_01")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_standalone(source=src, camera_id=args.camera_id, display=not args.no_display)
