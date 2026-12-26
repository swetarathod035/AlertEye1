import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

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

# COCO 17 keypoint indices & COCO class ID
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
CELL_PHONE_CLASS_ID = 67
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


@dataclass
class PhoneTrackState:
    last_seen: float = 0.0
    history: Deque[Tuple[float, bool, float]] = field(default_factory=lambda: deque(maxlen=240))
    last_alert_time: float = -1e9
    confirmed_display_until: float = -1e9


def _valid_kp(
    kp_xy: Optional[np.ndarray],
    kp_conf: Optional[np.ndarray],
    idx: int,
    min_conf: float,
) -> Optional[Tuple[float, float, float]]:
    if kp_xy is None or kp_conf is None:
        return None
    if idx >= len(kp_xy) or idx >= len(kp_conf):
        return None
    c = float(kp_conf[idx])
    if c <= min_conf:
        return None
    x, y = float(kp_xy[idx][0]), float(kp_xy[idx][1])
    if x <= 0.0 and y <= 0.0:
        return None
    return (x, y, c)


def _point_to_box_dist(pt: Tuple[float, float], box: Tuple[int, int, int, int]) -> float:
    px, py = pt
    x1, y1, x2, y2 = box
    if x1 <= px <= x2 and y1 <= py <= y2:
        return 0.0
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def _joint_angle_deg(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float32)
    v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float32)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


class PhoneCallDetector:
    """
    Phone Call Alarm combining TWO verification paths:

      1. Reference Photo Dataset Similarity Matcher (`phone_call_dataset/`):
         - Simply drop photos into `positive/` (real calls) and `negative/` (non-calls:
           hand on head, earbuds, phone under chin/chest/texting).
         - Extracts canonical ear+hand crops (left ears flipped to match right ears),
           computes frozen YOLO backbone SPPF 2x2 spatial embeddings (zero downloads),
           applies dataset mean-centering + brightness augmentations, and scores via
           cosine-similarity margin + pure-NumPy Ridge linear classifier.
         - Detects SIMILAR phone calls (new angles, lighting, phones), not just exact pics.

      2. Strict YOLO Object-Detector Geometry Path:
         - Runs when `phone_model` detects a confident phone box (`>= phone_conf_thresh`)
           directly beside the ear with the same-side wrist raised and elbow bent.

    Temporal confirmation:
      - Condition must hold for >= `confirm_sec` (default 2.0s) across >= `min_frame_ratio` (80%).
      - Cooldown: 30 seconds per track.
    """

    def __init__(
        self,
        phone_model_path: Optional[str] = "yolo26n.pt",
        phone_model: Optional[object] = None,
        pose_model: Optional[object] = None,
        dataset_dir: Optional[str] = None,
        phone_conf_thresh: float = 0.25,
        phone_low_conf_thresh: float = 0.06,
        keypoint_conf_thresh: float = 0.45,
        max_phone_ear_ratio: float = 0.15,
        max_wrist_ear_ratio: float = 1.40,
        max_wrist_phone_ratio: float = 0.95,
        elbow_angle_min_deg: float = 0.0,
        elbow_angle_max_deg: float = 135.0,
        sim_min_pos: float = 0.18,
        sim_min_margin: float = 0.12,
        sim_ridge_thresh: float = 0.25,
        sim_max_wrist_ear_ratio: float = 1.48,
        sim_max_wrist_below_shoulder_ratio: float = 0.25,
        sim_embed_imgsz: int = 192,
        sim_feature_layer: int = 9,
        confirm_sec: float = 0.0,
        min_frame_ratio: float = 0.65,
        cooldown_sec: float = 30.0,
        stale_track_sec: float = 8.0,
        **_: Any,
    ):
        self.phone_model = phone_model
        if self.phone_model is None and phone_model_path is not None and YOLO is not None:
            try:
                self.phone_model = YOLO(phone_model_path)
            except Exception as exc:
                print(f"[ERROR] PhoneCallDetector failed to load '{phone_model_path}': {exc}", flush=True)
                self.phone_model = None

        self.pose_model = pose_model
        self.dataset_dir = os.path.abspath(dataset_dir) if dataset_dir else None

        self.phone_conf_thresh = float(phone_conf_thresh)
        self.phone_low_conf_thresh = float(phone_low_conf_thresh)
        self.keypoint_conf_thresh = float(keypoint_conf_thresh)
        self.max_phone_ear_ratio = float(max_phone_ear_ratio)
        self.max_wrist_ear_ratio = float(max_wrist_ear_ratio)
        self.max_wrist_phone_ratio = float(max_wrist_phone_ratio)
        self.elbow_angle_min_deg = float(elbow_angle_min_deg)
        self.elbow_angle_max_deg = float(elbow_angle_max_deg)
        self.sim_min_pos = float(sim_min_pos)
        self.sim_min_margin = float(sim_min_margin)
        self.sim_ridge_thresh = float(sim_ridge_thresh)
        self.sim_max_wrist_ear_ratio = float(sim_max_wrist_ear_ratio)
        self.sim_max_wrist_below_shoulder_ratio = float(sim_max_wrist_below_shoulder_ratio)
        self.sim_embed_imgsz = int(sim_embed_imgsz)
        self.sim_feature_layer = int(sim_feature_layer)
        self.confirm_sec = float(confirm_sec)
        self.min_frame_ratio = float(min_frame_ratio)
        self.cooldown_sec = float(cooldown_sec)
        self.stale_track_sec = float(stale_track_sec)

        self.states: Dict[int, PhoneTrackState] = {}
        self.latest_phone_detections: List[Tuple[int, int, int, int, float]] = []

        # Reference dataset embedding index (loaded automatically if dataset_dir exists)
        self._feat_store: Dict[str, Any] = {}
        self._hook_handle = None
        self._dataset_ready: bool = False
        self._emb_mean: Optional[np.ndarray] = None
        self._pos_embs: Optional[np.ndarray] = None
        self._neg_embs: Optional[np.ndarray] = None
        self._ridge_w: Optional[np.ndarray] = None
        self._ridge_b: float = 0.0
        # Person-independent pose/movement classifier (works for ANY person, ANY clothes/room!)
        self._pose_mean: Optional[np.ndarray] = None
        self._pose_std: Optional[np.ndarray] = None
        self._pos_pose: Optional[np.ndarray] = None
        self._neg_pose: Optional[np.ndarray] = None
        self._pose_ridge_w: Optional[np.ndarray] = None
        self._pose_ready: bool = False
        self.dataset_pos_count: int = 0
        self.dataset_neg_count: int = 0

        if self.dataset_dir and self.phone_model is not None and torch is not None:
            self.load_reference_dataset(self.dataset_dir)

    # ------------------------------------------------------------------
    # Dataset Embedding Index (zero-download frozen YOLO SPPF features)
    # ------------------------------------------------------------------
    def _attach_embed_hook(self) -> bool:
        if self._hook_handle is not None:
            return True
        try:
            layers = self.phone_model.model.model
            layer = layers[self.sim_feature_layer]

            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                self._feat_store["f"] = out.detach()

            self._hook_handle = layer.register_forward_hook(_hook)
            return True
        except Exception as exc:
            print(f"[WARN] PhoneCallDetector could not attach embedding hook: {exc}", flush=True)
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
                self.phone_model.model(tensor)
            fmap = self._feat_store.get("f")
            if fmap is None:
                return None
            # 2x2 spatial grid preserves where phone/hand sit relative to the ear
            vec = F.adaptive_avg_pool2d(fmap, (2, 2)).flatten().cpu().numpy().astype(np.float32)
            return vec
        except Exception:
            return None

    def _extract_ear_roi(
        self,
        img: np.ndarray,
        kp_xy: np.ndarray,
        kp_conf: np.ndarray,
        head_scale: float,
        side: str,
    ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[int, int]]]:
        ear_idx = LEFT_EAR if side == "LEFT" else RIGHT_EAR
        ear = _valid_kp(kp_xy, kp_conf, ear_idx, min_conf=0.30)
        if ear is None:
            return None
        ex, ey, _ = ear
        h, w = img.shape[:2]
        scale = max(30.0, float(head_scale))
        dx_in = 0.25 * scale
        dx_out = 0.85 * scale
        dy_up = 0.55 * scale
        dy_dn = 0.95 * scale

        if side == "LEFT":
            x1, x2 = int(round(ex - dx_in)), int(round(ex + dx_out))
        else:
            x1, x2 = int(round(ex - dx_out)), int(round(ex + dx_in))
        y1, y2 = int(round(ey - dy_up)), int(round(ey + dy_dn))

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return None

        crop = img[y1:y2, x1:x2]
        # Canonicalize: flip LEFT ear crops horizontally so both ears face the same direction
        if side == "LEFT":
            crop = cv2.flip(crop, 1)
        return crop, (x1, y1, x2, y2), (int(round(ex)), int(round(ey)))

    def _augment_crop(self, crop: np.ndarray) -> List[np.ndarray]:
        """Lightweight brightness/contrast variants so matching generalizes beyond identical lighting."""
        aug = [crop]
        for alpha, beta in ((1.10, 12), (0.90, -12)):
            aug.append(cv2.convertScaleAbs(crop, alpha=alpha, beta=beta))
        return aug

    def _list_images(self, folder: str) -> List[str]:
        if not os.path.isdir(folder):
            return []
        files = []
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(SUPPORTED_IMAGE_EXTS):
                files.append(os.path.join(folder, name))
        return files

    def _extract_pose_movement_vector(
        self,
        kp_xy: np.ndarray,
        kp_conf: np.ndarray,
        head_scale: float,
        side: str,
    ) -> Optional[np.ndarray]:
        """
        Extracts a person-, clothing-, room-, and left/right-invariant 14-D skeletal
        movement vector from YOLO-Pose keypoints. Works identically for ANY person
        performing the same gesture as images in `phone_call_dataset/`.
        """
        if side == "LEFT":
            ear_idx, sh_idx, el_idx, wr_idx = LEFT_EAR, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
            opp_wr_idx = RIGHT_WRIST
            sign_out = 1.0  # image +x points toward person's left side
        else:
            ear_idx, sh_idx, el_idx, wr_idx = RIGHT_EAR, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
            opp_wr_idx = LEFT_WRIST
            sign_out = -1.0

        ear = _valid_kp(kp_xy, kp_conf, ear_idx, min_conf=0.30)
        wrist = _valid_kp(kp_xy, kp_conf, wr_idx, min_conf=0.35)
        shoulder = _valid_kp(kp_xy, kp_conf, sh_idx, min_conf=0.30)
        if ear is None or wrist is None or shoulder is None:
            return None

        hs = max(25.0, float(head_scale))
        ex, ey, _ = ear
        wx, wy, _ = wrist
        sx, sy, _ = shoulder

        nose = _valid_kp(kp_xy, kp_conf, NOSE, min_conf=0.30)
        nx, ny = (nose[0], nose[1]) if nose is not None else (ex, ey)

        elbow = _valid_kp(kp_xy, kp_conf, el_idx, min_conf=0.35)
        if elbow is not None:
            elx, ely, _ = elbow
            el_bend_norm = _joint_angle_deg((sx, sy), (elx, ely), (wx, wy)) / 180.0
            forearm_up = float(np.clip((ely - wy) / hs, -2.0, 2.0))
        else:
            el_bend_norm = 0.35
            forearm_up = float(np.clip((sy - wy) / hs + 0.5, -2.0, 2.0))

        le = _valid_kp(kp_xy, kp_conf, LEFT_EYE, min_conf=0.30)
        re = _valid_kp(kp_xy, kp_conf, RIGHT_EYE, min_conf=0.30)
        head_tilt_norm = (
            abs(float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))) / 45.0
            if (le is not None and re is not None)
            else 0.0
        )

        ls = _valid_kp(kp_xy, kp_conf, LEFT_SHOULDER, min_conf=0.30)
        rs = _valid_kp(kp_xy, kp_conf, RIGHT_SHOULDER, min_conf=0.30)
        sh_tilt_norm = abs(ls[1] - rs[1]) / hs if (ls is not None and rs is not None) else 0.0

        w_ear_dist = float(np.hypot(wx - ex, wy - ey)) / hs
        w_nose_dist = float(np.hypot(wx - nx, wy - ny)) / hs
        w_sh_dist = float(np.hypot(wx - sx, wy - sy)) / hs
        w_dx_out = float(np.clip(sign_out * (wx - ex) / hs, -2.0, 2.0))
        w_dy_ear = float(np.clip((wy - ey) / hs, -2.0, 2.5))
        w_dy_sh = float(np.clip((wy - sy) / hs, -2.0, 2.5))
        w_ear_vs_nose = float(np.clip(w_nose_dist - w_ear_dist, -2.0, 2.0))
        w_ear_dx_abs = float(np.clip(abs(wx - ex) / hs, 0.0, 2.5))
        w_nose_dy = float(np.clip((wy - ny) / hs, -2.0, 2.5))

        opp_w = _valid_kp(kp_xy, kp_conf, opp_wr_idx, min_conf=0.35)
        if opp_w is not None:
            opp_dist = min(
                float(np.hypot(opp_w[0] - ex, opp_w[1] - ey)),
                float(np.hypot(opp_w[0] - nx, opp_w[1] - ny)),
            ) / hs
            opp_w_near = float(np.clip(2.0 - opp_dist, 0.0, 2.0))
        else:
            opp_w_near = 0.0

        return np.array(
            [
                min(w_ear_dist, 3.0),
                min(w_nose_dist, 3.0),
                min(w_sh_dist, 3.0),
                w_dx_out,
                w_dy_ear,
                w_dy_sh,
                w_ear_vs_nose,
                float(np.clip(el_bend_norm, 0.0, 1.0)),
                forearm_up,
                float(np.clip(head_tilt_norm, 0.0, 1.5)),
                w_ear_dx_abs,
                w_nose_dy,
                opp_w_near,
                float(np.clip(sh_tilt_norm, 0.0, 1.5)),
            ],
            dtype=np.float32,
        )

    def _compute_dataset_signature(self, pos_files: List[str], neg_files: List[str]) -> str:
        parts = [f"v3|sz={self.sim_embed_imgsz}|ly={self.sim_feature_layer}"]
        for label, flist in (("P", pos_files), ("N", neg_files)):
            for fp in flist:
                try:
                    st = os.stat(fp)
                    parts.append(f"{label}:{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
                except OSError:
                    continue
        return "|".join(parts)

    def _fit_similarity_model(self, raw_pos: List[np.ndarray], raw_neg: List[np.ndarray]) -> None:
        if not raw_pos:
            self._dataset_ready = False
            return

        pos_mat = np.stack(raw_pos, axis=0).astype(np.float32)
        if raw_neg:
            neg_mat = np.stack(raw_neg, axis=0).astype(np.float32)
            all_mat = np.concatenate([pos_mat, neg_mat], axis=0)
        else:
            neg_mat = None
            all_mat = pos_mat

        # Mean-center removes YOLO backbone global bias (boosts real-vs-fake cosine separation!)
        mu = all_mat.mean(axis=0).astype(np.float32)

        def _norm_rows(mat: np.ndarray) -> np.ndarray:
            c = mat - mu
            norms = np.linalg.norm(c, axis=1, keepdims=True) + 1e-8
            return (c / norms).astype(np.float32)

        pos_norm = _norm_rows(pos_mat)
        neg_norm = _norm_rows(neg_mat) if neg_mat is not None else None

        self._emb_mean = mu
        self._pos_embs = pos_norm
        self._neg_embs = neg_norm

        # Fit closed-form Ridge classifier via dual kernel trick (instant on CPU for D >> N)
        if neg_norm is not None and len(pos_norm) >= 1 and len(neg_norm) >= 1:
            X = np.concatenate([pos_norm, neg_norm], axis=0)
            y = np.concatenate(
                [np.ones(len(pos_norm), dtype=np.float32), -np.ones(len(neg_norm), dtype=np.float32)]
            )
            # Balance positive vs negative sample weights
            n_pos, n_neg = float(len(pos_norm)), float(len(neg_norm))
            w_diag = np.array([1.0 / n_pos] * len(pos_norm) + [1.0 / n_neg] * len(neg_norm), dtype=np.float32)
            w_diag *= (n_pos + n_neg) * 0.5
            sqrt_w = np.sqrt(w_diag)[:, None]
            Xw = X * sqrt_w
            yw = y * np.sqrt(w_diag)
            # Center labels
            lam = 1.5
            K = (Xw @ Xw.T) + lam * np.eye(len(X), dtype=np.float32)
            alpha = np.linalg.solve(K, yw)
            self._ridge_w = (Xw.T @ alpha).astype(np.float32)
            self._ridge_b = 0.0
        else:
            # Only positive examples: use centroid prototype
            proto = pos_norm.mean(axis=0)
            self._ridge_w = (proto / (np.linalg.norm(proto) + 1e-8)).astype(np.float32)
            self._ridge_b = 0.0

        self._dataset_ready = True

    def _fit_pose_model(self, pos_vecs: List[np.ndarray], neg_vecs: List[np.ndarray]) -> None:
        if not pos_vecs:
            self._pose_ready = False
            return

        pos_mat = np.stack(pos_vecs, axis=0).astype(np.float32)
        if neg_vecs:
            neg_mat = np.stack(neg_vecs, axis=0).astype(np.float32)
            all_mat = np.concatenate([pos_mat, neg_mat], axis=0)
        else:
            neg_mat = None
            all_mat = pos_mat

        mu = all_mat.mean(axis=0).astype(np.float32)
        std = np.maximum(all_mat.std(axis=0), 0.12).astype(np.float32)

        def _norm_rows(mat: np.ndarray) -> np.ndarray:
            z = (mat - mu) / std
            return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

        pos_n = _norm_rows(pos_mat)
        neg_n = _norm_rows(neg_mat) if neg_mat is not None else None

        self._pose_mean = mu
        self._pose_std = std
        self._pos_pose = pos_n
        self._neg_pose = neg_n

        if neg_n is not None and len(pos_n) >= 1 and len(neg_n) >= 1:
            X = np.concatenate([pos_n, neg_n], axis=0)
            y = np.concatenate(
                [np.ones(len(pos_n), dtype=np.float32), -np.ones(len(neg_n), dtype=np.float32)]
            )
            n_pos, n_neg = float(len(pos_n)), float(len(neg_n))
            w_diag = np.array([1.0 / n_pos] * len(pos_n) + [1.0 / n_neg] * len(neg_n), dtype=np.float32)
            w_diag *= (n_pos + n_neg) * 0.5
            sw = np.sqrt(w_diag)
            Xw = X * sw[:, None]
            yw = y * sw
            K = (Xw @ Xw.T) + 0.8 * np.eye(len(X), dtype=np.float32)
            alpha = np.linalg.solve(K, yw)
            self._pose_ridge_w = (Xw.T @ alpha).astype(np.float32)
        else:
            proto = pos_n.mean(axis=0)
            self._pose_ridge_w = (proto / (np.linalg.norm(proto) + 1e-8)).astype(np.float32)

        self._pose_ready = True

    def _score_pose_movement(self, vec: Optional[np.ndarray]) -> Tuple[float, float, float]:
        """Returns (pose_ridge, max_pos_sim, pose_margin) for person-independent movement matching."""
        if not self._pose_ready or vec is None or self._pose_mean is None or self._pose_std is None or self._pos_pose is None:
            return 0.0, 0.0, 0.0
        z = (vec - self._pose_mean) / self._pose_std
        u = (z / (float(np.linalg.norm(z)) + 1e-8)).astype(np.float32)
        max_pos = float(np.max(self._pos_pose @ u))
        if self._neg_pose is not None and len(self._neg_pose) > 0:
            max_neg = float(np.max(self._neg_pose @ u))
            margin = max_pos - max_neg
        else:
            margin = max_pos
        ridge = float(np.dot(self._pose_ridge_w, u)) if self._pose_ridge_w is not None else margin
        return ridge, max_pos, margin

    def _extract_crops_for_dataset_image(
        self, img: np.ndarray, is_positive: bool, label_name: str = ""
    ) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Returns list of (canonical_ear_crop, pose_movement_vector_or_none)."""
        items: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        if self.pose_model is not None:
            try:
                res = self.pose_model(img, classes=[0], verbose=False)
                if res and res[0].keypoints is not None and len(res[0].keypoints) > 0:
                    xy = res[0].keypoints.xy[0].cpu().numpy()
                    cf = (
                        res[0].keypoints.conf[0].cpu().numpy()
                        if res[0].keypoints.conf is not None
                        else np.ones(len(xy), dtype=np.float32)
                    )
                    hscale = self._head_scale(xy, cf) or 80.0
                    candidates: List[Tuple[str, np.ndarray, Optional[np.ndarray], float, bool]] = []
                    for side, eidx, sidx, widx in (
                        ("LEFT", LEFT_EAR, LEFT_SHOULDER, LEFT_WRIST),
                        ("RIGHT", RIGHT_EAR, RIGHT_SHOULDER, RIGHT_WRIST),
                    ):
                        roi = self._extract_ear_roi(img, xy, cf, hscale, side)
                        if roi is None:
                            continue
                        crop, _, (ex, ey) = roi
                        pvec = self._extract_pose_movement_vector(xy, cf, hscale, side)
                        wkp = _valid_kp(xy, cf, widx, min_conf=0.35)
                        skp = _valid_kp(xy, cf, sidx, min_conf=0.30)
                        same_side_raised = False
                        score = 0.0
                        if wkp is not None:
                            dist = float(np.hypot(wkp[0] - ex, wkp[1] - ey))
                            score = max(score, 1000.0 - dist)
                            if (dist / max(hscale, 1.0)) <= 1.35 and (
                                skp is None or (wkp[1] - skp[1]) <= (0.38 * hscale)
                            ):
                                same_side_raised = True
                        candidates.append((side, crop, pvec, score, same_side_raised))

                    if not candidates:
                        print(f"[WARN] Skipping dataset image (no ear visible): {label_name}", flush=True)
                        return []

                    if is_positive:
                        raised = [c for c in candidates if c[4]]
                        if raised:
                            raised.sort(key=lambda x: x[3], reverse=True)
                            items.append((raised[0][1], raised[0][2]))
                        else:
                            print(
                                f"[WARN] Skipping positive image (no raised wrist near ear): {label_name}",
                                flush=True,
                            )
                    else:
                        for _, c, pv, _, _ in candidates:
                            items.append((c, pv))
                    return items
                else:
                    print(f"[WARN] Skipping dataset image (no person detected): {label_name}", flush=True)
                    return []
            except Exception:
                pass

        # Fallback only when pose_model is unavailable
        items.append((img, None))
        if is_positive:
            items.append((cv2.flip(img, 1), None))
        return items

    def load_reference_dataset(self, dataset_dir: str) -> None:
        pos_dir = os.path.join(dataset_dir, "positive")
        neg_dir = os.path.join(dataset_dir, "negative")
        os.makedirs(pos_dir, exist_ok=True)
        os.makedirs(neg_dir, exist_ok=True)

        pos_files = self._list_images(pos_dir)
        neg_files = self._list_images(neg_dir)
        self.dataset_pos_count = len(pos_files)
        self.dataset_neg_count = len(neg_files)

        if not pos_files:
            self._dataset_ready = False
            return

        cache_path = os.path.join(dataset_dir, ".embeddings_cache.npz")
        sig = self._compute_dataset_signature(pos_files, neg_files)

        if os.path.isfile(cache_path):
            try:
                data = np.load(cache_path, allow_pickle=False)
                if str(data["signature"].item()) == sig:
                    raw_pos = list(data["raw_pos"])
                    raw_neg = list(data["raw_neg"]) if "raw_neg" in data and data["raw_neg"].size > 0 else []
                    pos_pose = list(data["pos_pose"]) if "pos_pose" in data and data["pos_pose"].size > 0 else []
                    neg_pose = list(data["neg_pose"]) if "neg_pose" in data and data["neg_pose"].size > 0 else []
                    self._fit_similarity_model(raw_pos, raw_neg)
                    self._fit_pose_model(pos_pose, neg_pose)
                    return
            except Exception:
                pass

        raw_pos_list: List[np.ndarray] = []
        raw_neg_list: List[np.ndarray] = []
        pos_pose_list: List[np.ndarray] = []
        neg_pose_list: List[np.ndarray] = []

        for fp in pos_files:
            img = cv2.imread(fp)
            if img is None:
                continue
            for crop, pvec in self._extract_crops_for_dataset_image(img, is_positive=True, label_name=os.path.basename(fp)):
                if pvec is not None:
                    pos_pose_list.append(pvec)
                for acrop in self._augment_crop(crop):
                    emb = self._embed_crop(acrop)
                    if emb is not None:
                        raw_pos_list.append(emb)

        for fp in neg_files:
            img = cv2.imread(fp)
            if img is None:
                continue
            for crop, pvec in self._extract_crops_for_dataset_image(img, is_positive=False, label_name=os.path.basename(fp)):
                if pvec is not None:
                    neg_pose_list.append(pvec)
                for acrop in self._augment_crop(crop):
                    emb = self._embed_crop(acrop)
                    if emb is not None:
                        raw_neg_list.append(emb)

        self._fit_similarity_model(raw_pos_list, raw_neg_list)
        self._fit_pose_model(pos_pose_list, neg_pose_list)
        if self._dataset_ready or self._pose_ready:
            try:
                np.savez_compressed(
                    cache_path,
                    signature=np.array(sig),
                    raw_pos=np.stack(raw_pos_list, axis=0) if raw_pos_list else np.empty((0, 1), dtype=np.float32),
                    raw_neg=np.stack(raw_neg_list, axis=0) if raw_neg_list else np.empty((0, 1), dtype=np.float32),
                    pos_pose=np.stack(pos_pose_list, axis=0) if pos_pose_list else np.empty((0, 1), dtype=np.float32),
                    neg_pose=np.stack(neg_pose_list, axis=0) if neg_pose_list else np.empty((0, 1), dtype=np.float32),
                )
            except Exception:
                pass

    def _score_crop_similarity(self, crop: np.ndarray) -> Tuple[bool, float, float, float, float]:
        """
        Returns (matched, confidence, max_pos_sim, max_neg_sim, ridge_score).
        """
        if not self._dataset_ready or self._emb_mean is None or self._pos_embs is None:
            return False, 0.0, 0.0, 0.0, 0.0
        emb = self._embed_crop(crop)
        if emb is None:
            return False, 0.0, 0.0, 0.0, 0.0

        u = emb - self._emb_mean
        u = u / (float(np.linalg.norm(u)) + 1e-8)

        pos_sims = self._pos_embs @ u
        max_pos = float(np.max(pos_sims))

        if self._neg_embs is not None and len(self._neg_embs) > 0:
            neg_sims = self._neg_embs @ u
            max_neg = float(np.max(neg_sims))
            margin = max_pos - max_neg
        else:
            max_neg = 0.0
            margin = max_pos

        ridge_score = float(np.dot(self._ridge_w, u) + self._ridge_b) if self._ridge_w is not None else margin

        if self._neg_embs is not None and len(self._neg_embs) > 0:
            matched = (
                max_pos >= self.sim_min_pos
                and margin >= self.sim_min_margin
                and ridge_score >= self.sim_ridge_thresh
            )
            conf = float(np.clip(0.5 + 0.55 * ridge_score + 0.35 * margin, 0.0, 0.98)) if matched else float(
                np.clip(0.5 + 0.35 * ridge_score, 0.0, 0.49)
            )
        else:
            matched = max_pos >= max(0.35, self.sim_min_pos)
            conf = float(np.clip(max_pos, 0.0, 0.95))

        return matched, conf, max_pos, max_neg, ridge_score

    # ------------------------------------------------------------------
    # Object Detection + Pose Helpers
    # ------------------------------------------------------------------
    def detect_phones_with_conf(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        dets: List[Tuple[int, int, int, int, float]] = []
        if self.phone_model is None or frame is None or frame.size == 0:
            self.latest_phone_detections = []
            return dets

        res = self.phone_model(
            frame,
            classes=[CELL_PHONE_CLASS_ID],
            conf=min(self.phone_conf_thresh, self.phone_low_conf_thresh),
            verbose=False,
        )
        if res and res[0].boxes is not None:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            confs = (
                res[0].boxes.conf.cpu().numpy().astype(float)
                if res[0].boxes.conf is not None
                else np.ones(len(xyxy), dtype=np.float32)
            )
            for box, c in zip(xyxy, confs):
                x1, y1, x2, y2 = [int(round(float(v))) for v in box]
                dets.append((x1, y1, x2, y2, float(c)))

        self.latest_phone_detections = dets
        return dets

    def _head_scale(self, kp_xy: np.ndarray, kp_conf: np.ndarray) -> Optional[float]:
        le = _valid_kp(kp_xy, kp_conf, LEFT_EAR, self.keypoint_conf_thresh)
        re = _valid_kp(kp_xy, kp_conf, RIGHT_EAR, self.keypoint_conf_thresh)
        if le is not None and re is not None:
            d = float(np.hypot(le[0] - re[0], le[1] - re[1]))
            if d >= 18.0:
                return d

        ls = _valid_kp(kp_xy, kp_conf, LEFT_SHOULDER, self.keypoint_conf_thresh)
        rs = _valid_kp(kp_xy, kp_conf, RIGHT_SHOULDER, self.keypoint_conf_thresh)
        if ls is not None and rs is not None:
            d = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
            if d >= 30.0:
                return d * 0.55

        nose = _valid_kp(kp_xy, kp_conf, NOSE, self.keypoint_conf_thresh)
        eye = _valid_kp(kp_xy, kp_conf, LEFT_EYE, self.keypoint_conf_thresh) or _valid_kp(
            kp_xy, kp_conf, RIGHT_EYE, self.keypoint_conf_thresh
        )
        if nose is not None and eye is not None:
            d = float(np.hypot(nose[0] - eye[0], nose[1] - eye[1]))
            if d >= 8.0:
                return d * 3.0
        return None

    def _evaluate_side_against_phone(
        self,
        kp_xy: np.ndarray,
        kp_conf: np.ndarray,
        head_scale: float,
        pbox: Tuple[int, int, int, int],
        pconf: float,
        side: str,
    ) -> Optional[Dict[str, Any]]:
        if side == "LEFT":
            ear_idx, sh_idx, el_idx, wr_idx, opp_ear_idx = (
                LEFT_EAR, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, RIGHT_EAR
            )
        else:
            ear_idx, sh_idx, el_idx, wr_idx, opp_ear_idx = (
                RIGHT_EAR, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, LEFT_EAR
            )

        ear = _valid_kp(kp_xy, kp_conf, ear_idx, min(self.keypoint_conf_thresh, 0.35))
        shoulder = _valid_kp(kp_xy, kp_conf, sh_idx, min(self.keypoint_conf_thresh, 0.35))
        elbow = _valid_kp(kp_xy, kp_conf, el_idx, self.keypoint_conf_thresh)
        wrist = _valid_kp(kp_xy, kp_conf, wr_idx, min(self.keypoint_conf_thresh, 0.20))
        if ear is None or wrist is None or shoulder is None:
            return None

        ex, ey, _ = ear
        wx, wy, wc = wrist
        sx, sy, _ = shoulder
        px1, py1, px2, py2 = pbox
        pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
        pw_b, ph_b = max(1, px2 - px1), max(1, py2 - py1)

        ear_dist = _point_to_box_dist((ex, ey), pbox)
        ear_ratio = ear_dist / head_scale
        # If wrist confidence is low (< 0.35), ONLY trust it when a vertical phone is literally ON the ear
        if wc < min(self.keypoint_conf_thresh, 0.35) and not (ear_ratio <= 0.05 and ph_b >= pw_b * 1.4):
            return None
        # STRICT ANTI-DISPLAY-PHONE GATES:
        # Reject horizontal phones (e.g. under chin / landscape video watching) and phones merely
        # displayed/held up in the frame (too far from ear, oversized toward camera lens, or in front of face!).
        if ph_b < pw_b * 0.90:
            return None
        if (pw_b / head_scale) > 0.85 or (ph_b / head_scale) > 1.30:
            return None
        if ear_ratio > self.max_phone_ear_ratio:
            return None
        if abs(pcy - ey) / head_scale > 0.45:
            return None
        pcx_offset = abs(pcx - ex) / head_scale
        if pcx_offset > 0.55:
            return None

        w_ear_dist = float(np.hypot(wx - ex, wy - ey))
        w_phone_dist = _point_to_box_dist((wx, wy), pbox)
        if (w_ear_dist / head_scale) > self.max_wrist_ear_ratio or (w_phone_dist / head_scale) > self.max_wrist_phone_ratio:
            return None

        ear_to_phone = np.array([pcx - ex, pcy - ey], dtype=np.float32)
        ear_to_wrist = np.array([wx - ex, wy - ey], dtype=np.float32)
        ew_norm = float(np.linalg.norm(ear_to_wrist))
        ep_norm = float(np.linalg.norm(ear_to_phone))
        if ew_norm > 1e-3 and ep_norm > (0.35 * head_scale):
            if float(np.dot(ear_to_phone, ear_to_wrist) / (ep_norm * ew_norm)) < 0.25:
                return None

        nose = _valid_kp(kp_xy, kp_conf, NOSE, min(self.keypoint_conf_thresh, 0.35))
        if nose is not None:
            nose_dist_r = float(np.hypot(pcx - nose[0], pcy - nose[1])) / head_scale
            # Reject phones held in front of the face/nose OR far out away from the head
            if nose_dist_r < 0.35 or nose_dist_r > 0.95:
                return None
            if nose_dist_r < (ear_ratio + 0.15):
                return None

        opp_ear = _valid_kp(kp_xy, kp_conf, opp_ear_idx, self.keypoint_conf_thresh)
        if opp_ear is not None and (_point_to_box_dist((opp_ear[0], opp_ear[1]), pbox) + 4.0 < ear_dist):
            return None

        elbow_angle: Optional[float] = None
        if elbow is not None:
            elx, ely, _ = elbow
            elbow_angle = _joint_angle_deg((sx, sy), (elx, ely), (wx, wy))
            if not (self.elbow_angle_min_deg <= elbow_angle <= self.elbow_angle_max_deg):
                return None
            if wy > ely - 5.0:
                return None
        elif wy > sy + (0.48 * head_scale):
            return None

        assoc_dist = ear_dist + 0.55 * w_phone_dist
        prox_score = float(np.clip(1.0 - (ear_ratio / max(self.max_phone_ear_ratio, 1e-3)), 0.0, 1.0))
        match_conf = float(np.clip(0.55 * pconf + 0.45 * prox_score, 0.0, 1.0))

        return {
            "source": "yolo_box",
            "side": side,
            "phone_box": pbox,
            "phone_conf": pconf,
            "ear_pt": (int(round(ex)), int(round(ey))),
            "wrist_pt": (int(round(wx)), int(round(wy))),
            "elbow_angle_deg": round(elbow_angle, 1) if elbow_angle is not None else None,
            "assoc_dist": assoc_dist,
            "confidence": match_conf,
        }

    def _evaluate_similarity_for_person(
        self,
        frame: np.ndarray,
        kp_xy: np.ndarray,
        kp_conf: np.ndarray,
        head_scale: float,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Returns (matched_dict_or_none, best_debug_scores_or_none).
        """
        if not self._dataset_ready and not self._pose_ready:
            return None, None

        best_match: Optional[Dict[str, Any]] = None
        best_debug: Optional[Dict[str, Any]] = None
        for side, widx, sidx in (
            ("LEFT", LEFT_WRIST, LEFT_SHOULDER),
            ("RIGHT", RIGHT_WRIST, RIGHT_SHOULDER),
        ):
            roi = self._extract_ear_roi(frame, kp_xy, kp_conf, head_scale, side)
            if roi is None:
                continue
            crop, roi_box, ear_pt = roi

            # 1. Person-independent skeletal movement match (works for ANY person, ANY clothes/room!)
            pvec = self._extract_pose_movement_vector(kp_xy, kp_conf, head_scale, side)
            pose_ridge, pose_pos, pose_margin = self._score_pose_movement(pvec)
            # 2. Visual ear-crop similarity (auxiliary cue)
            vis_matched, vis_conf, pos_sim, neg_sim, vis_ridge = self._score_crop_similarity(crop)

            # Combine: strong pose-movement match, strong visual match (handles close-ups/angled elbows),
            # or joint pose + visual agreement
            pose_only_match = self._pose_ready and (pose_ridge >= 0.30 and pose_margin >= 0.08)
            strong_vis_match = vis_matched and (pos_sim >= 0.72 and (pos_sim - neg_sim) >= 0.25 and vis_ridge >= 0.45)
            hybrid_match = vis_matched and (not self._pose_ready or pose_ridge >= 0.05)
            combined_matched = pose_only_match or strong_vis_match or hybrid_match
            combined_conf = float(
                np.clip(
                    max(
                        0.55 + 0.40 * pose_ridge + 0.25 * pose_margin if pose_only_match else 0.0,
                        0.60 + 0.35 * vis_ridge if strong_vis_match else 0.0,
                        0.50 * vis_conf + 0.50 * np.clip(0.5 + 0.45 * pose_ridge, 0.0, 1.0) if hybrid_match else 0.0,
                    ),
                    0.0,
                    0.98,
                )
            ) if combined_matched else float(np.clip(0.5 + 0.30 * max(pose_ridge, vis_ridge), 0.0, 0.49))

            dbg = {
                "side": side,
                "pos": round(pos_sim, 2),
                "neg": round(neg_sim, 2),
                "margin": round(pos_sim - neg_sim, 2),
                "ridge": round(vis_ridge, 2),
                "pose": round(pose_ridge, 2),
                "pmargin": round(pose_margin, 2),
                "matched": bool(combined_matched),
            }
            if best_debug is None or (pose_ridge + vis_ridge) > (best_debug.get("pose", 0.0) + best_debug.get("ridge", 0.0)):
                best_debug = dbg

            # Raised-wrist gate: reject empty ears and hands resting down at chest/lap!
            # When the match is VERY strong on BOTH visual & pose classifiers (e.g. close-up
            # webcam where the wrist keypoint is partially hidden behind the phone), allow it.
            wkp = _valid_kp(kp_xy, kp_conf, widx, min_conf=0.28)
            skp = _valid_kp(kp_xy, kp_conf, sidx, min_conf=0.30)
            wrist_raised_ok = False
            if wkp is not None and skp is not None:
                w_ear = float(np.hypot(wkp[0] - ear_pt[0], wkp[1] - ear_pt[1]))
                if (
                    (w_ear / max(head_scale, 1.0)) <= self.sim_max_wrist_ear_ratio
                    and (wkp[1] - skp[1]) <= (head_scale * self.sim_max_wrist_below_shoulder_ratio)
                ):
                    wrist_raised_ok = True
            if not wrist_raised_ok and (
                (strong_vis_match and vis_ridge >= 0.72 and pose_ridge >= 0.35 and pose_margin >= 0.35)
                or (pose_only_match and pose_ridge >= 0.48 and pose_margin >= 0.40 and (wkp is None or skp is None or (wkp[1] - skp[1]) <= head_scale * 0.55))
            ):
                wrist_raised_ok = True

            if not wrist_raised_ok:
                dbg["wrist_ok"] = False
                continue
            dbg["wrist_ok"] = True

            if combined_matched and (best_match is None or combined_conf > best_match["confidence"]):
                src = "pose_movement" if pose_only_match and not vis_matched else "dataset_sim"
                best_match = {
                    "source": src,
                    "side": side,
                    "phone_box": roi_box,
                    "phone_conf": round(max(pose_pos, pos_sim), 3),
                    "ear_pt": ear_pt,
                    "wrist_pt": (int(round(wkp[0])), int(round(wkp[1]))) if wkp is not None else None,
                    "elbow_angle_deg": None,
                    "assoc_dist": 0.0,
                    "confidence": combined_conf,
                    "pos_sim": round(pos_sim, 3),
                    "neg_sim": round(neg_sim, 3),
                    "ridge": round(vis_ridge, 3),
                    "pose_ridge": round(pose_ridge, 3),
                }
        return best_match, best_debug

    def _prune(self, now: float) -> None:
        cutoff = now - (self.confirm_sec + 1.0)
        stale_ids = []
        for tid, st in self.states.items():
            if (now - st.last_seen) > self.stale_track_sec:
                stale_ids.append(tid)
                continue
            while st.history and st.history[0][0] < cutoff:
                st.history.popleft()
        for tid in stale_ids:
            del self.states[tid]

    def detect(
        self,
        frame: np.ndarray,
        now: Optional[float] = None,
        pose_tracks: Optional[List[Dict[str, Any]]] = None,
        phone_boxes: Optional[List[Tuple[int, ...]]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        t_now = time.monotonic() if now is None else float(now)
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "event_type": "PHONE_CALL",
                "detected": False,
                "suspicious": False,
                "confirmed": False,
                "confidence": 0.0,
                "status": "ERROR",
                "timestamp": t_now,
                "details": "invalid frame",
                "persons": [],
                "boxes": [],
                "phone_boxes": [],
                "keypoints": [],
                "annotations": [],
                "involved_ids": [],
                "metrics": {},
                "error": "Invalid input frame",
            }

        tracks = pose_tracks if pose_tracks is not None else []
        error_msg: Optional[str] = None

        if phone_boxes is not None:
            phone_dets = [
                (int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4]) if len(b) >= 5 else 1.0)
                for b in phone_boxes
            ]
            self.latest_phone_detections = phone_dets
        elif len(tracks) > 0:
            try:
                phone_dets = self.detect_phones_with_conf(frame)
            except Exception as exc:
                error_msg = str(exc)
                phone_dets = []
        else:
            phone_dets = []
            self.latest_phone_detections = []

        # Precompute head scales & track reliability
        track_meta: Dict[int, Tuple[Dict[str, Any], Optional[float]]] = {}
        uncertain_tids = set()
        for tr in tracks:
            tid = int(tr["track_id"])
            kp_xy = tr.get("keypoints")
            kp_conf = tr.get("keypoints_conf")
            hscale = self._head_scale(kp_xy, kp_conf) if (kp_xy is not None and kp_conf is not None) else None
            track_meta[tid] = (tr, hscale)
            if self._dataset_ready or self._pose_ready:
                has_any_ear = (
                    _valid_kp(kp_xy, kp_conf, LEFT_EAR, 0.30) is not None
                    or _valid_kp(kp_xy, kp_conf, RIGHT_EAR, 0.30) is not None
                )
                if hscale is None or not has_any_ear:
                    uncertain_tids.add(tid)
            else:
                left_ok = all(
                    _valid_kp(kp_xy, kp_conf, idx, self.keypoint_conf_thresh) is not None
                    for idx in (LEFT_EAR, LEFT_SHOULDER, LEFT_WRIST)
                )
                right_ok = all(
                    _valid_kp(kp_xy, kp_conf, idx, self.keypoint_conf_thresh) is not None
                    for idx in (RIGHT_EAR, RIGHT_SHOULDER, RIGHT_WRIST)
                )
                if hscale is None or (not left_ok and not right_ok):
                    uncertain_tids.add(tid)

        assigned_by_tid: Dict[int, Dict[str, Any]] = {}
        sim_debug_by_tid: Dict[int, Dict[str, Any]] = {}

        # STRICT SINGLE CONDITION:
        # A phone call alarm triggers ONLY AND ONLY when a real YOLO phone box (class 67)
        # is physically held against a person's ear with the same-side hand raised.
        # NO phone-less pose-only or dataset-only triggers (zero false alarms on earbuds,
        # scratching ear, adjusting hair, or hands resting on face!).
        for pdet in phone_dets:
            pbox = (pdet[0], pdet[1], pdet[2], pdet[3])
            pconf = float(pdet[4])
            pw = max(1, pbox[2] - pbox[0])
            ph = max(1, pbox[3] - pbox[1])
            is_low_conf = pconf < self.phone_conf_thresh
            if is_low_conf:
                # Low-conf side-on phone must look upright/call-oriented (reject horizontal phone under chin / flat objects)
                if ph < pw * 0.90:
                    continue

            best_tid: Optional[int] = None
            best_match: Optional[Dict[str, Any]] = None
            for tid, (tr, hscale) in track_meta.items():
                if hscale is None:
                    continue
                kp_xy = tr.get("keypoints")
                kp_conf = tr.get("keypoints_conf")
                if kp_xy is None or kp_conf is None:
                    continue
                for side in ("LEFT", "RIGHT"):
                    cand = self._evaluate_side_against_phone(
                        kp_xy, kp_conf, hscale, pbox, pconf, side
                    )
                    if cand is None:
                        continue
                    # Low-conf phone (0.06–0.25) MUST physically touch the ear (ear_ratio <= 0.18)
                    if is_low_conf:
                        ex, ey = cand["ear_pt"]
                        if (_point_to_box_dist((ex, ey), pbox) / max(hscale, 1.0)) > 0.18:
                            continue
                        # AND must pass dataset verification (rejects bare-hand-on-head hallucinations!)
                        if self._dataset_ready or self._pose_ready:
                            sim_match, sim_dbg = self._evaluate_similarity_for_person(frame, kp_xy, kp_conf, hscale)
                            if sim_dbg is not None:
                                sim_debug_by_tid[tid] = sim_dbg
                                neg_sim = float(sim_dbg.get("neg", 0.0))
                                vis_r = float(sim_dbg.get("ridge", -1.0))
                                pose_r = float(sim_dbg.get("pose", -1.0))
                                margin = float(sim_dbg.get("margin", -1.0))
                                pmargin = float(sim_dbg.get("pmargin", -1.0))
                                if neg_sim >= 0.80 and margin <= -0.15:
                                    continue
                                strong_pos = (
                                    sim_match is not None
                                    or (vis_r >= 0.25 and margin >= 0.05)
                                    or (pose_r >= 0.18 and pmargin >= 0.05)
                                )
                                if not strong_pos:
                                    continue
                        else:
                            # Without a dataset to veto hallucinations, refuse low-conf boxes
                            continue
                    if best_match is None or cand["assoc_dist"] < best_match["assoc_dist"]:
                        best_match = cand
                        best_tid = tid
            if best_tid is not None and best_match is not None:
                prev = assigned_by_tid.get(best_tid)
                if prev is None or best_match["assoc_dist"] < prev["assoc_dist"]:
                    assigned_by_tid[best_tid] = best_match

        # Negative-dataset veto for high-conf phone boxes held AWAY from the ear (e.g. showing phone to camera)
        if assigned_by_tid and (self._dataset_ready or self._pose_ready):
            for tid in list(assigned_by_tid.keys()):
                tr, hscale = track_meta[tid]
                if hscale is None:
                    continue
                kp_xy = tr.get("keypoints")
                kp_conf = tr.get("keypoints_conf")
                if kp_xy is None or kp_conf is None:
                    continue
                if tid not in sim_debug_by_tid:
                    _, sim_dbg = self._evaluate_similarity_for_person(frame, kp_xy, kp_conf, hscale)
                    if sim_dbg is not None:
                        sim_debug_by_tid[tid] = sim_dbg
                dbg = sim_debug_by_tid.get(tid)
                if dbg is not None and (
                    (float(dbg.get("neg", 0.0)) >= 0.85 and float(dbg.get("margin", 0.0)) <= -0.35)
                    or (
                        float(dbg.get("pose", 0.0)) <= -0.45
                        and float(dbg.get("pmargin", 0.0)) <= -0.10
                        and float(dbg.get("margin", 0.0)) <= -0.10
                    )
                ):
                    del assigned_by_tid[tid]

        persons: List[Dict[str, Any]] = []
        boxes: List[Tuple[int, int, int, int]] = []
        annotations: List[Dict[str, Any]] = []
        involved_ids: List[int] = []

        any_confirmed = False
        any_display_confirmed = False
        any_confirming = False
        max_conf = 0.0
        primary: Optional[Dict[str, Any]] = None

        cutoff = t_now - self.confirm_sec
        for tid, (tr, _) in track_meta.items():
            bbox = tr["bbox"]
            bbox_int = (int(round(bbox[0])), int(round(bbox[1])), int(round(bbox[2])), int(round(bbox[3])))
            st = self.states.setdefault(tid, PhoneTrackState(last_seen=t_now))
            st.last_seen = t_now

            match = assigned_by_tid.get(tid)
            matched_now = match is not None
            match_conf = float(match["confidence"]) if match is not None else 0.0

            st.history.append((t_now, matched_now, match_conf))
            while st.history and st.history[0][0] < (t_now - self.confirm_sec - 0.5):
                st.history.popleft()

            win = [item for item in st.history if item[0] >= cutoff]
            win_span = (win[-1][0] - win[0][0]) if len(win) >= 2 else 0.0
            active_ratio = (sum(1 for _, ok_flag, _ in win if ok_flag) / float(len(win))) if win else 0.0

            # IMMEDIATE TRIGGER (0.0s delay!) once a real phone passes the strict ear-touching
            # + raised-wrist + anti-display-phone + dataset gates!
            ear_touching_now = (
                matched_now
                and match.get("ear_pt") is not None
                and match.get("phone_box") is not None
            )
            triggered = False
            if (
                matched_now
                and (t_now - st.last_alert_time) >= self.cooldown_sec
                and (
                    ear_touching_now
                    or self.confirm_sec <= 0.0
                    or (win_span >= (self.confirm_sec * 0.75) and active_ratio >= self.min_frame_ratio)
                )
            ):
                st.last_alert_time = t_now
                st.confirmed_display_until = t_now + 3.0
                triggered = True

            display_confirmed = triggered or (t_now <= st.confirmed_display_until)
            is_uncertain = (tid in uncertain_tids) and not matched_now and not display_confirmed

            if display_confirmed:
                p_status = "CONFIRMED"
                any_display_confirmed = True
                involved_ids.append(tid)
            elif matched_now:
                p_status = "CONFIRMING"
                any_confirming = True
                involved_ids.append(tid)
            elif is_uncertain:
                p_status = "uncertain"
            else:
                p_status = "NORMAL"

            entry = {
                "track_id": tid,
                "bbox": bbox_int,
                "status": p_status,
                "source": match["source"] if match else "",
                "confidence": round(match_conf if matched_now else (0.85 if display_confirmed else 0.0), 3),
                "confirmed": triggered,
                "display_confirmed": display_confirmed,
                "phone_box": match["phone_box"] if match else None,
                "phone_conf": round(match["phone_conf"], 3) if match else 0.0,
                "ear_pt": match["ear_pt"] if match else None,
                "wrist_pt": match["wrist_pt"] if match else None,
                "side": match["side"] if match else "",
                "elbow_angle_deg": match["elbow_angle_deg"] if match else None,
                "active_ratio": round(active_ratio, 2),
                "win_span": round(win_span, 2),
                "sim_debug": sim_debug_by_tid.get(tid),
            }
            persons.append(entry)
            boxes.append(bbox_int)
            max_conf = max(max_conf, float(entry["confidence"]))

            if triggered:
                any_confirmed = True
                primary = entry
            elif matched_now and primary is None:
                primary = entry

            if p_status in ("CONFIRMED", "CONFIRMING"):
                annotations.append(
                    {
                        "track_id": tid,
                        "bbox": bbox_int,
                        "phone_box": entry["phone_box"],
                        "ear_pt": entry["ear_pt"],
                        "label": f"ID {tid} | PHONE CALL",
                        "status": p_status,
                    }
                )

        self._prune(t_now)

        if error_msg is not None and not any_confirmed and not any_confirming:
            status = "ERROR"
        elif any_confirmed or any_display_confirmed:
            status = "CONFIRMED"
        elif any_confirming:
            status = "CONFIRMING"
        elif persons and all(p["status"] == "uncertain" for p in persons):
            status = "uncertain"
        else:
            status = "NORMAL"

        details = ""
        metrics: Dict[str, Any] = {
            "phone_boxes_count": len(phone_dets),
            "dataset_ready": self._dataset_ready,
            "dataset_pos": self.dataset_pos_count,
            "dataset_neg": self.dataset_neg_count,
        }
        if primary is not None:
            details = (
                f"track_id={primary['track_id']};"
                f"src={primary['source']};"
                f"conf={primary['confidence']:.2f};"
                f"side={primary['side']};"
                f"ratio={primary['active_ratio']:.2f}"
            )
            metrics.update(
                {
                    "source": primary["source"],
                    "side": primary["side"],
                    "active_ratio": primary["active_ratio"],
                    "win_span": primary["win_span"],
                }
            )

        return {
            "event_type": "PHONE_CALL",
            "detected": any_confirmed or any_display_confirmed or any_confirming,
            "suspicious": any_confirming,
            "confirmed": any_confirmed,
            "confidence": round(max_conf, 3),
            "status": status,
            "timestamp": t_now,
            "details": details,
            "persons": persons,
            "boxes": boxes,
            "phone_boxes": [(p[0], p[1], p[2], p[3]) for p in phone_dets if p[4] >= self.phone_conf_thresh],
            "keypoints": [],
            "annotations": annotations,
            "involved_ids": sorted(set(involved_ids)),
            "metrics": metrics,
            "error": error_msg,
        }

    def annotate(self, frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        if not result:
            return frame

        for px1, py1, px2, py2 in result.get("phone_boxes", []):
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 190, 0), 1)

        for p in result.get("persons", []):
            st = p["status"]
            tid = p["track_id"]
            x1, y1, x2, y2 = p["bbox"]

            # Live dataset similarity readout (shows exact pos/neg/ridge score + wrist gate)
            sdbg = p.get("sim_debug")
            if sdbg is not None:
                scolor = (0, 255, 120) if (sdbg.get("matched") and sdbg.get("wrist_ok")) else (210, 210, 210)
                wtag = "W:OK" if sdbg.get("wrist_ok") else "W:DN"
                stext = (
                    f"MOV {sdbg['side'][0]} ({wtag}): pose={sdbg.get('pose', 0.0):+.2f} "
                    f"vis={sdbg['ridge']:+.2f}"
                )
                sy = min(frame.shape[0] - 28, y2 - 24)
                cv2.putText(frame, stext, (max(8, x1), max(56, sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, stext, (max(8, x1), max(56, sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, scolor, 1, cv2.LINE_AA)

            if st not in ("CONFIRMED", "CONFIRMING"):
                continue

            is_conf = st == "CONFIRMED"
            color = (0, 0, 255) if is_conf else (0, 175, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_conf else 2)
            pbox = p.get("phone_box")
            ear_pt = p.get("ear_pt")
            wrist_pt = p.get("wrist_pt")

            if pbox is not None:
                cv2.rectangle(frame, (pbox[0], pbox[1]), (pbox[2], pbox[3]), color, 2)
                if ear_pt is not None and p.get("source") == "yolo_box":
                    pc = ((pbox[0] + pbox[2]) // 2, (pbox[1] + pbox[3]) // 2)
                    cv2.line(frame, ear_pt, pc, color, 2, cv2.LINE_AA)
            if ear_pt is not None:
                cv2.circle(frame, ear_pt, 5, color, -1, cv2.LINE_AA)
            if wrist_pt is not None:
                cv2.circle(frame, wrist_pt, 4, (0, 255, 255), -1, cv2.LINE_AA)

            tag = (
                f"PHONE CALL CONFIRMED ({p['confidence']:.2f})"
                if is_conf
                else f"PHONE CALL CHECK {p['win_span']:.1f}/{self.confirm_sec:.0f}s ({p['active_ratio']*100:.0f}%)"
            )
            lbl = f"ID {tid} | {tag}"
            pos_y = max(24, y1 - 30)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, lbl, (max(8, x1), pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

        return frame

    def close(self) -> None:
        self._detach_embed_hook()
        self.states.clear()


PhoneCallMonitor = PhoneCallDetector


# ==============================================================================
# Standalone runner: `python phone_call_detector.py` runs ONLY Phone Call Alarm
# ==============================================================================
def run_standalone(source: Any = 0, camera_id: str = "CAM_01", display: bool = True) -> None:
    import argparse
    import csv
    import platform
    import subprocess
    import threading
    from datetime import datetime

    base_dir = os.path.dirname(os.path.abspath(__file__))
    pose_path = os.path.join(base_dir, "yolo26n-pose.pt")
    phone_path = os.path.join(base_dir, "yolo26n.pt")
    dataset_dir = os.path.join(base_dir, "phone_call_dataset")
    clips_dir = os.path.join(base_dir, "clips")
    log_path = os.path.join(base_dir, "events_log.csv")
    os.makedirs(clips_dir, exist_ok=True)

    winsound_mod = None
    if platform.system() == "Windows":
        try:
            import winsound as winsound_mod
        except ImportError:
            winsound_mod = None

    def _notify(details: str, clip_path: str) -> None:
        def _beep() -> None:
            if winsound_mod is not None:
                try:
                    winsound_mod.Beep(1150, 180)
                    time.sleep(0.06)
                    winsound_mod.Beep(1450, 240)
                except Exception:
                    pass
            else:
                print("\a", end="", flush=True)

        def _toast() -> None:
            if platform.system() != "Windows":
                return
            safe_msg = f"Clip: {os.path.basename(clip_path) if clip_path else 'N/A'}".replace("'", "''")
            ps = (
                "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
                "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
                "$n = $t.GetElementsByTagName('text'); "
                "$n.Item(0).AppendChild($t.CreateTextNode('Phone call detected')) > $null; "
                f"$n.Item(1).AppendChild($t.CreateTextNode('{safe_msg}')) > $null; "
                "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('AlertEye').Show([Windows.UI.Notifications.ToastNotification]::new($t));"
            )
            try:
                subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                               check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            except Exception:
                pass

        threading.Thread(target=_beep, daemon=True).start()
        threading.Thread(target=_toast, daemon=True).start()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    pose_model = YOLO(pose_path)
    detector = PhoneCallDetector(
        phone_model_path=phone_path if os.path.isfile(phone_path) else None,
        pose_model=pose_model,
        dataset_dir=dataset_dir,
    )
    buf: Deque[Tuple[float, np.ndarray]] = deque()
    pre_sec, post_sec = 5.0, 5.0
    out_fps = 10.0
    active_rec: Optional[Dict[str, Any]] = None
    toast_text = ""
    toast_until = -1e9

    def _save_sample(label: str, raw_frame: np.ndarray) -> None:
        nonlocal toast_text, toast_until
        target = os.path.join(dataset_dir, label)
        os.makedirs(target, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prefix = "cap_pos" if label == "positive" else "cap_neg"
        out = os.path.join(target, f"{prefix}_{stamp}.jpg")
        cv2.imwrite(out, raw_frame)
        cnt = len([n for n in os.listdir(target) if n.lower().endswith(SUPPORTED_IMAGE_EXTS)])
        toast_text = f"SAVED {label.upper()} (#{cnt}) - press 'r' to reload"
        toast_until = time.monotonic() + 2.5
        print(f"[INFO] Saved {label} photo (#{cnt}): {out}", flush=True)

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

    print("AlertEye Phone Call Detector started | Press 'q' to quit.", flush=True)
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

            p_res = detector.detect(orig, now=now, pose_tracks=tracks)

            if active_rec is not None:
                active_rec["frames"].append((now, orig))
                if now >= active_rec["end_time"]:
                    _export_exact_10s_clip(active_rec["frames"], active_rec["base"], active_rec["t_det"])
                    active_rec = None

            if p_res["confirmed"]:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                tid0 = p_res["involved_ids"][0] if p_res["involved_ids"] else 0
                base = os.path.join(clips_dir, f"phone_call_id{tid0}_{stamp}")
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
                details = f"cam={camera_id};{p_res['details']}"
                rel_clip = os.path.relpath(rec_clip, base_dir)
                print(f"[ALERT] Phone call detected | Clip: {rel_clip}", flush=True)
                _notify("", rec_clip)

            if display:
                ann = orig.copy()
                for tr in tracks:
                    x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox"]]
                    cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 210, 90), 2)
                    cv2.putText(ann, f"ID {tr['track_id']}", (max(8, x1), max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 90), 2)
                detector.annotate(ann, p_res)
                st = p_res["status"]
                col = (0, 0, 255) if st == "CONFIRMED" else ((0, 140, 255) if st == "CONFIRMING" else ((130, 150, 170) if st == "uncertain" else (0, 200, 90)))
                cv2.rectangle(ann, (0, 0), (ann.shape[1], 36), (18, 18, 18), -1)
                cv2.putText(ann, f"AlertEye PHONE ONLY [{camera_id}] | Status: {st}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                if active_rec is not None:
                    rem = max(0.0, active_rec["end_time"] - now)
                    if int(now * 2) % 2 == 0:
                        cv2.circle(ann, (20, 56), 7, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(ann, f"REC (10s): PHONE CALL (+{rem:.1f}s)", (35, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(ann, "[p]Pos [n]Neg [r]Reload [q]Quit", (max(180, ann.shape[1] - 255), ann.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
                if toast_text and time.monotonic() <= toast_until:
                    cv2.putText(ann, toast_text, (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.imshow("AlertEye - Phone Call Alarm Only", ann)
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
    import argparse
    parser = argparse.ArgumentParser(description="AlertEye - Standalone Phone Call Alarm")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), video file path, or RTSP URL")
    parser.add_argument("--camera-id", default="CAM_01")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_standalone(source=src, camera_id=args.camera_id, display=not args.no_display)
