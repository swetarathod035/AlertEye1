import argparse
import csv
import json
import os
import platform
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from fall_detector import DEFAULT_FALL_DATASET_DIR, FallDetector
from license_plate_detector import (
    DEFAULT_DATASET_DIR as DEFAULT_LP_DATASET_DIR,
    DEFAULT_LP_LOG_PATH,
    LicensePlateDetector,
    _log_plate_csv,
    _notify_plate_async,
)
from phone_call_detector import PhoneCallDetector
from violence_detector import DEFAULT_DATASET_DIR as DEFAULT_VIOL_DATASET_DIR, ViolenceMonitor

if platform.system() == "Windows":
    import winsound
else:
    winsound = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# GLOBAL CONFIG (independent module flags; Violence Detection stays LOCKED)
# ==============================================================================
CONFIG: Dict[str, Any] = {
    "camera_id": "CAM_01",
    "pose_model_path": os.path.join(BASE_DIR, "yolo26n-pose.pt"),
    "phone_model_path": os.path.join(BASE_DIR, "yolo26n.pt"),  # Swap with custom-trained phone model when ready
    "tracker_cfg": "bytetrack.yaml",
    "output_dir": os.path.join(BASE_DIR, "clips"),
    "log_path": os.path.join(BASE_DIR, "events_log.csv"),
    "pre_roll_sec": 5.0,
    "post_roll_sec": 5.0,
    "fallback_fps": 20.0,
    "enable_alerts": True,
    "enable_desktop_notification": True,
    "modules": {
        "fall_detection": {
            "enabled": True,
            "locked": False,
            "dataset_dir": DEFAULT_FALL_DATASET_DIR,
            "min_keypoint_conf": 0.42,
            "upright_angle_deg": 30.0,
            "waist_angle_deg": 48.0,
            "min_angle_delta_deg": 18.0,
            "waist_confirm_sec": 0.55,
            "fallen_angle_deg": 55.0,
            "sudden_window_sec": 2.0,
            "min_head_drop_norm": 0.22,
            "min_down_vel_norm": 0.42,
            "torso_foreshorten_ratio": 0.62,
            "bbox_collapse_ratio": 0.64,
            "post_fall_confirm_sec": 1.2,
            "min_stability_ratio": 0.62,
            "cooldown_sec": 15.0,
        },
        "phone_call_alarm": {
            "enabled": True,
            "locked": False,
            "dataset_dir": os.path.join(BASE_DIR, "phone_call_dataset"),
            "phone_conf_thresh": 0.25,
            "keypoint_conf_thresh": 0.45,
            "max_phone_ear_ratio": 0.15,
            "max_wrist_ear_ratio": 1.40,
            "max_wrist_phone_ratio": 0.95,
            "sim_min_pos": 0.18,
            "sim_min_margin": 0.12,
            "sim_ridge_thresh": 0.25,
            "confirm_sec": 0.0,
            "min_frame_ratio": 0.65,
            "cooldown_sec": 30.0,
        },
        "license_plate_detection": {
            "enabled": True,
            "locked": False,
            "dataset_dir": DEFAULT_LP_DATASET_DIR,
            "log_path": DEFAULT_LP_LOG_PATH,
            "det_conf_thresh": 0.42,
            "min_ocr_conf": 0.55,
            "cooldown_sec": 20.0,
            "enable_non_plate_ocr": True,
            "enable_easyocr": False,
            "non_plate_check_interval_sec": 1.2,
        },
        "violence_detection": {
            "enabled": True,
            "locked": False,
            "dataset_dir": DEFAULT_VIOL_DATASET_DIR,
            "max_pair_dist_px": 55.0,
            "max_pair_dist_ratio": 0.32,
            "max_flow_gap_px": 50.0,
            "max_flow_gap_ratio": 0.26,
            "max_scale_ratio": 2.6,
            "min_wrist_speed_h_s": 1.05,
            "min_wrist_speed_px_s": 290.0,
            "min_wrist_disp_px": 18.0,
            "min_approach_alignment": 0.48,
            "min_flow_speed_px_s": 215.0,
            "min_active_flow_ratio": 0.11,
            "max_flow_uniformity": 0.76,
            "confirm_sec": 0.85,
            "hold_grace_sec": 1.65,
            "min_stability_ratio": 0.65,
            "cooldown_sec": 20.0,
        },
    },
}

CSV_HEADER = ["timestamp", "event_type", "details", "clip_path"]


@dataclass
class ActiveIncidentRecording:
    event_type: str
    base_no_ext: str
    output_path: str
    t_det: float
    end_time: float
    width: int
    height: int
    frames: List[Tuple[float, np.ndarray]]


def _module_is_active(cfg: Dict[str, Any], name: str) -> bool:
    mod = cfg.get("modules", {}).get(name, {})
    return bool(mod.get("enabled", False)) and not bool(mod.get("locked", False))


def _status_result(event_type: str, now: float, status: str, message: str = "") -> Dict[str, Any]:
    return {
        "event_type": event_type,
        "detected": False,
        "suspicious": False,
        "confirmed": False,
        "confidence": 0.0,
        "status": status,
        "timestamp": now,
        "details": message,
        "persons": [],
        "boxes": [],
        "keypoints": [],
        "annotations": [],
        "involved_ids": [],
        "metrics": {},
        "error": message if status == "ERROR" else None,
    }


def _is_valid_frame(frame: Any) -> bool:
    return (
        frame is not None
        and isinstance(frame, np.ndarray)
        and frame.size > 0
        and frame.ndim == 3
        and frame.shape[0] > 0
        and frame.shape[1] > 0
        and frame.shape[2] == 3
    )


def _extract_pose_tracks(results: Any) -> List[Dict[str, Any]]:
    tracks: List[Dict[str, Any]] = []
    if not results or results[0].boxes is None or results[0].keypoints is None:
        return tracks

    boxes_obj = results[0].boxes
    kp_obj = results[0].keypoints
    boxes_xyxy = boxes_obj.xyxy.cpu().numpy()
    if len(boxes_xyxy) == 0:
        return tracks

    ids = (
        boxes_obj.id.cpu().numpy().astype(int)
        if boxes_obj.id is not None
        else np.arange(len(boxes_xyxy), dtype=int)
    )
    box_confs = (
        boxes_obj.conf.cpu().numpy().astype(float)
        if boxes_obj.conf is not None
        else np.ones(len(boxes_xyxy), dtype=np.float32)
    )
    kp_xy_all = kp_obj.xy.cpu().numpy()
    kp_conf_all = (
        kp_obj.conf.cpu().numpy()
        if kp_obj.conf is not None
        else np.ones((len(boxes_xyxy), kp_xy_all.shape[1]), dtype=np.float32)
    )

    for idx, (tid, bbox) in enumerate(zip(ids, boxes_xyxy)):
        tracks.append(
            {
                "track_id": int(tid),
                "bbox": (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                "box_conf": float(box_confs[idx]),
                "keypoints": kp_xy_all[idx],
                "keypoints_conf": kp_conf_all[idx],
            }
        )
    return tracks


def _ensure_csv_header(log_path: str) -> None:
    pass


def _log_event_csv(log_path: str, event_type: str, details: str, clip_path: str) -> None:
    pass


def _play_alert_sound(event_type: str) -> None:
    if winsound is not None:
        played = False
        try:
            if event_type == "VIOLENCE":
                for freq, dur in ((1600, 170), (1100, 140), (1600, 170), (1100, 140), (1800, 280)):
                    winsound.Beep(freq, dur)
                    time.sleep(0.03)
            elif event_type == "FALL":
                for freq, dur in ((1200, 220), (850, 200), (1300, 220), (850, 200), (1450, 320)):
                    winsound.Beep(freq, dur)
                    time.sleep(0.04)
            else:
                winsound.Beep(1150, 180)
                time.sleep(0.06)
                winsound.Beep(1450, 240)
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


def _show_windows_toast(title: str, message: str) -> None:
    if platform.system() != "Windows":
        return
    safe_title = title.replace("'", "''")
    safe_msg = message.replace("'", "''")
    ps_script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
        "$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
        "$textNodes = $template.GetElementsByTagName('text'); "
        f"$textNodes.Item(0).AppendChild($template.CreateTextNode('{safe_title}')) > $null; "
        f"$textNodes.Item(1).AppendChild($template.CreateTextNode('{safe_msg}')) > $null; "
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($template); "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('AlertEye').Show($toast);"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        pass


def _notify_async(event_type: str, details: str, clip_path: str, enable_toast: bool = True) -> None:
    threading.Thread(target=_play_alert_sound, args=(event_type,), daemon=True).start()
    if enable_toast:
        label_map = {
            "FALL": "Fall detected",
            "PHONE_CALL": "Phone call detected",
            "VIOLENCE": "Violence detected",
            "LICENSE_PLATE": "License plate detected",
        }
        title = label_map.get(event_type, f"{event_type.replace('_', ' ').title()} detected")
        msg = f"Clip: {os.path.basename(clip_path)}" if clip_path else "Detected"
        threading.Thread(target=_show_windows_toast, args=(title, msg), daemon=True).start()


def _open_video_writer(
    base_path_no_ext: str, fps: float, width: int, height: int
) -> Tuple[Optional[cv2.VideoWriter], str]:
    for codec, ext in (("mp4v", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")):
        out_path = f"{base_path_no_ext}{ext}"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer, out_path
        try:
            writer.release()
        except Exception:
            pass
    return None, f"{base_path_no_ext}.mp4"


def _estimate_fps(frame_buffer: Deque[Tuple[float, np.ndarray]], fallback_fps: float) -> float:
    if len(frame_buffer) >= 2:
        dt = frame_buffer[-1][0] - frame_buffer[0][0]
        if dt > 0.0:
            return float(np.clip((len(frame_buffer) - 1) / dt, 1.0, 60.0))
    return float(np.clip(fallback_fps, 1.0, 60.0))


def _pill_style(status: str) -> Tuple[Tuple[int, int, int], str]:
    if status == "CONFIRMED":
        return (0, 0, 255), "ALRT"
    if status == "PLATE_DETECTED":
        return (0, 200, 80), "PLAT"
    if status == "NOT_A_CAR_PLATE":
        return (0, 175, 255), "NOPL"
    if status == "CONFIRMING":
        return (0, 140, 255), "CHCK"
    if status == "uncertain":
        return (130, 150, 170), "UNCR"
    if status == "LOCKED/DISABLED":
        return (90, 90, 90), "LOCK"
    if status in ("ERROR", "OFF"):
        return (110, 110, 110), status[:4]
    return (0, 200, 90), "OK"


def _draw_hud(
    annotated: np.ndarray,
    camera_id: str,
    fps_display: float,
    person_count: int,
    detector_results: Dict[str, Dict[str, Any]],
    active_recordings: List[ActiveIncidentRecording],
    now: float,
) -> None:
    h, w = annotated.shape[:2]
    bar_h = 38
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)

    title = f"AlertEye [{camera_id}] | {fps_display:4.1f} FPS | IDs: {person_count}"
    cv2.putText(annotated, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

    pill_w, gap = 82, 5
    specs = (("FALL", "FALL"), ("PHON", "PHONE_CALL"), ("PLAT", "LICENSE_PLATE"), ("VIOL", "VIOLENCE"))
    total_pw = len(specs) * pill_w + (len(specs) - 1) * gap
    x_cursor = max(240, w - total_pw - 8)
    for label, key in specs:
        st = detector_results.get(key, {}).get("status", "OFF")
        color, short = _pill_style(st)
        cv2.rectangle(annotated, (x_cursor, 7), (x_cursor + pill_w, 31), color, -1)
        cv2.putText(
            annotated,
            f"{label}:{short}",
            (x_cursor + 4, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (10, 10, 10) if st in ("NORMAL", "PLATE_DETECTED", "NOT_A_CAR_PLATE") else (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        x_cursor += pill_w + gap

    if active_recordings:
        events = sorted(set(rec.event_type for rec in active_recordings))
        rec_text = f"REC (10s ORIG): {', '.join(events)}"
        if int(now * 2) % 2 == 0:
            cv2.circle(annotated, (20, bar_h + 22), 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(annotated, rec_text, (35, bar_h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, rec_text, (35, bar_h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2, cv2.LINE_AA)

    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, ts_str, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(annotated, ts_str, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)

    hint = "[p]Pos [n]Neg [r]Reload [q]Quit"
    cv2.putText(annotated, hint, (max(180, w - 315), h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(annotated, hint, (max(180, w - 315), h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)


class AlertEyePipeline:
    """
    Common pipeline:
      YOLO + ByteTrack person tracking -> YOLO-Pose (17 keypoints) -> independent modules:
        - Module 1: FALL DETECTION (strict keypoint posture + 3s post-fall confirmation)
        - Module 2: PHONE CALL ALARM (strict ear + wrist + bent elbow + 2s continuous)
        - Module 3: VIOLENCE DETECTION (LOCKED/DISABLED — never loaded, never run)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, **overrides: Any):
        self.cfg: Dict[str, Any] = json.loads(json.dumps(CONFIG))
        if config:
            for k, v in config.items():
                if k == "modules" and isinstance(v, dict):
                    for mk, mv in v.items():
                        self.cfg["modules"].setdefault(mk, {}).update(mv)
                else:
                    self.cfg[k] = v
        for k, v in overrides.items():
            if k == "modules" and isinstance(v, dict):
                for mk, mv in v.items():
                    self.cfg["modules"].setdefault(mk, {}).update(mv)
            else:
                self.cfg[k] = v

        self.camera_id = str(self.cfg["camera_id"])
        self.output_dir = os.path.abspath(self.cfg["output_dir"])
        self.log_path = os.path.abspath(self.cfg["log_path"])
        self.tracker_cfg = str(self.cfg.get("tracker_cfg", "bytetrack.yaml"))
        self.pre_roll_sec = float(self.cfg["pre_roll_sec"])
        self.post_roll_sec = float(self.cfg["post_roll_sec"])
        self.fallback_fps = float(self.cfg["fallback_fps"])
        self.enable_alerts = bool(self.cfg["enable_alerts"])
        self.enable_desktop_notification = bool(self.cfg["enable_desktop_notification"])

        os.makedirs(self.output_dir, exist_ok=True)
        _ensure_csv_header(self.log_path)

        # Load shared YOLO-Pose model only if at least one active module needs it
        self.fall_enabled = _module_is_active(self.cfg, "fall_detection")
        self.phone_enabled = _module_is_active(self.cfg, "phone_call_alarm")
        self.plate_enabled = _module_is_active(self.cfg, "license_plate_detection")
        self.violence_enabled = _module_is_active(self.cfg, "violence_detection")

        self.pose_model = None
        if self.fall_enabled or self.phone_enabled or self.violence_enabled:
            pose_path = self.cfg["pose_model_path"]
            if os.path.isfile(pose_path):
                try:
                    self.pose_model = YOLO(pose_path)
                except Exception as exc:
                    print(f"[ERROR] Failed to load pose model '{pose_path}': {exc}", flush=True)
            else:
                print(f"[ERROR] Pose model not found at '{pose_path}'.", flush=True)

        # Module 2: Phone Call Alarm (loads shared yolo26n.pt once for all modules)
        self.phone_call_detector: Optional[PhoneCallDetector] = None
        if self.phone_enabled:
            pcfg = self.cfg["modules"]["phone_call_alarm"]
            phone_path = self.cfg["phone_model_path"]
            try:
                self.phone_call_detector = PhoneCallDetector(
                    phone_model_path=phone_path if os.path.isfile(phone_path) else None,
                    pose_model=self.pose_model,
                    dataset_dir=pcfg.get("dataset_dir"),
                    phone_conf_thresh=pcfg.get("phone_conf_thresh", 0.25),
                    keypoint_conf_thresh=pcfg.get("keypoint_conf_thresh", 0.45),
                    max_phone_ear_ratio=pcfg.get("max_phone_ear_ratio", 0.15),
                    max_wrist_ear_ratio=pcfg.get("max_wrist_ear_ratio", 1.40),
                    max_wrist_phone_ratio=pcfg.get("max_wrist_phone_ratio", 0.95),
                    sim_min_pos=pcfg.get("sim_min_pos", 0.18),
                    sim_min_margin=pcfg.get("sim_min_margin", 0.12),
                    sim_ridge_thresh=pcfg.get("sim_ridge_thresh", 0.25),
                    confirm_sec=pcfg.get("confirm_sec", 0.0),
                    min_frame_ratio=pcfg.get("min_frame_ratio", 0.65),
                    cooldown_sec=pcfg.get("cooldown_sec", 30.0),
                )
            except Exception as exc:
                print(f"[ERROR] PhoneCallDetector init failed: {exc}", flush=True)
        else:
            pass

        # Shared yolo26n.pt reference (never loads a duplicate copy)
        shared_obj_model = self.phone_call_detector.phone_model if self.phone_call_detector is not None else None
        if shared_obj_model is None and (self.fall_enabled or self.plate_enabled or self.violence_enabled):
            obj_path = self.cfg["phone_model_path"]
            if os.path.isfile(obj_path):
                try:
                    shared_obj_model = YOLO(obj_path)
                except Exception as exc:
                    print(f"[WARN] Could not load shared YOLO model '{obj_path}': {exc}", flush=True)

        # Module 1: Fall Detection (5-method pose + bbox + Kaggle fall_dataset)
        self.fall_detector: Optional[FallDetector] = None
        if self.fall_enabled:
            fcfg = self.cfg["modules"]["fall_detection"]
            try:
                self.fall_detector = FallDetector(
                    min_keypoint_conf=fcfg.get("min_keypoint_conf", 0.42),
                    upright_angle_deg=fcfg.get("upright_angle_deg", 30.0),
                    waist_angle_deg=fcfg.get("waist_angle_deg", 48.0),
                    min_angle_delta_deg=fcfg.get("min_angle_delta_deg", 18.0),
                    waist_confirm_sec=fcfg.get("waist_confirm_sec", 0.55),
                    fallen_angle_deg=fcfg.get("fallen_angle_deg", 55.0),
                    sudden_window_sec=fcfg.get("sudden_window_sec", 2.0),
                    min_head_drop_norm=fcfg.get("min_head_drop_norm", 0.22),
                    min_down_vel_norm=fcfg.get("min_down_vel_norm", 0.42),
                    torso_foreshorten_ratio=fcfg.get("torso_foreshorten_ratio", 0.62),
                    bbox_collapse_ratio=fcfg.get("bbox_collapse_ratio", 0.64),
                    post_fall_confirm_sec=fcfg.get("post_fall_confirm_sec", 1.2),
                    min_stability_ratio=fcfg.get("min_stability_ratio", 0.62),
                    cooldown_sec=fcfg.get("cooldown_sec", 15.0),
                    dataset_dir=fcfg.get("dataset_dir", DEFAULT_FALL_DATASET_DIR),
                    obj_model=shared_obj_model,
                )
            except Exception as exc:
                print(f"[ERROR] FallDetector init failed: {exc}", flush=True)
        else:
            pass

        # Module 3: License Plate Detection (VERIFIED / UNVERIFIED / NOT_A_CAR_PLATE)
        self.license_plate_detector: Optional[LicensePlateDetector] = None
        if self.plate_enabled:
            lcfg = self.cfg["modules"]["license_plate_detection"]
            try:
                self.license_plate_detector = LicensePlateDetector(
                    dataset_dir=lcfg.get("dataset_dir", DEFAULT_LP_DATASET_DIR),
                    log_path=lcfg.get("log_path", DEFAULT_LP_LOG_PATH),
                    det_conf_thresh=lcfg.get("det_conf_thresh", 0.42),
                    min_ocr_conf=lcfg.get("min_ocr_conf", 0.55),
                    cooldown_sec=lcfg.get("cooldown_sec", 20.0),
                    enable_non_plate_ocr=lcfg.get("enable_non_plate_ocr", True),
                    enable_easyocr=lcfg.get("enable_easyocr", False),
                    non_plate_check_interval_sec=lcfg.get("non_plate_check_interval_sec", 1.2),
                    phone_model=shared_obj_model,
                )
            except Exception as exc:
                print(f"[ERROR] LicensePlateDetector init failed: {exc}", flush=True)
        else:
            pass

        # Module 4: Violence Detection (UNLOCKED multi-signal: pose strikes + optical flow + optional dataset)
        self.violence_detector: Optional[ViolenceMonitor] = None
        if self.violence_enabled:
            vcfg = self.cfg["modules"]["violence_detection"]
            try:
                self.violence_detector = ViolenceMonitor(
                    enabled=True,
                    locked=False,
                    dataset_dir=vcfg.get("dataset_dir", DEFAULT_VIOL_DATASET_DIR),
                    obj_model=shared_obj_model,
                    max_pair_dist_px=vcfg.get("max_pair_dist_px", 55.0),
                    max_pair_dist_ratio=vcfg.get("max_pair_dist_ratio", 0.32),
                    max_flow_gap_px=vcfg.get("max_flow_gap_px", 50.0),
                    max_flow_gap_ratio=vcfg.get("max_flow_gap_ratio", 0.26),
                    max_scale_ratio=vcfg.get("max_scale_ratio", 2.6),
                    min_wrist_speed_h_s=vcfg.get("min_wrist_speed_h_s", 1.05),
                    min_wrist_speed_px_s=vcfg.get("min_wrist_speed_px_s", 290.0),
                    min_wrist_disp_px=vcfg.get("min_wrist_disp_px", 18.0),
                    min_approach_alignment=vcfg.get("min_approach_alignment", 0.48),
                    min_flow_speed_px_s=vcfg.get("min_flow_speed_px_s", 215.0),
                    min_active_flow_ratio=vcfg.get("min_active_flow_ratio", 0.11),
                    max_flow_uniformity=vcfg.get("max_flow_uniformity", 0.76),
                    confirm_sec=vcfg.get("confirm_sec", 0.85),
                    hold_grace_sec=vcfg.get("hold_grace_sec", 1.65),
                    min_stability_ratio=vcfg.get("min_stability_ratio", 0.65),
                    cooldown_sec=vcfg.get("cooldown_sec", 20.0),
                )
            except Exception as exc:
                print(f"[ERROR] ViolenceMonitor init failed: {exc}", flush=True)
        else:
            pass

        self.original_buffer: Deque[Tuple[float, np.ndarray]] = deque()
        self.active_recordings: List[ActiveIncidentRecording] = []
        self._last_error_print: Dict[str, float] = {}
        self._last_frame_time: Optional[float] = None
        self._fps_ema: float = 0.0

    def _report_error_throttled(self, key: str, exc: Exception, now: float, interval_sec: float = 5.0) -> None:
        if (now - self._last_error_print.get(key, -1e9)) >= interval_sec:
            self._last_error_print[key] = now
            print(f"[ERROR] {key}: {exc}", flush=True)

    def _prune_buffer(self, now: float) -> None:
        cutoff = now - self.pre_roll_sec - 0.5
        while self.original_buffer and self.original_buffer[0][0] < cutoff:
            self.original_buffer.popleft()

    def _export_recording(self, rec: ActiveIncidentRecording, reason: str = "Saved") -> None:
        if not rec.frames:
            return
        out_fps = 10.0
        t_start = rec.t_det - self.pre_roll_sec
        total_out = int(round((self.pre_roll_sec + self.post_roll_sec) * out_fps))
        writer, clip_path = _open_video_writer(rec.base_no_ext, out_fps, rec.width, rec.height)
        if writer is None:
            print(f"[ERROR] Could not open VideoWriter for '{rec.base_no_ext}.mp4'", flush=True)
            return

        ts_arr = [t for t, _ in rec.frames]
        n = len(rec.frames)
        idx = 0
        for k in range(total_out):
            target_t = t_start + (k / out_fps)
            while idx + 1 < n and abs(ts_arr[idx + 1] - target_t) <= abs(ts_arr[idx] - target_t):
                idx += 1
            f_out = rec.frames[idx][1]
            if f_out.shape[:2] != (rec.height, rec.width):
                f_out = cv2.resize(f_out, (rec.width, rec.height))
            writer.write(f_out)
        writer.release()

    def _update_recordings(
        self,
        original_frame: np.ndarray,
        now: float,
        skip_event_types: Optional[set] = None,
    ) -> None:
        still_active: List[ActiveIncidentRecording] = []
        for rec in self.active_recordings:
            if not (skip_event_types and rec.event_type in skip_event_types):
                rec.frames.append((now, original_frame))

            if now >= rec.end_time:
                try:
                    self._export_recording(rec, reason="Saved")
                except Exception as exc:
                    print(f"[WARN] Error exporting clip '{rec.output_path}': {exc}", flush=True)
            else:
                still_active.append(rec)
        self.active_recordings = still_active

    def _start_incident_recording(
        self, event_type: str, involved_ids: List[int], original_frame: np.ndarray, now: float,
        base_override: Optional[str] = None,
    ) -> Tuple[str, str]:
        if base_override:
            base_no_ext = base_override
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            id_suffix = f"_id{involved_ids[0]}" if involved_ids else ""
            base_no_ext = os.path.join(self.output_dir, f"{event_type.lower()}{id_suffix}_{stamp}")

        os.makedirs(self.output_dir, exist_ok=True)
        h, w = original_frame.shape[:2]
        clip_path = f"{base_no_ext}.mp4"
        pre_frames = [(t, bf) for t, bf in self.original_buffer if t >= now - self.pre_roll_sec]
        if not pre_frames:
            pre_frames = [(now, original_frame)]

        self.active_recordings.append(
            ActiveIncidentRecording(
                event_type=event_type,
                base_no_ext=base_no_ext,
                output_path=clip_path,
                t_det=now,
                end_time=now + self.post_roll_sec,
                width=w,
                height=h,
                frames=pre_frames,
            )
        )
        return clip_path, ""

    def _handle_confirmed_event(self, result: Dict[str, Any], original_frame: np.ndarray, now: float) -> None:
        event_type = str(result.get("event_type", "UNKNOWN"))
        involved_ids = list(result.get("involved_ids", []))
        conf = float(result.get("confidence", 0.0))

        # License Plate events use a clean 10s MP4 clip + chime
        if event_type == "LICENSE_PLATE":
            plate_txt = str(result.get("plate_text", "UNKNOWN"))
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_no_ext = os.path.join(self.output_dir, f"plate_{plate_txt}_{stamp}")
            clip_path, _ = self._start_incident_recording(
                event_type, involved_ids, original_frame, now, base_override=base_no_ext
            )
            rel_clip = os.path.relpath(clip_path, BASE_DIR)
            print(f"[ALERT] License plate detected ({plate_txt}) | Clip: {rel_clip}", flush=True)
            if self.enable_alerts:
                _notify_plate_async("PLATE_DETECTED", plate_txt, "", clip_path)
            return

        clip_path, _ = self._start_incident_recording(event_type, involved_ids, original_frame, now)
        rel_clip = os.path.relpath(clip_path, BASE_DIR)
        label_map = {
            "FALL": "Fall detected",
            "PHONE_CALL": "Phone call detected",
            "VIOLENCE": "Violence detected",
        }
        msg_label = label_map.get(event_type, f"{event_type.replace('_', ' ').title()} detected")
        print(f"[ALERT] {msg_label} | Clip: {rel_clip}", flush=True)
        if self.enable_alerts:
            _notify_async(event_type, "", clip_path, self.enable_desktop_notification)

    def _run_pose_tracking(self, frame: np.ndarray, now: float) -> Optional[List[Dict[str, Any]]]:
        if self.pose_model is None:
            return None
        try:
            results = self.pose_model.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                classes=[0],
                verbose=False,
            )
            return _extract_pose_tracks(results)
        except Exception as exc:
            self._report_error_throttled("ByteTrackPose", exc, now)
            return None

    def process_frame(self, frame: np.ndarray, now: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Dict[str, Any]]]:
        t_now = time.monotonic() if now is None else float(now)

        if self._last_frame_time is not None:
            dt = t_now - self._last_frame_time
            if dt > 1e-4:
                inst_fps = 1.0 / dt
                self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
        self._last_frame_time = t_now

        # Clean original frame preserved for snapshot and 10s pre/post-roll clip
        original_frame = frame.copy()
        self.original_buffer.append((t_now, original_frame))
        self._prune_buffer(t_now)

        pose_tracks = self._run_pose_tracking(original_frame, t_now)
        person_count = len(pose_tracks) if pose_tracks is not None else 0

        # Module 1: Fall Detection
        if self.fall_detector is not None:
            try:
                fall_result = self.fall_detector.detect(original_frame, now=t_now, pose_tracks=pose_tracks)
            except Exception as exc:
                self._report_error_throttled("FallDetector", exc, t_now)
                fall_result = _status_result("FALL", t_now, "ERROR", str(exc))
        else:
            fall_result = _status_result("FALL", t_now, "OFF", "disabled")

        # Module 2: Phone Call Alarm
        if self.phone_call_detector is not None:
            try:
                phone_result = self.phone_call_detector.detect(original_frame, now=t_now, pose_tracks=pose_tracks)
            except Exception as exc:
                self._report_error_throttled("PhoneCallDetector", exc, t_now)
                phone_result = _status_result("PHONE_CALL", t_now, "ERROR", str(exc))
        else:
            phone_result = _status_result("PHONE_CALL", t_now, "OFF", "disabled")

        # Module 3: License Plate Detection (VERIFIED / UNVERIFIED / NOT_A_CAR_PLATE)
        if self.license_plate_detector is not None:
            try:
                plate_result = self.license_plate_detector.detect(original_frame, now=t_now)
            except Exception as exc:
                self._report_error_throttled("LicensePlateDetector", exc, t_now)
                plate_result = _status_result("LICENSE_PLATE", t_now, "ERROR", str(exc))
        else:
            plate_result = _status_result("LICENSE_PLATE", t_now, "OFF", "disabled")

        # Module 4: Violence Detection (multi-signal: pose strikes + optical flow + optional dataset)
        if self.violence_detector is not None:
            try:
                violence_result = self.violence_detector.detect(original_frame, now=t_now, pose_tracks=pose_tracks)
            except Exception as exc:
                self._report_error_throttled("ViolenceMonitor", exc, t_now)
                violence_result = _status_result("VIOLENCE", t_now, "ERROR", str(exc))
        else:
            violence_result = _status_result("VIOLENCE", t_now, "LOCKED/DISABLED", "locked by config")

        results_map = {
            "FALL": fall_result,
            "PHONE_CALL": phone_result,
            "LICENSE_PLATE": plate_result,
            "VIOLENCE": violence_result,
        }

        # Keep terminal clean (not-a-plate text still shows on the video window overlay)

        started_events = set()
        for res in results_map.values():
            if res.get("confirmed"):
                started_events.add(str(res.get("event_type", "")))
                self._handle_confirmed_event(res, original_frame, t_now)

        self._update_recordings(original_frame, t_now, skip_event_types=started_events)

        annotated = original_frame.copy()
        if pose_tracks:
            for tr in pose_tracks:
                x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox"]]
                tid = int(tr["track_id"])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 90), 2)
                cv2.putText(
                    annotated,
                    f"ID {tid}",
                    (max(8, x1), max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 210, 90),
                    2,
                    cv2.LINE_AA,
                )

        if self.fall_detector is not None:
            try:
                self.fall_detector.annotate(annotated, fall_result)
            except Exception as exc:
                self._report_error_throttled("FallAnnotate", exc, t_now)

        if self.phone_call_detector is not None:
            try:
                self.phone_call_detector.annotate(annotated, phone_result)
            except Exception as exc:
                self._report_error_throttled("PhoneAnnotate", exc, t_now)

        if self.license_plate_detector is not None:
            try:
                self.license_plate_detector.annotate(annotated, plate_result)
            except Exception as exc:
                self._report_error_throttled("PlateAnnotate", exc, t_now)

        if self.violence_detector is not None:
            try:
                self.violence_detector.annotate(annotated, violence_result)
            except Exception as exc:
                self._report_error_throttled("ViolenceAnnotate", exc, t_now)

        _draw_hud(annotated, self.camera_id, self._fps_ema, person_count, results_map, self.active_recordings, t_now)
        return annotated, results_map

    def close(self) -> None:
        for rec in self.active_recordings:
            try:
                self._export_recording(rec, reason="Finalized")
            except Exception as exc:
                print(f"[WARN] Error closing clip '{rec.output_path}': {exc}", flush=True)
        self.active_recordings.clear()
        if self.fall_detector is not None:
            self.fall_detector.close()
        if self.phone_call_detector is not None:
            self.phone_call_detector.close()
        if self.license_plate_detector is not None:
            self.license_plate_detector.close()
        if self.violence_detector is not None:
            self.violence_detector.close()


def run_monitor(
    source: Any = 0,
    camera_id: str = "CAM_01",
    display: bool = True,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    cap_fps = cap.get(cv2.CAP_PROP_FPS)
    fallback_fps = float(cap_fps) if cap_fps and 1.0 <= cap_fps <= 120.0 else 20.0

    pipeline = AlertEyePipeline(camera_id=camera_id, fallback_fps=fallback_fps)

    is_stream = isinstance(source, int) or (isinstance(source, str) and "://" in source)
    max_bad_frames = 30 if is_stream else 3
    bad_frames = 0

    print("AlertEye started | Press 'q' to quit.", flush=True)

    dataset_dir = pipeline.cfg.get("modules", {}).get("phone_call_alarm", {}).get("dataset_dir")
    lp_dataset_dir = pipeline.cfg.get("modules", {}).get("license_plate_detection", {}).get("dataset_dir")
    toast_text = ""
    toast_until = -1e9

    def _save_dataset_frame(label: str, raw_frame: np.ndarray) -> None:
        nonlocal toast_text, toast_until
        if not dataset_dir:
            return
        target_dir = os.path.join(dataset_dir, label)
        os.makedirs(target_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prefix = "cap_pos" if label == "positive" else "cap_neg"
        out_path = os.path.join(target_dir, f"{prefix}_{stamp}.jpg")
        try:
            cv2.imwrite(out_path, raw_frame)
            count = len(
                [n for n in os.listdir(target_dir) if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))]
            )
            toast_text = f"SAVED {label.upper()} (#{count}) - press 'r' to reload"
            toast_until = time.monotonic() + 2.5
            print(f"[ALERT] Saved {label} photo (#{count})", flush=True)
        except Exception as exc:
            print(f"[ERROR] Failed to save {label} photo: {exc}", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or not _is_valid_frame(frame):
                bad_frames += 1
                if not is_stream:
                    break
                if bad_frames == 1 or bad_frames % 10 == 0:
                    print(f"[WARN] Invalid/empty frame ({bad_frames}/{max_bad_frames}).", flush=True)
                if bad_frames >= max_bad_frames:
                    print("[ERROR] Too many consecutive invalid frames. Stopping.", flush=True)
                    break
                time.sleep(0.03)
                continue

            bad_frames = 0
            raw_original = frame.copy()
            annotated, last_results = pipeline.process_frame(frame)

            if display:
                if toast_text and time.monotonic() <= toast_until:
                    cv2.putText(annotated, toast_text, (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(annotated, toast_text, (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("AlertEye CCTV Monitor", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key in (ord("p"), ord("P")):
                    _save_dataset_frame("positive", raw_original)
                elif key in (ord("n"), ord("N")):
                    _save_dataset_frame("negative", raw_original)
                elif key in (ord("r"), ord("R")):
                    parts = []
                    if pipeline.fall_detector is not None:
                        f_dir = pipeline.cfg.get("modules", {}).get("fall_detection", {}).get("dataset_dir")
                        if f_dir:
                            pipeline.fall_detector.load_reference_dataset(f_dir)
                            parts.append(
                                f"Fall {pipeline.fall_detector.dataset_pos_count}+/"
                                f"{pipeline.fall_detector.dataset_neg_count}-"
                            )
                    if pipeline.phone_call_detector is not None and dataset_dir:
                        pipeline.phone_call_detector.load_reference_dataset(dataset_dir)
                        parts.append(
                            f"Phone {pipeline.phone_call_detector.dataset_pos_count}+/"
                            f"{pipeline.phone_call_detector.dataset_neg_count}-"
                        )
                    if pipeline.violence_detector is not None:
                        v_dir = pipeline.cfg.get("modules", {}).get("violence_detection", {}).get("dataset_dir")
                        if v_dir:
                            pipeline.violence_detector.load_reference_dataset(v_dir)
                            parts.append(
                                f"Viol {pipeline.violence_detector.dataset_pos_count}+/"
                                f"{pipeline.violence_detector.dataset_neg_count}-"
                            )
                    toast_text = "RELOADED: " + (" | ".join(parts) if parts else "OK")
                    toast_until = time.monotonic() + 2.5
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.", flush=True)
    finally:
        pipeline.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()


def _parse_source(raw: str) -> Any:
    return int(raw) if raw.isdigit() else raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlertEye - Video Analytics Alarm System")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0), video file path, or RTSP URL")
    parser.add_argument("--camera-id", default=CONFIG["camera_id"], help="Camera identifier for logs/HUD")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV window")
    args = parser.parse_args()

    run_monitor(
        source=_parse_source(args.source),
        camera_id=args.camera_id,
        display=not args.no_display,
    )
