AlertEye - Fall Detection Dataset (Kaggle Integrated)
======================================================

This folder keeps your uploaded Kaggle dataset in its original YOLO format:
  - images/train/  (374 images: fall + not fallen)
  - images/val/    (111 images: fall + not fallen)
  - labels/train/  (374 YOLO label .txt files)
  - labels/val/    (111 YOLO label .txt files)

Class mapping read automatically by `fall_detector.py`:
  - Class 0       -> FALL (positive)
  - Class 1 & 2   -> NOT FALL (standing/walking/sitting, negative)

You can also optionally drop extra photos into:
  - positive/ (fallen person images)
  - negative/ (standing/sitting/normal images)

When `main.py` or `fall_detector.py` runs (or when you press 'r'):
  - AlertEye extracts batched YOLO backbone features from the labeled person
    crops and saves them to `.fall_cache.npz` for instant startup.
  - Fall detection combines 5 signals:
      1. TORSO_ANGLE      (hip-to-shoulder waist angle change)
      2. HEAD_DROP        (rapid head/shoulder drop + torso foreshortening)
      3. HORIZONTAL_BODY  (collapsed/horizontal posture)
      4. BBOX_COLLAPSE    (sudden height collapse + widening)
      5. DATASET_SIM      (Kaggle fall_dataset similarity booster)
  - Every confirmed fall records an exact 10s MP4 clip (5s before + 5s after)
    in `clips/` with notification sound and logs to `events_log.csv`.
