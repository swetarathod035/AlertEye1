AlertEye - License Plate Recognition Dataset (Kaggle Integrated)
================================================================

This folder now contains your uploaded Kaggle dataset in its YOLO format:
  - images/train/  (4,295 car images)
  - images/val/    (1,073 car images)
  - labels/train/  (4,295 YOLO bounding-box .txt files)
  - labels/val/    (1,073 YOLO bounding-box .txt files)
  - verified/      (empty folder for any extra car/plate photos you capture with 'v')

How it works automatically:
  - When `main.py` or `license_plate_detector.py` runs (or when you press 'r'):
    * Indexes ALL images placed in `verified/` (highest priority)
    * Indexes a stratified sample (`350` images by default) from the Kaggle
      `images/{train,val}` + `labels/{train,val}` ground-truth plate crops using
      `fast-plate-ocr` and saves the results to `.plates_cache.json` for instant startup.
  - On live detection:
    * Match found in dataset -> `VERIFIED` (green chime + CSV + exact 10s MP4 in `clips/`)
    * Valid car plate, NOT in dataset -> `UNVERIFIED` (red alarm + CSV + exact 10s MP4 in `clips/`)
    * Random non-plate digits/text -> `NOT_A_CAR_PLATE` (orange notice + CSV)
  - All detections log to `license_plates_log.csv`.
