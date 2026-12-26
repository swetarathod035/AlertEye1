AlertEye - Violence Detection Dataset (Kaggle Integrated)
==========================================================

Your uploaded Kaggle dataset is now active in:
  - positive/  (5,842 violence/fight images)
  - negative/  (5,231 non-violence images + 3 dance negative frames)

No separate training script needed!
When `main.py` or `violence_detector.py` runs (or when you press 'r'):
  - AlertEye automatically indexes a balanced stratified sample (320 positive +
    320 negative images by default, plus any custom `viol_*` / `user_*` / `cap_*`
    / `sample_neg_dance_*` files) in batched mode and caches the primal Ridge
    classifier in `.violence_cache.npz` for instant startup.
  - Photos (.jpg, .jpeg, .png, .webp, .bmp) AND videos (.mp4, .avi, .mov, .mkv,
    .webm) are both supported.

Safety against false alarms:
  - `DATASET_SIM` works ONLY as a supporting booster when real aggressive
    motion (WRIST_STRIKE or OPTICAL_FLOW) happens between 2+ close people.
  - Static images, calm scenes, parallel walking, and synchronized dancing do
    NOT trigger alarms.
  - Every confirmed violence event records an exact 10s MP4 clip (5s before +
    5s after) in `clips/` with notification sound and logs to `events_log.csv`.
