## Key Features

### 1. Fall Detection

Detects when a person suddenly falls or remains in a fallen position.

**How it works:**

- Tracks 17 body keypoints using YOLO Pose
- Measures torso angle and body posture
- Detects sudden head or body movement
- Confirms the fall for several seconds
- Saves an incident clip after confirmation

**Technologies:** YOLO Pose, OpenCV, NumPy, ByteTrack

---

### 2. Phone Call Detection

Detects when a person appears to hold a phone near their ear.

**How it works:**

- Detects the person and phone using object detection
- Tracks head, ear, wrist, elbow, and shoulder positions
- Checks whether the hand and phone are close to the ear
- Requires repeated detections before confirming the activity
- Records the incident with a cooldown period

**Technologies:** YOLO, YOLO Pose, OpenCV, PyTorch, similarity detection

---

### 3. License Plate Detection

Detects vehicle number plates and reads plate text from video frames.

**How it works:**

- Detects vehicle and plate regions
- Crops and processes the plate image
- Uses OCR to read the plate number
- Validates Indian plate formats
- Stores plate details in a CSV log
- Saves an image or recording of the detected vehicle

**Technologies:** OpenCV, YOLO, Fast Plate OCR, EasyOCR, regular expressions

---

### 4. Violence Detection

Detects possible violent activity based on human motion and body position.

**How it works:**

- Tracks two or more people
- Uses pose keypoints and wrist movement
- Measures movement speed and distance between people
- Uses optical flow to identify sudden or aggressive motion
- Confirms the situation before triggering an alert
- Records a short incident clip

**Technologies:** YOLO Pose, OpenCV optical flow, NumPy, PyTorch, motion analysis

---

### 5. Person Tracking

Assigns a unique ID to every detected person across video frames.

**How it works:**

- YOLO detects people in each frame
- Pose keypoints identify body locations
- ByteTrack keeps track of the same person between frames
- IDs remain associated with detections throughout the recording

**Technologies:** YOLO, YOLO Pose, ByteTrack

---

### 6. Incident Recording

Automatically records a video when an alert is confirmed.

**How it works:**

- Stores recent frames as a pre-roll buffer
- Continues recording after the incident
- Export formats the complete clip and saves it in the `clips` directory
- Adds event details to the CSV log

**Technologies:** OpenCV VideoWriter, Python threading, CSV logging

---

### 7. Alerts and Notifications

Alerts users when an event is confirmed.

**How it works:**

- Shows the detection status on the video interface
- Plays different alert tones based on the event
- Creates Windows desktop notifications
- Adds detection details and clip paths to the event log

**Technologies:** OpenCV, Windows `winsound`, Windows toast notifications

---

## Technology Used

| Component | Technology |
|---|---|
| Video processing | OpenCV |
| Human pose detection | YOLO Pose |
| Object detection | YOLO |
| Person tracking | ByteTrack |
| Motion analysis | Optical flow and NumPy |
| Similarity models | PyTorch |
| License plate OCR | Fast Plate OCR / EasyOCR |
| Event storage | CSV |
| Incident video export | OpenCV VideoWriter |
| Windows alerts | `winsound` and desktop notifications |
| Source | Python video stream processing |

---

## How the System Works

1. The program opens a webcam, video file, or RTSP stream.
2. Every frame is checked for people and pose keypoints.
3. Person IDs are maintained using ByteTrack.
4. Independent detectors analyze fall, phone usage, plate, and violence events.
5. Suspicious activity enters a confirmation stage.
6. Confirmed incidents trigger alerts and start video recording.
7. Pre-incident and post-incident frames are exported as a clip.
8. Detection information is displayed and written to logs.

```text
Video Source
     |
     v
Frame Processing
     |
     v
YOLO Person + Pose Detection
     |
     v
ByteTrack Person Tracking
     |
     +--> Fall Detection
     +--> Phone Detection
     +--> Plate Detection
     +--> Violence Detection
     |
     v
Alert + Clip Recording + CSV Logging
```
