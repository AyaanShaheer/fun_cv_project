# 🎬 Sit-Stand Meme Trigger

A real-time computer vision system that detects when you stand up from a sitting position and automatically plays a meme video with audio.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange)

## 🎯 Features

- ✅ Real-time pose detection using MediaPipe
- ✅ Personalized sitting/standing classification
- ✅ Event-driven state machine with cooldown
- ✅ Synchronized video + audio playback
- ✅ 30 FPS performance on CPU
- ✅ Works with partial body visibility

## 🏗️ Architecture

```
Webcam Feed → Pose Detection → Posture Classification → State Machine → Meme Trigger
                  ↓                      ↓                    ↓
            33 Landmarks        Sitting/Standing      Event Detection
```

## 📋 Requirements

- Python 3.10+
- Webcam
- Windows/Linux/macOS

## Demo


https://github.com/user-attachments/assets/57defecd-6cb5-4bdd-a249-547e20ee886a




## 🚀 Installation

### 1. Clone Repository

```bash
git clone https://github.com/AyaanShaheer/fun_cv_project.git
cd sit-stand-meme-trigger
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Your Meme Video

```bash
# Create videos folder
mkdir videos

# Add your meme video
# Place your video as: videos/sanjay_meme.mp4
```

### 5. Extract Audio from Video

**Option A: Using FFmpeg (Recommended)**
```bash
ffmpeg -i videos/sanjay_meme.mp4 -vn -acodec libmp3lame videos/sanjay_meme_audio.mp3
```

**Option B: Using Python Script**
```bash
python extract_audio.py
```

## 🎮 Usage

### Quick Test - Step by Step

```bash
# Step 1: Test webcam
python step1_webcam_test.py

# Step 2: Test pose detection
python step2_pose_detection.py

# Step 3: Calibrate for your body
python step3_calibration.py

# Step 4: Test state machine
python step4_state_machine.py
```

### Run Final System

```bash
python step5_final_with_audio.py
```

**Instructions:**
1. Sit down in front of camera
2. Stand up → Meme triggers! 🎬
3. Cooldown: 5 seconds between triggers

**Controls:**
- `ESC` or `Q` - Quit application

## 🔧 Calibration

The system uses personalized thresholds for accurate detection. To calibrate for your body:

```bash
python step3_calibration.py
```

While running:
- Press `S` while **sitting** (5-10 times)
- Press `T` while **standing** (5-10 times)
- Copy the output thresholds to `step5_final_with_audio.py`

Default thresholds (adjust in code):
```python
TORSO_THRESHOLD = 0.69
NOSE_THRESHOLD = 0.95
```

## 🎨 Customization

### Change Cooldown Duration

```python
# In step5_final_with_audio.py
state_machine = PostureStateMachine(
    cooldown_seconds=10,  # Change from 5 to 10 seconds
    stability_frames=3
)
```

### Use Different Meme Video

```bash
# Replace your video
videos/your_meme.mp4
videos/your_meme_audio.mp3

# Update paths in step5_final_with_audio.py
video_path = "videos/your_meme.mp4"
audio_path = "videos/your_meme_audio.mp3"
```

## 📊 Technical Details

### Pose Detection
- **Model**: MediaPipe Pose (33 landmarks)
- **Complexity**: 1 (balanced mode)
- **FPS**: 25-30 on modern CPUs

### Classification Logic
Uses multi-metric approach:
1. Torso height (shoulder-to-hip distance)
2. Nose-hip vertical distance
3. Hip angle (shoulder→hip→knee)
4. Knee angle (hip→knee→ankle)

Requires 2/3 metrics to agree for classification.

### State Machine
- **Stability buffer**: 3 frames (prevents false triggers)
- **Cooldown**: 5 seconds (prevents spam)
- **Event**: Sitting → Standing transition only

## 🐛 Troubleshooting

### "NO POSE DETECTED" stays red
- Move back to show full upper body
- Improve lighting
- Reduce `min_detection_confidence` to 0.3

### Incorrect posture detection
- Run calibration: `python step3_calibration.py`
- Adjust thresholds in code based on output

### Low FPS (<20)
```python
# Reduce model complexity
model_complexity=0  # Lite model

# Lower resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
```

### No audio playback
- Check audio file exists: `videos/sanjay_meme_audio.mp3`
- Run: `python extract_audio.py`
- Install FFmpeg if needed

## 📁 Project Structure

```
sit-stand-meme-trigger/
├── step1_webcam_test.py           # Basic webcam test
├── step2_pose_detection.py        # Pose landmark visualization
├── step3_calibration.py           # Personal threshold calibration
├── step3_final.py                 # Tuned posture detection
├── step4_state_machine.py         # Event trigger demo
├── step5_final_with_audio.py      # Complete system
├── extract_audio.py               # Audio extraction utility
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Multi-person detection
- Custom meme playlist
- Web UI using Streamlit
- Mobile app support
- Cloud deployment

## 📝 License

MIT License - feel free to use for your own projects!

## 🙏 Acknowledgments

- [MediaPipe](https://google.github.io/mediapipe/) - Pose detection
- [OpenCV](https://opencv.org/) - Video processing
- [Pygame](https://www.pygame.org/) - Audio playback

## 📧 Contact

Created by [Ayaan Shaheer] - [[GitHub Profile Link](https://github.com/AyaanShaheer)]

---

**⭐ If you found this helpful, please star the repo!**
