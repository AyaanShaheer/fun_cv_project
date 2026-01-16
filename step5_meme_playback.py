import cv2
import mediapipe as mp
import numpy as np
import time
from datetime import datetime
import threading
from pygame import mixer
import os

# Initialize pygame mixer for audio
mixer.init()

def calculate_angle(point1, point2, point3):
    """Calculate angle between three points"""
    x1, y1 = point1
    x2, y2 = point2
    x3, y3 = point3
    
    radians = np.arctan2(y3 - y2, x3 - x2) - np.arctan2(y1 - y2, x1 - x2)
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360.0 - angle
    
    return angle


def classify_posture_personalized(landmarks, frame_shape):
    """Your personalized classification from Step 3"""
    mp_pose = mp.solutions.pose
    h, w = frame_shape[:2]
    
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    
    avg_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    avg_hip_y = (left_hip.y + right_hip.y) / 2
    
    torso_height = avg_hip_y - avg_shoulder_y
    nose_hip_dist = abs(nose.y - avg_hip_y)
    
    TORSO_THRESHOLD = 0.69
    NOSE_THRESHOLD = 0.95
    
    sitting_score = 0
    standing_score = 0
    
    if torso_height < TORSO_THRESHOLD:
        sitting_score += 1
    else:
        standing_score += 1
    
    if nose_hip_dist < NOSE_THRESHOLD:
        sitting_score += 1
    else:
        standing_score += 1
    
    if left_knee.visibility > 0.6 and left_ankle.visibility > 0.6:
        shoulder_point = (int(left_shoulder.x * w), int(left_shoulder.y * h))
        hip_point = (int(left_hip.x * w), int(left_hip.y * h))
        knee_point = (int(left_knee.x * w), int(left_knee.y * h))
        ankle_point = (int(left_ankle.x * w), int(left_ankle.y * h))
        
        hip_angle = calculate_angle(shoulder_point, hip_point, knee_point)
        knee_angle = calculate_angle(hip_point, knee_point, ankle_point)
        
        if hip_angle < 120 and knee_angle < 140:
            sitting_score += 1
        elif hip_angle > 150 and knee_angle > 160:
            standing_score += 1
    
    if sitting_score > standing_score:
        return "sitting"
    elif standing_score > sitting_score:
        return "standing"
    else:
        return "transitioning"


class MemePlayer:
    """
    Handles meme video and audio playback in a separate thread
    """
    def __init__(self, video_path, display_size=(640, 480)):
        self.video_path = video_path
        self.display_size = display_size
        self.is_playing = False
        self.current_frame = None
        self.lock = threading.Lock()
        
        # Extract audio from video (if exists)
        self.audio_path = "temp_audio.mp3"
        self.extract_audio()
    
    def extract_audio(self):
        """Extract audio track from video using ffmpeg"""
        # Note: This requires ffmpeg installed on system
        # For now, we'll skip audio extraction and just play video
        # You can add ffmpeg command here if needed
        pass
    
    def play_meme_async(self):
        """Play meme video in a separate thread [web:91]"""
        if self.is_playing:
            return  # Already playing
        
        thread = threading.Thread(target=self._play_meme_worker, daemon=True)
        thread.start()
    
    def _play_meme_worker(self):
        """Worker thread to play video [web:94][web:95]"""
        self.is_playing = True
        
        # Open video file
        video = cv2.VideoCapture(self.video_path)
        
        if not video.isOpened():
            print(f"❌ Error: Cannot open video file: {self.video_path}")
            self.is_playing = False
            return
        
        # Get video properties
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_delay = int(1000 / fps) if fps > 0 else 30
        
        print(f"🎬 Playing meme video (FPS: {fps:.1f})")
        
        # Play all frames
        while True:
            ret, frame = video.read()
            
            if not ret:
                break  # End of video
            
            # Resize to display size
            frame = cv2.resize(frame, self.display_size)
            
            # Store current frame (thread-safe)
            with self.lock:
                self.current_frame = frame.copy()
            
            # Small delay to match video FPS
            time.sleep(frame_delay / 1000.0)
        
        video.release()
        
        # Clear current frame after playback
        with self.lock:
            self.current_frame = None
        
        self.is_playing = False
        print("✅ Meme playback finished")
    
    def get_current_frame(self):
        """Get current meme frame (thread-safe)"""
        with self.lock:
            return self.current_frame.copy() if self.current_frame is not None else None


class PostureStateMachine:
    """State machine with meme trigger"""
    def __init__(self, meme_player, cooldown_seconds=5, stability_frames=3):
        self.meme_player = meme_player
        self.current_state = "unknown"
        self.previous_state = "unknown"
        self.last_trigger_time = 0
        self.cooldown_seconds = cooldown_seconds
        self.state_buffer = []
        self.stability_frames = stability_frames
        self.trigger_count = 0
    
    def update(self, detected_posture):
        """Update state machine and trigger meme on sit→stand"""
        current_time = time.time()
        
        self.state_buffer.append(detected_posture)
        if len(self.state_buffer) > self.stability_frames:
            self.state_buffer.pop(0)
        
        if len(self.state_buffer) == self.stability_frames:
            if len(set(self.state_buffer)) == 1:
                confirmed_state = self.state_buffer[0]
                
                # Detect sit → stand transition
                if (self.current_state == "sitting" and 
                    confirmed_state == "standing"):
                    
                    time_since_last_trigger = current_time - self.last_trigger_time
                    
                    if time_since_last_trigger > self.cooldown_seconds:
                        # 🎬 TRIGGER MEME PLAYBACK!
                        self.previous_state = self.current_state
                        self.current_state = confirmed_state
                        self.last_trigger_time = current_time
                        self.trigger_count += 1
                        
                        print(f"\n🎬 MEME TRIGGERED! (#{self.trigger_count})")
                        print(f"   Time: {datetime.now().strftime('%H:%M:%S')}\n")
                        
                        # Play meme asynchronously [web:91]
                        self.meme_player.play_meme_async()
                        
                        return "TRIGGER_MEME"
                
                self.previous_state = self.current_state
                self.current_state = confirmed_state
        
        return "NO_EVENT"
    
    def get_cooldown_remaining(self):
        """Get remaining cooldown time"""
        elapsed = time.time() - self.last_trigger_time
        remaining = max(0, self.cooldown_seconds - elapsed)
        return remaining


def run_meme_trigger_system():
    """
    Step 5: FULL SYSTEM - Posture detection + Meme playback
    """
    print("🎬 SIT-STAND MEME TRIGGER SYSTEM")
    print("=" * 60)
    
    # Check if video exists
    video_path = "videos/sanjay_meme.mp4"
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found at: {video_path}")
        print("\n📌 Please create 'videos' folder and add your meme video:")
        print("   D:\\sit-stand-meme-trigger\\videos\\sanjay_meme.mp4")
        return
    
    print(f"✅ Meme video found: {video_path}")
    print("\n📌 Instructions:")
    print("   1. SIT DOWN first")
    print("   2. STAND UP to trigger meme")
    print("   3. Meme plays as overlay on webcam")
    print("   4. Cooldown: 5 seconds")
    print("=" * 60)
    print("Press ESC or 'q' to quit\n")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize MediaPipe
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize meme player
    meme_player = MemePlayer(video_path, display_size=(640, 480))
    
    # Initialize state machine
    state_machine = PostureStateMachine(
        meme_player=meme_player,
        cooldown_seconds=5,
        stability_frames=3
    )
    
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Check if meme is playing - if yes, overlay meme frame [web:90]
        meme_frame = meme_player.get_current_frame()
        
        if meme_frame is not None:
            # Meme is playing - show meme full screen
            display_frame = meme_frame
        else:
            # Normal mode - show webcam with pose detection
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            fps_frame_count += 1
            if fps_frame_count >= 30:
                fps_end_time = time.time()
                fps = fps_frame_count / (fps_end_time - fps_start_time)
                fps_start_time = time.time()
                fps_frame_count = 0
            
            if results.pose_landmarks:
                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )
                
                # Detect posture
                posture = classify_posture_personalized(
                    results.pose_landmarks.landmark,
                    frame.shape
                )
                
                # Update state machine
                state_machine.update(posture)
                
                # Visual feedback
                if state_machine.current_state == "sitting":
                    color = (0, 0, 255)
                    status_text = "SITTING"
                elif state_machine.current_state == "standing":
                    color = (0, 255, 0)
                    status_text = "STANDING"
                else:
                    color = (128, 128, 128)
                    status_text = posture.upper()
                
                # Display status
                cv2.putText(frame, status_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                
                # Cooldown indicator
                cooldown = state_machine.get_cooldown_remaining()
                if cooldown > 0:
                    cv2.putText(frame, f"Cooldown: {cooldown:.1f}s", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                else:
                    cv2.putText(frame, "Ready!", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Trigger count
                cv2.putText(frame, f"Triggers: {state_machine.trigger_count}", (10, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            display_frame = frame
        
        cv2.imshow('Sit-Stand Meme Trigger 🎬', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n✅ System shutdown")
            print(f"📊 Total triggers: {state_machine.trigger_count}")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    run_meme_trigger_system()
