import cv2
import mediapipe as mp
import numpy as np
import time
from datetime import datetime
import threading
from pygame import mixer
import os

# Initialize pygame mixer for audio [web:26][web:85]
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
    """Your personalized classification"""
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


class MemePlayerWithAudio:
    """
    Plays video + audio synchronized [web:85][web:95]
    """
    def __init__(self, video_path, audio_path, display_size=(640, 480)):
        self.video_path = video_path
        self.audio_path = audio_path
        self.display_size = display_size
        self.is_playing = False
        self.current_frame = None
        self.lock = threading.Lock()
        
        # Check if audio file exists
        self.has_audio = os.path.exists(audio_path)
        if self.has_audio:
            print(f"✅ Audio file found: {audio_path}")
        else:
            print(f"⚠️ No audio file found: {audio_path}")
            print("   Run extract_audio.py first to get audio!")
    
    def play_meme_async(self):
        """Play meme with audio in separate thread [web:91]"""
        if self.is_playing:
            return
        
        thread = threading.Thread(target=self._play_meme_worker, daemon=True)
        thread.start()
    
    def _play_meme_worker(self):
        """Worker thread to play video + audio synchronized [web:85]"""
        self.is_playing = True
        
        # Open video
        video = cv2.VideoCapture(self.video_path)
        
        if not video.isOpened():
            print(f"❌ Error: Cannot open video: {self.video_path}")
            self.is_playing = False
            return
        
        # Get video properties
        fps = video.get(cv2.CAP_PROP_FPS)
        frame_delay = 1.0 / fps if fps > 0 else 1.0 / 30.0
        
        print(f"🎬 Playing meme (FPS: {fps:.1f})")
        
        # Start audio playback [web:26][web:85]
        if self.has_audio:
            try:
                mixer.music.load(self.audio_path)
                mixer.music.play()
                print("🔊 Audio playing!")
            except Exception as e:
                print(f"⚠️ Audio playback failed: {e}")
        
        # Play video frames synchronized with audio
        start_time = time.time()
        frame_count = 0
        
        while True:
            ret, frame = video.read()
            
            if not ret:
                break
            
            # Resize
            frame = cv2.resize(frame, self.display_size)
            
            # Store current frame
            with self.lock:
                self.current_frame = frame.copy()
            
            # Synchronize with video FPS
            frame_count += 1
            expected_time = start_time + (frame_count * frame_delay)
            current_time = time.time()
            sleep_time = expected_time - current_time
            
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        video.release()
        
        # Stop audio if still playing
        if self.has_audio:
            mixer.music.stop()
        
        # Clear frame
        with self.lock:
            self.current_frame = None
        
        self.is_playing = False
        print("✅ Meme finished")
    
    def get_current_frame(self):
        """Get current frame (thread-safe)"""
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
        """Update state and trigger meme on sit→stand"""
        current_time = time.time()
        
        self.state_buffer.append(detected_posture)
        if len(self.state_buffer) > self.stability_frames:
            self.state_buffer.pop(0)
        
        if len(self.state_buffer) == self.stability_frames:
            if len(set(self.state_buffer)) == 1:
                confirmed_state = self.state_buffer[0]
                
                if (self.current_state == "sitting" and 
                    confirmed_state == "standing"):
                    
                    time_since_last_trigger = current_time - self.last_trigger_time
                    
                    if time_since_last_trigger > self.cooldown_seconds:
                        self.previous_state = self.current_state
                        self.current_state = confirmed_state
                        self.last_trigger_time = current_time
                        self.trigger_count += 1
                        
                        print(f"\n🎬 MEME TRIGGERED! (#{self.trigger_count})")
                        print(f"   Time: {datetime.now().strftime('%H:%M:%S')}\n")
                        
                        # Play meme with audio!
                        self.meme_player.play_meme_async()
                        
                        return "TRIGGER_MEME"
                
                self.previous_state = self.current_state
                self.current_state = confirmed_state
        
        return "NO_EVENT"
    
    def get_cooldown_remaining(self):
        elapsed = time.time() - self.last_trigger_time
        remaining = max(0, self.cooldown_seconds - elapsed)
        return remaining


def run_final_system():
    """
    FINAL SYSTEM: Posture detection + Video + Audio
    """
    print("🎬 SIT-STAND MEME TRIGGER - FINAL VERSION")
    print("=" * 60)
    
    video_path = "videos/sanjay_meme.mp4"
    audio_path = "videos/sanjay_meme_audio.mp3"
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    if not os.path.exists(audio_path):
        print(f"⚠️ Audio not found: {audio_path}")
        print("   Run: python extract_audio.py")
        print("   (Video will play without sound)")
    
    print(f"✅ Video: {video_path}")
    if os.path.exists(audio_path):
        print(f"✅ Audio: {audio_path}")
    
    print("\n📌 Instructions:")
    print("   1. SIT DOWN")
    print("   2. STAND UP → Meme plays with audio!")
    print("   3. Cooldown: 5 seconds")
    print("=" * 60)
    print("Press ESC or 'q' to quit\n")
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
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
    
    # Initialize meme player WITH AUDIO
    meme_player = MemePlayerWithAudio(video_path, audio_path, display_size=(640, 480))
    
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
        
        # Check if meme is playing
        meme_frame = meme_player.get_current_frame()
        
        if meme_frame is not None:
            # Show meme full screen
            display_frame = meme_frame
        else:
            # Normal webcam view
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            
            fps_frame_count += 1
            if fps_frame_count >= 30:
                fps_end_time = time.time()
                fps = fps_frame_count / (fps_end_time - fps_start_time)
                fps_start_time = time.time()
                fps_frame_count = 0
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )
                
                posture = classify_posture_personalized(
                    results.pose_landmarks.landmark,
                    frame.shape
                )
                
                state_machine.update(posture)
                
                if state_machine.current_state == "sitting":
                    color = (0, 0, 255)
                    status_text = "SITTING"
                elif state_machine.current_state == "standing":
                    color = (0, 255, 0)
                    status_text = "STANDING"
                else:
                    color = (128, 128, 128)
                    status_text = posture.upper()
                
                cv2.putText(frame, status_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                
                cooldown = state_machine.get_cooldown_remaining()
                if cooldown > 0:
                    cv2.putText(frame, f"Cooldown: {cooldown:.1f}s", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                else:
                    cv2.putText(frame, "Ready! 🚀", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.putText(frame, f"Triggers: {state_machine.trigger_count}", (10, 140),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            display_frame = frame
        
        cv2.imshow('Sit-Stand Meme Trigger 🎬🔊', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n✅ System shutdown")
            print(f"📊 Total triggers: {state_machine.trigger_count}")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    run_final_system()
