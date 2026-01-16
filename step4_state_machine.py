import cv2
import mediapipe as mp
import numpy as np
import time
from datetime import datetime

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


class PostureStateMachine:
    """
    State machine to track posture transitions and trigger events
    """
    def __init__(self, cooldown_seconds=5, stability_frames=3):
        self.current_state = "unknown"
        self.previous_state = "unknown"
        self.last_trigger_time = 0
        self.cooldown_seconds = cooldown_seconds
        
        # Stability buffer to prevent false triggers [web:86]
        self.state_buffer = []
        self.stability_frames = stability_frames
        
        # Statistics
        self.trigger_count = 0
        self.transition_log = []
    
    def update(self, detected_posture):
        """
        Update state machine with new posture detection
        Returns: "TRIGGER_MEME" if sit→stand transition detected, else "NO_EVENT"
        """
        current_time = time.time()
        
        # Add to stability buffer
        self.state_buffer.append(detected_posture)
        if len(self.state_buffer) > self.stability_frames:
            self.state_buffer.pop(0)
        
        # Only confirm state if consistent across multiple frames [web:86]
        if len(self.state_buffer) == self.stability_frames:
            # Check if all frames agree
            if len(set(self.state_buffer)) == 1:
                confirmed_state = self.state_buffer[0]
                
                # Detect transition from sitting to standing [web:80][web:84]
                if (self.current_state == "sitting" and 
                    confirmed_state == "standing"):
                    
                    # Check cooldown [web:86][web:89]
                    time_since_last_trigger = current_time - self.last_trigger_time
                    
                    if time_since_last_trigger > self.cooldown_seconds:
                        # TRIGGER THE MEME!
                        self.previous_state = self.current_state
                        self.current_state = confirmed_state
                        self.last_trigger_time = current_time
                        self.trigger_count += 1
                        
                        # Log transition
                        log_entry = {
                            'time': datetime.now().strftime("%H:%M:%S"),
                            'transition': f"{self.previous_state} → {confirmed_state}",
                            'count': self.trigger_count
                        }
                        self.transition_log.append(log_entry)
                        
                        print(f"\n🎬 MEME TRIGGERED! (#{self.trigger_count})")
                        print(f"   Transition: {self.previous_state} → {confirmed_state}")
                        print(f"   Time: {log_entry['time']}\n")
                        
                        return "TRIGGER_MEME"
                    else:
                        cooldown_remaining = self.cooldown_seconds - time_since_last_trigger
                        print(f"⏳ Cooldown active: {cooldown_remaining:.1f}s remaining")
                
                # Update state (no trigger)
                self.previous_state = self.current_state
                self.current_state = confirmed_state
        
        return "NO_EVENT"
    
    def get_cooldown_remaining(self):
        """Get remaining cooldown time"""
        elapsed = time.time() - self.last_trigger_time
        remaining = max(0, self.cooldown_seconds - elapsed)
        return remaining


def run_state_machine_demo():
    """
    Step 4: Demonstrate state machine with meme trigger detection
    """
    print("🎬 Starting State Machine Demo")
    print("=" * 50)
    print("📌 SIT DOWN first")
    print("📌 Then STAND UP to trigger the meme!")
    print("📌 Cooldown: 5 seconds between triggers")
    print("=" * 50)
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
    
    # Initialize state machine
    state_machine = PostureStateMachine(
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
            event = state_machine.update(posture)
            
            # Visual feedback based on state
            if state_machine.current_state == "sitting":
                color = (0, 0, 255)  # Red
                status_text = "SITTING"
            elif state_machine.current_state == "standing":
                color = (0, 255, 0)  # Green
                status_text = "STANDING"
            else:
                color = (128, 128, 128)  # Gray
                status_text = posture.upper()
            
            # Large status display
            cv2.putText(frame, status_text, (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 4)
            
            # Show state machine info
            y = 140
            cv2.putText(frame, f"Previous: {state_machine.previous_state}", (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            cv2.putText(frame, f"Current: {state_machine.current_state}", (10, y+30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            # Show cooldown status
            cooldown_remaining = state_machine.get_cooldown_remaining()
            if cooldown_remaining > 0:
                cooldown_color = (0, 165, 255)  # Orange
                cooldown_text = f"Cooldown: {cooldown_remaining:.1f}s"
            else:
                cooldown_color = (0, 255, 0)  # Green
                cooldown_text = "Ready to trigger!"
            
            cv2.putText(frame, cooldown_text, (10, y+60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, cooldown_color, 2)
            
            # Show trigger count
            cv2.putText(frame, f"Triggers: {state_machine.trigger_count}", (10, y+90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # MEME TRIGGER EVENT
            if event == "TRIGGER_MEME":
                # Flash the screen
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), 
                             (0, 255, 255), -1)
                frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
                
                # Show trigger message
                cv2.putText(frame, "🎬 MEME TRIGGERED! 🎬", (50, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Instructions
        cv2.putText(frame, "Sit down, then stand up!", (10, frame.shape[0]-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow('Step 4: State Machine & Trigger', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("\n✅ State machine test complete!")
            print(f"📊 Total triggers: {state_machine.trigger_count}")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    run_state_machine_demo()
