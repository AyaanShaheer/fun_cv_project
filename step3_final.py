import cv2
import mediapipe as mp
import numpy as np
import time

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
    """
    PERSONALIZED classification using YOUR calibrated thresholds
    """
    mp_pose = mp.solutions.pose
    h, w = frame_shape[:2]
    
    # Get key landmarks
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    
    # Calculate metrics
    avg_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    avg_hip_y = (left_hip.y + right_hip.y) / 2
    
    torso_height = avg_hip_y - avg_shoulder_y
    nose_hip_dist = abs(nose.y - avg_hip_y)
    
    # 🎯 YOUR PERSONALIZED THRESHOLDS (from calibration)
    # Sitting avg: torso=0.593, nose_hip=0.813
    # Standing avg: torso=0.791, nose_hip=1.087
    # Threshold (midpoint): torso=0.69, nose_hip=0.95
    
    TORSO_THRESHOLD = 0.69
    NOSE_THRESHOLD = 0.95
    
    # Classification logic with confidence scoring
    sitting_score = 0
    standing_score = 0
    
    # Check torso height
    if torso_height < TORSO_THRESHOLD:
        sitting_score += 1
    else:
        standing_score += 1
    
    # Check nose-hip distance
    if nose_hip_dist < NOSE_THRESHOLD:
        sitting_score += 1
    else:
        standing_score += 1
    
    # Additional check: if full body visible, use angles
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
    else:
        hip_angle = 0
        knee_angle = 0
    
    # Final decision with confidence
    if sitting_score > standing_score:
        posture = "sitting"
        confidence = sitting_score
    elif standing_score > sitting_score:
        posture = "standing"
        confidence = standing_score
    else:
        posture = "transitioning"
        confidence = 0
    
    hip_point = (int(left_hip.x * w), int(left_hip.y * h))
    
    return posture, confidence, torso_height, nose_hip_dist, hip_angle, knee_angle, hip_point


def detect_posture_final():
    """
    Step 3 FINAL: Production-ready posture detection
    """
    print("🎯 Starting FINAL posture detection...")
    print("✅ Using YOUR calibrated thresholds!")
    print("Press 'q' or ESC to quit")
    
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
    
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    print("\n🪑 Sit down and check if it shows SITTING")
    print("🧍 Stand up and check if it shows STANDING\n")
    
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
            
            # Classify with personalized thresholds
            posture, confidence, torso_h, nose_h, hip_a, knee_a, hip_pt = classify_posture_personalized(
                results.pose_landmarks.landmark,
                frame.shape
            )
            
            # Color coding
            if posture == "sitting":
                color = (0, 0, 255)  # Red
                status_text = "SITTING"
            elif posture == "standing":
                color = (0, 255, 0)  # Green
                status_text = "STANDING"
            else:
                color = (0, 165, 255)  # Orange
                status_text = "TRANSITIONING"
            
            # Large status display
            cv2.putText(frame, status_text, (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, color, 5)
            
            # Confidence indicator
            cv2.putText(frame, f"Confidence: {confidence}/3", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show metrics (for debugging)
            y = 180
            cv2.putText(frame, f"Torso: {torso_h:.3f} (<0.69=sit)", (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f"Nose-Hip: {nose_h:.3f} (<0.95=sit)", (10, y+25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            if hip_a > 0:
                cv2.putText(frame, f"Hip: {hip_a:.0f} Knee: {knee_a:.0f}", (10, y+50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
        else:
            cv2.putText(frame, "NO POSE DETECTED", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Step 3 FINAL: Personalized Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # q or ESC
            print("✅ Detection working perfectly!")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    detect_posture_final()
