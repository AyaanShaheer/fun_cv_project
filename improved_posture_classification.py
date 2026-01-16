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


def classify_posture_improved(landmarks, frame_shape):
    """
    Improved classification with visibility checks
    Uses multiple methods depending on visible landmarks
    """
    mp_pose = mp.solutions.pose
    h, w = frame_shape[:2]
    
    # Get key landmarks with visibility
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
    
    # Visibility threshold - only trust landmarks above this [web:63][web:64]
    VIS_THRESHOLD = 0.6
    
    # Check which landmarks are reliably visible
    shoulder_visible = left_shoulder.visibility > VIS_THRESHOLD
    hip_visible = left_hip.visibility > VIS_THRESHOLD
    knee_visible = left_knee.visibility > VIS_THRESHOLD and right_knee.visibility > VIS_THRESHOLD
    ankle_visible = left_ankle.visibility > VIS_THRESHOLD
    
    # Method 1: Full body visible - use angle method
    if shoulder_visible and hip_visible and knee_visible and ankle_visible:
        shoulder_point = (int(left_shoulder.x * w), int(left_shoulder.y * h))
        hip_point = (int(left_hip.x * w), int(left_hip.y * h))
        knee_point = (int(left_knee.x * w), int(left_knee.y * h))
        ankle_point = (int(left_ankle.x * w), int(left_ankle.y * h))
        
        hip_angle = calculate_angle(shoulder_point, hip_point, knee_point)
        knee_angle = calculate_angle(hip_point, knee_point, ankle_point)
        
        if hip_angle < 120 and knee_angle < 140:
            return "sitting", "angle_method", hip_angle, knee_angle, hip_point
        elif hip_angle > 150 and knee_angle > 160:
            return "standing", "angle_method", hip_angle, knee_angle, hip_point
        else:
            return "transitioning", "angle_method", hip_angle, knee_angle, hip_point
    
    # Method 2: Upper body only - use hip height relative to shoulders [web:66]
    elif shoulder_visible and hip_visible:
        # Calculate vertical distance between shoulder and hip
        avg_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        avg_hip_y = (left_hip.y + right_hip.y) / 2
        
        # Normalized vertical distance (0-1 scale)
        torso_height = avg_hip_y - avg_shoulder_y
        
        # Also check nose position relative to hips (sitting = closer)
        nose_hip_distance = abs(nose.y - avg_hip_y)
        
        # Sitting: torso is more compressed, head closer to hips
        if torso_height < 0.25 or nose_hip_distance < 0.35:
            hip_point = (int(left_hip.x * w), int(left_hip.y * h))
            return "sitting", "upper_body_method", 0, 0, hip_point
        # Standing: torso extended, head farther from hips
        elif torso_height > 0.35 and nose_hip_distance > 0.45:
            hip_point = (int(left_hip.x * w), int(left_hip.y * h))
            return "standing", "upper_body_method", 0, 0, hip_point
        else:
            hip_point = (int(left_hip.x * w), int(left_hip.y * h))
            return "transitioning", "upper_body_method", 0, 0, hip_point
    
    else:
        # Not enough visible landmarks
        return "unknown", "insufficient_data", 0, 0, (0, 0)


def detect_and_classify_posture_improved():
    """
    Step 3 Improved: Visibility-aware posture classification
    """
    print("🎥 Starting IMPROVED posture classification...")
    print("✅ Works even if legs aren't visible!")
    print("Press 'q' to quit")
    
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
            
            # Improved classification
            posture, method, hip_angle, knee_angle, hip_point = classify_posture_improved(
                results.pose_landmarks.landmark,
                frame.shape
            )
            
            # Color coding
            if posture == "sitting":
                color = (0, 0, 255)
                status_text = "SITTING"
            elif posture == "standing":
                color = (0, 255, 0)
                status_text = "STANDING"
            elif posture == "unknown":
                color = (128, 128, 128)
                status_text = "MOVE BACK (SHOW BODY)"
            else:
                color = (0, 165, 255)
                status_text = "TRANSITIONING"
            
            # Large status display
            cv2.putText(frame, status_text, (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
            
            # Show detection method
            cv2.putText(frame, f"Method: {method}", (10, 170),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show angles only if using angle method
            if method == "angle_method":
                cv2.putText(frame, f"Hip: {hip_angle:.1f} Knee: {knee_angle:.1f}", (10, 200),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Visual feedback: show visibility of key landmarks
            landmarks = results.pose_landmarks.landmark
            left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
            
            vis_text = ""
            if left_knee.visibility > 0.6:
                vis_text += "✓ Knees "
            else:
                vis_text += "✗ Knees "
            
            if left_ankle.visibility > 0.6:
                vis_text += "✓ Ankles"
            else:
                vis_text += "✗ Ankles"
            
            cv2.putText(frame, f"Visible: {vis_text}", (10, 230),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
        else:
            cv2.putText(frame, "NO POSE DETECTED", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Instructions
        cv2.putText(frame, "Stand/Sit - Works with partial body view!", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Step 3: Improved Posture Classification', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("✅ Improved classification test successful!")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    detect_and_classify_posture_improved()
