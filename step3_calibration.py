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


def calibrate_posture():
    """
    Calibration mode: Shows you ALL the metrics in real-time
    Use this to find the right thresholds for YOUR body
    """
    print("🎯 CALIBRATION MODE")
    print("=" * 50)
    print("Instructions:")
    print("1. SIT DOWN and note the values")
    print("2. STAND UP and note the values")
    print("3. We'll adjust thresholds based on your data")
    print("=" * 50)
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
    
    # Store values for analysis
    sitting_values = []
    standing_values = []
    current_mode = "UNKNOWN"
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        
        if results.pose_landmarks:
            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )
            
            landmarks = results.pose_landmarks.landmark
            h, w = frame.shape[:2]
            
            # Get all key landmarks
            nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
            right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
            left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
            
            # Calculate ALL metrics
            avg_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            avg_hip_y = (left_hip.y + right_hip.y) / 2
            
            # Metric 1: Torso height (shoulder to hip distance)
            torso_height = avg_hip_y - avg_shoulder_y
            
            # Metric 2: Nose to hip distance
            nose_hip_dist = abs(nose.y - avg_hip_y)
            
            # Metric 3: Hip to knee distance (if visible)
            hip_knee_dist = abs(avg_hip_y - (left_knee.y + right_knee.y) / 2)
            
            # Metric 4: Hip angle (if knees visible)
            hip_angle = 0
            knee_angle = 0
            if left_knee.visibility > 0.5 and left_ankle.visibility > 0.5:
                shoulder_point = (int(left_shoulder.x * w), int(left_shoulder.y * h))
                hip_point = (int(left_hip.x * w), int(left_hip.y * h))
                knee_point = (int(left_knee.x * w), int(left_knee.y * h))
                ankle_point = (int(left_ankle.x * w), int(left_ankle.y * h))
                
                hip_angle = calculate_angle(shoulder_point, hip_point, knee_point)
                knee_angle = calculate_angle(hip_point, knee_point, ankle_point)
            
            # Display ALL metrics (BLACK BACKGROUND for readability)
            y_offset = 30
            metrics = [
                f"TORSO HEIGHT: {torso_height:.3f}",
                f"NOSE-HIP DIST: {nose_hip_dist:.3f}",
                f"HIP-KNEE DIST: {hip_knee_dist:.3f}",
                f"HIP ANGLE: {hip_angle:.1f}",
                f"KNEE ANGLE: {knee_angle:.1f}",
                f"Knee Visible: {left_knee.visibility:.2f}"
            ]
            
            for i, metric in enumerate(metrics):
                # Black background for text
                cv2.rectangle(frame, (5, y_offset + i*35 - 25), (380, y_offset + i*35 + 5), (0, 0, 0), -1)
                cv2.putText(frame, metric, (10, y_offset + i*35),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Instructions
            cv2.rectangle(frame, (5, 280), (580, 350), (0, 0, 0), -1)
            cv2.putText(frame, "Press 'S' while SITTING to record", (10, 305),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'T' while STANDING to record", (10, 335),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show recorded samples
            cv2.rectangle(frame, (5, 360), (400, 420), (0, 0, 0), -1)
            cv2.putText(frame, f"Sitting samples: {len(sitting_values)}", (10, 385),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Standing samples: {len(standing_values)}", (10, 410),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        cv2.imshow('Calibration Mode - Record Your Values', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Record sitting values
        if key == ord('s') and results.pose_landmarks:
            sample = {
                'torso_height': torso_height,
                'nose_hip_dist': nose_hip_dist,
                'hip_knee_dist': hip_knee_dist,
                'hip_angle': hip_angle if hip_angle > 0 else None
            }
            sitting_values.append(sample)
            print(f"✅ SITTING sample recorded: torso={torso_height:.3f}, nose_hip={nose_hip_dist:.3f}")
        
        # Record standing values
        if key == ord('t') and results.pose_landmarks:
            sample = {
                'torso_height': torso_height,
                'nose_hip_dist': nose_hip_dist,
                'hip_knee_dist': hip_knee_dist,
                'hip_angle': hip_angle if hip_angle > 0 else None
            }
            standing_values.append(sample)
            print(f"✅ STANDING sample recorded: torso={torso_height:.3f}, nose_hip={nose_hip_dist:.3f}")
        
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    
    # Analyze and suggest thresholds
    if len(sitting_values) > 0 and len(standing_values) > 0:
        print("\n" + "=" * 50)
        print("📊 CALIBRATION RESULTS")
        print("=" * 50)
        
        # Calculate averages
        sit_torso_avg = np.mean([s['torso_height'] for s in sitting_values])
        stand_torso_avg = np.mean([s['torso_height'] for s in standing_values])
        
        sit_nose_avg = np.mean([s['nose_hip_dist'] for s in sitting_values])
        stand_nose_avg = np.mean([s['nose_hip_dist'] for s in standing_values])
        
        print(f"\n🪑 SITTING:")
        print(f"   Torso Height: {sit_torso_avg:.3f}")
        print(f"   Nose-Hip Distance: {sit_nose_avg:.3f}")
        
        print(f"\n🧍 STANDING:")
        print(f"   Torso Height: {stand_torso_avg:.3f}")
        print(f"   Nose-Hip Distance: {stand_nose_avg:.3f}")
        
        # Suggest threshold (midpoint with safety margin)
        torso_threshold = (sit_torso_avg + stand_torso_avg) / 2
        nose_threshold = (sit_nose_avg + stand_nose_avg) / 2
        
        print(f"\n✅ RECOMMENDED THRESHOLDS:")
        print(f"   torso_height < {torso_threshold:.3f}  → SITTING")
        print(f"   nose_hip_dist < {nose_threshold:.3f} → SITTING")
        print("\nCopy these values into your step3_final.py!")
        
    else:
        print("\n⚠️ Not enough samples! Record both sitting and standing.")


if __name__ == "__main__":
    calibrate_posture()
