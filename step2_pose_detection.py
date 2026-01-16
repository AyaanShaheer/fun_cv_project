import cv2
import mediapipe as mp
import time

def initialize_pose_detector():
    """
    Initialize MediaPipe Pose with optimized settings
    """
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    # Configuration for real-time detection
    pose = mp_pose.Pose(
        static_image_mode=False,           # Video stream mode
        model_complexity=1,                 # 0=Lite, 1=Full, 2=Heavy
        smooth_landmarks=True,              # Reduces jitter
        enable_segmentation=False,          # No background mask needed
        min_detection_confidence=0.5,       # Lower = more sensitive
        min_tracking_confidence=0.5         # Tracking threshold
    )
    
    return pose, mp_pose, mp_drawing, mp_drawing_styles


def detect_pose_landmarks():
    """
    Step 2: Detect and draw pose landmarks on webcam feed
    Press 'q' to quit
    """
    print("🎥 Starting pose detection...")
    print("Stand in front of camera (full body visible)")
    print("Press 'q' to quit")
    
    # Initialize
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    pose, mp_pose, mp_drawing, mp_drawing_styles = initialize_pose_detector()
    
    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB (MediaPipe requires RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame to detect pose
        results = pose.process(rgb_frame)
        
        # Calculate FPS
        fps_frame_count += 1
        if fps_frame_count >= 30:
            fps_end_time = time.time()
            fps = fps_frame_count / (fps_end_time - fps_start_time)
            fps_start_time = time.time()
            fps_frame_count = 0
        
        # Draw pose landmarks if detected
        if results.pose_landmarks:
            # Draw skeleton connections (green lines)
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )
            
            # Show detection status
            cv2.putText(frame, "POSE DETECTED", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show key landmark coordinates (for debugging)
            landmarks = results.pose_landmarks.landmark
            
            # Get hip position (landmark 23 = left hip)
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            hip_y = int(left_hip.y * frame.shape[0])
            
            cv2.putText(frame, f"Hip Y: {hip_y}px", (10, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            cv2.putText(frame, "NO POSE DETECTED", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show instructions
        cv2.putText(frame, "Stand with full body visible", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Display frame
        cv2.imshow('Step 2: Pose Detection', frame)
        
        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("✅ Pose detection test successful!")
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    detect_pose_landmarks()
