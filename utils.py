import mediapipe as mp
import numpy as np

def extract_enhanced_features(landmarks):
    """
    Extract comprehensive posture features with better engineering
    """
    if landmarks is None:
        return None
    
    # Get landmark helper
    def get_landmark(idx):
        return landmarks.landmark[idx]
    
    # Key landmarks indices (MediaPipe pose landmarks)
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    
    try:
        # Key geometric features
        important_features = []
        
        # Head and neck alignment
        nose = get_landmark(NOSE)
        left_ear = get_landmark(LEFT_EAR)
        right_ear = get_landmark(RIGHT_EAR)
        left_shoulder = get_landmark(LEFT_SHOULDER)
        right_shoulder = get_landmark(RIGHT_SHOULDER)
        left_hip = get_landmark(LEFT_HIP)
        right_hip = get_landmark(RIGHT_HIP)
        
        # 1. Head forward distance (ears vs shoulders)
        important_features.append(left_ear.x - left_shoulder.x)
        important_features.append(right_ear.x - right_shoulder.x)
        
        # 2. Shoulder alignment
        important_features.append(left_shoulder.y - right_shoulder.y)
        important_features.append(left_shoulder.x - right_shoulder.x)
        
        # 3. Hip alignment  
        important_features.append(left_hip.y - right_hip.y)
        important_features.append(left_hip.x - right_hip.x)
        
        # 4. Spine alignment (shoulders vs hips)
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_center_x = (left_hip.x + right_hip.x) / 2
        hip_center_y = (left_hip.y + right_hip.y) / 2
        
        important_features.append(shoulder_center_x - hip_center_x)
        important_features.append(shoulder_center_y - hip_center_y)
        
        # 5. Head tilt
        important_features.append(left_ear.y - right_ear.y)
        important_features.append(left_ear.x - right_ear.x)
        
        # 6. Torso angle
        torso_angle = np.arctan2(shoulder_center_y - hip_center_y, 
                               shoulder_center_x - hip_center_x)
        important_features.append(torso_angle)
        
        # 7. Neck angle (nose to shoulder midpoint)
        neck_angle = np.arctan2(nose.y - shoulder_center_y,
                              nose.x - shoulder_center_x)
        important_features.append(neck_angle)
        
        # 8. Shoulder width to hip width ratio
        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        hip_width = abs(left_hip.x - right_hip.x)
        width_ratio = shoulder_width / hip_width if hip_width > 0 else 1.0
        important_features.append(width_ratio)
        
        # 9. Head position relative to torso
        important_features.append(nose.x - shoulder_center_x)
        important_features.append(nose.y - shoulder_center_y)
        
        # 10. Additional key landmark positions (normalized)
        key_landmarks = [NOSE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER, 
                       LEFT_HIP, RIGHT_HIP]
        
        for lm_idx in key_landmarks:
            lm = get_landmark(lm_idx)
            important_features.extend([lm.x - 0.5, lm.y - 0.5])
        
        # Ensure we have exactly 33 features
        if len(important_features) > 33:
            important_features = important_features[:33]
        elif len(important_features) < 33:
            important_features.extend([0.0] * (33 - len(important_features)))
        
        return np.array(important_features, dtype=np.float32)
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def file_exists(path):
    """Check if a file exists"""
    try:
        with open(path, 'rb'):
            return True
    except FileNotFoundError:
        return False

def init_mediapipe_pose():
    """Initialize MediaPipe pose with optimal settings"""
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,  # Higher complexity for better accuracy
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.7,  # Higher threshold
        min_tracking_confidence=0.7
    )
    return mp_pose, pose