import torch
import cv2
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from collections import deque

from neural_network import ImprovedPostureNet
from utils import extract_enhanced_features, file_exists, init_mediapipe_pose

class PostureAnalyzer:
    """
    Real-time posture analysis using pre-trained models
    """
    def __init__(self, model_path='improved_posture_model.pth', scaler_path='posture_scaler.pkl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize MediaPipe pose
        self.mp_pose, self.pose = init_mediapipe_pose()
        
        # Feature normalization
        self.scaler = StandardScaler()
        if scaler_path and file_exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
                print("Loaded scaler from file")
        
        # Initialize model
        self.model = ImprovedPostureNet(input_size=33)
        self.model.to(self.device)
        
        if model_path and file_exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.eval()
                print("Loaded pre-trained model")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Will use untrained model - consider training first!")
        else:
            print("No model file found - will use untrained model")
        
        # Smoothing buffer for stable predictions
        self.prediction_buffer = deque(maxlen=10)
        
        # Class labels
        self.class_labels = ['Bad Posture', 'Neutral', 'Good Posture']
    
    def predict_posture(self, image):
        """
        Predict posture with improved stability and confidence
        """
        # Convert to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_image)
        
        if not results.pose_landmarks:
            return {
                "status": "No person detected",
                "posture": "Unknown",
                "confidence": 0.0,
                "raw_prediction": [0.33, 0.33, 0.34],
                "stable_prediction": "Unknown"
            }
        
        # Extract features
        features = extract_enhanced_features(results.pose_landmarks)
        if features is None:
            return {
                "status": "Feature extraction failed",
                "posture": "Unknown", 
                "confidence": 0.0,
                "raw_prediction": [0.33, 0.33, 0.34],
                "stable_prediction": "Unknown"
            }
        
        # Normalize features
        try:
            features_normalized = self.scaler.transform([features])[0]
        except:
            # If scaler not fitted, use raw features
            features_normalized = features
        
        # Convert to tensor and predict
        feature_tensor = torch.tensor(features_normalized, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            prediction = self.model(feature_tensor)
            probabilities = prediction.cpu().numpy()[0]
        
        # Get predicted class
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        posture_label = self.class_labels[predicted_class]
        
        # Add to smoothing buffer
        self.prediction_buffer.append(predicted_class)
        
        # Calculate stable prediction (most common in buffer)
        if len(self.prediction_buffer) > 0:
            stable_class = max(set(self.prediction_buffer), key=self.prediction_buffer.count)
            stable_posture = self.class_labels[stable_class]
        else:
            stable_posture = posture_label
        
        return {
            "status": "Success",
            "posture": posture_label,
            "confidence": float(confidence),
            "raw_prediction": probabilities.tolist(),
            "stable_prediction": stable_posture,
            "landmarks_detected": True
        }
    
    def run_real_time_analysis(self, video_source=0):
        """
        Run real-time posture analysis
        """
        print("\nStarting real-time posture analysis...")
        print("Press ESC to quit")
        
        cap = cv2.VideoCapture(video_source)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1)
            
            # Analyze posture
            result = self.predict_posture(frame)
            
            # Display results
            if result["status"] == "Success":
                posture = result["stable_prediction"]
                confidence = result["confidence"]
                
                # Color coding
                if posture == "Good Posture":
                    color = (0, 255, 0)
                elif posture == "Bad Posture":
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 255)
                
                cv2.putText(frame, f"{posture}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                cv2.putText(frame, result["status"], (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Neural Network Posture Analysis', frame)
            
            if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                break
        
        cap.release()
        cv2.destroyAllWindows()

# Main runtime script
if __name__ == "__main__":
    # Initialize analyzer with pre-trained model
    analyzer = PostureAnalyzer(
        model_path='improved_posture_model.pth',
        scaler_path='posture_scaler.pkl'
    )
    
    # Run real-time analysis
    analyzer.run_real_time_analysis()