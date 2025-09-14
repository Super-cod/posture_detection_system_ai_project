import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import time

from neural_network import ImprovedPostureNet
from utils import extract_enhanced_features, file_exists, init_mediapipe_pose

class PostureTrainingCollector:
    """
    Class focused on collecting training data and training the posture detection model
    """
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize MediaPipe pose
        self.mp_pose, self.pose = init_mediapipe_pose()
        
        # Feature normalization
        self.scaler = StandardScaler()
        
        # Initialize model
        self.model = ImprovedPostureNet(input_size=33)
        self.model.to(self.device)
        
        # Class labels
        self.class_labels = ['Bad Posture', 'Neutral', 'Good Posture']
    
    def generate_training_data(self, video_source=0, duration_minutes=5):
        """
        Generate labeled training data interactively
        """
        cap = cv2.VideoCapture(video_source)
        
        training_data = []
        labels = []
        
        print("=== Training Data Collection ===")
        print("Press keys to label your posture:")
        print("'g' - Good Posture")
        print("'b' - Bad Posture") 
        print("'n' - Neutral Posture")
        print("'q' - Quit data collection")
        print("'s' - Skip current frame")
        
        start_time = time.time()
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            frame = cv2.flip(frame, 1)  # Mirror for user comfort
            
            # Extract features
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            # Display frame
            display_frame = frame.copy()
            
            if results.pose_landmarks:
                # Draw pose landmarks
                import mediapipe as mp
                mp.solutions.drawing_utils.draw_landmarks(
                    display_frame, results.pose_landmarks, 
                    self.mp_pose.POSE_CONNECTIONS)
                
                cv2.putText(display_frame, "Person detected - Ready for labeling", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "No person detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.putText(display_frame, f"Samples collected: {len(training_data)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame, "g=Good | b=Bad | n=Neutral | s=Skip | q=Quit", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Training Data Collection', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key in [ord('g'), ord('b'), ord('n')] and results.pose_landmarks:
                features = extract_enhanced_features(results.pose_landmarks)
                if features is not None:
                    training_data.append(features)
                    
                    if key == ord('g'):
                        labels.append(2)  # Good posture
                        print(f"Sample {len(training_data)}: Good posture")
                    elif key == ord('b'):
                        labels.append(0)  # Bad posture  
                        print(f"Sample {len(training_data)}: Bad posture")
                    elif key == ord('n'):
                        labels.append(1)  # Neutral posture
                        print(f"Sample {len(training_data)}: Neutral posture")
            
            # Stop after duration
            if time.time() - start_time > duration_minutes * 60:
                print(f"Time limit reached ({duration_minutes} minutes)")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if len(training_data) > 0:
            print(f"\nCollected {len(training_data)} samples")
            
            # Save data
            np.save('posture_training_features.npy', np.array(training_data))
            np.save('posture_training_labels.npy', np.array(labels))
            
            return np.array(training_data), np.array(labels)
        else:
            print("No training data collected!")
            return None, None
    
    def load_existing_data(self):
        """
        Load existing training data from files
        """
        try:
            features = np.load('posture_training_features.npy')
            labels = np.load('posture_training_labels.npy')
            print(f"Loaded existing training data: {len(features)} samples")
            return features, labels
        except FileNotFoundError:
            print("No existing training data found")
            return None, None
    
    def train_model(self, X, y, epochs=100, batch_size=32, learning_rate=0.001):
        """
        Train the posture classification model
        """
        if X is None or y is None:
            print("No training data provided!")
            return
        
        print(f"Training with {len(X)} samples...")
        
        # Fit scaler and transform data
        X_scaled = self.scaler.fit_transform(X)
        
        # Save scaler
        with open('posture_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        # Convert to tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(self.device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(self.device)
        
        # Create data loaders
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
        
        # Training loop
        train_losses = []
        test_accuracies = []
        
        self.model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                test_outputs = self.model(X_test_tensor)
                _, predicted = torch.max(test_outputs.data, 1)
                test_accuracy = (predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            
            train_losses.append(epoch_loss / len(train_loader))
            test_accuracies.append(test_accuracy)
            
            scheduler.step(epoch_loss)
            
            if epoch % 10 == 0:
                print(f'Epoch [{epoch}/{epochs}], Loss: {epoch_loss/len(train_loader):.4f}, '
                      f'Test Acc: {test_accuracy:.4f}')
            
            self.model.train()
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            test_outputs = self.model(X_test_tensor)
            _, predicted = torch.max(test_outputs.data, 1)
            final_accuracy = (predicted == y_test_tensor).sum().item() / len(y_test_tensor)
        
        print(f'\nFinal Test Accuracy: {final_accuracy:.4f}')
        
        # Save model
        torch.save(self.model.state_dict(), 'improved_posture_model.pth')
        print("Model saved as 'improved_posture_model.pth'")
        
        return train_losses, test_accuracies

# Main training script
if __name__ == "__main__":
    # Initialize training collector
    trainer = PostureTrainingCollector()
    
    print("Choose an option:")
    print("1. Collect new training data")
    print("2. Train with existing data")
    print("3. Collect new data and train")
    
    choice = input("Enter your choice (1, 2, or 3): ")
    
    if choice == '1':
        # Collect training data only
        print("Starting training data collection...")
        X, y = trainer.generate_training_data(duration_minutes=3)
        print("Data collection complete!")
        
    elif choice == '2':
        # Train with existing data
        X, y = trainer.load_existing_data()
        if X is not None and y is not None:
            print("Starting model training with existing data...")
            losses, accuracies = trainer.train_model(X, y, epochs=150)
            print("Training complete!")
        else:
            print("No existing data found. Please collect data first.")
    
    elif choice == '3':
        # Collect new data and train
        print("Starting training data collection...")
        X, y = trainer.generate_training_data(duration_minutes=3)
        
        if X is not None and y is not None:
            # Train model
            print("Starting model training...")
            losses, accuracies = trainer.train_model(X, y, epochs=150)
            print("Training complete!")
        else:
            print("No training data collected!")
    
    else:
        print("Invalid choice!")