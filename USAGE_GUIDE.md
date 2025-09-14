# Posture Detection System - Modular Structure

This project has been reorganized into separate modules for better maintainability and clarity.

## File Structure

### Core Files

1. **`model.py`** - Main entry point with menu system
   - Provides a simple interface to choose between training and analysis
   - Imports and coordinates other modules

2. **`train_data_collector.py`** - Training data collection and model training
   - Contains `PostureTrainingCollector` class
   - Handles interactive data labeling
   - Manages model training process
   - Run directly: `python train_data_collector.py`

3. **`posture_analyzer.py`** - Real-time posture analysis
   - Contains `PostureAnalyzer` class for inference
   - Focused on real-time posture detection
   - Run directly: `python posture_analyzer.py`

4. **`neural_network.py`** - Neural network architecture
   - Contains `ImprovedPostureNet` class
   - Defines the model structure

5. **`utils.py`** - Utility functions
   - Feature extraction functions
   - MediaPipe initialization
   - Helper functions

## Usage

### Method 1: Using the main interface
```bash
python model.py
```
This will present a menu with options for training or analysis.

### Method 2: Direct file execution

#### For Training Data Collection and Model Training:
```bash
python train_data_collector.py
```

#### For Real-time Posture Analysis:
```bash
python posture_analyzer.py
```

## Training Workflow

1. **Collect Training Data**: Run the training collector and label your postures:
   - 'g' = Good Posture
   - 'b' = Bad Posture  
   - 'n' = Neutral Posture
   - 'q' = Quit collection

2. **Train Model**: The system will automatically train after data collection or you can train with existing data.

3. **Files Generated**:
   - `posture_training_features.npy` - Training features
   - `posture_training_labels.npy` - Training labels
   - `improved_posture_model.pth` - Trained model
   - `posture_scaler.pkl` - Feature scaler

## Real-time Analysis

After training, run the analyzer to get real-time posture feedback:
- Green = Good Posture
- Red = Bad Posture
- Yellow = Neutral Posture
- Press ESC to quit

## Dependencies

Make sure you have these packages installed:
```bash
pip install torch torchvision
pip install mediapipe
pip install opencv-python
pip install scikit-learn
pip install numpy
```

## Benefits of This Structure

- **Separation of Concerns**: Training and inference are in separate files
- **Modularity**: Each file has a specific purpose
- **Reusability**: Components can be imported and used independently
- **Maintainability**: Easier to modify and debug specific functionality
- **Flexibility**: Can run training or analysis independently