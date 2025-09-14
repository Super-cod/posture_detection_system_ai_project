# Main entry point - imports from separated modules
from train_data_collector import PostureTrainingCollector
from posture_analyzer import PostureAnalyzer

# Usage example
if __name__ == "__main__":
    print("Posture Detection System")
    print("=======================")
    print("Choose an option:")
    print("1. Collect training data and train model")
    print("2. Use existing model for real-time analysis")
    
    choice = input("Enter your choice (1 or 2): ")
    
    if choice == '1':
        # Use training collector
        trainer = PostureTrainingCollector()
        
        print("Choose training option:")
        print("1. Collect new training data")
        print("2. Train with existing data")
        print("3. Collect new data and train")
        
        train_choice = input("Enter your choice (1, 2, or 3): ")
        
        if train_choice == '1':
            # Collect training data only
            print("Starting training data collection...")
            X, y = trainer.generate_training_data(duration_minutes=3)
            print("Data collection complete!")
            
        elif train_choice == '2':
            # Train with existing data
            X, y = trainer.load_existing_data()
            if X is not None and y is not None:
                print("Starting model training with existing data...")
                losses, accuracies = trainer.train_model(X, y, epochs=150)
                print("Training complete!")
            else:
                print("No existing data found. Please collect data first.")
        
        elif train_choice == '3':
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
    
    elif choice == '2':
        # Use analyzer for real-time analysis
        analyzer = PostureAnalyzer(
            model_path='improved_posture_model.pth',
            scaler_path='posture_scaler.pkl'
        )
        
        # Run real-time analysis
        analyzer.run_real_time_analysis()
    
    else:
        print("Invalid choice!")