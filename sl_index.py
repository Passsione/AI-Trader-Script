from datetime import date
import time
from data_processing import SLDataProcessor as dp
import torch
import model_factory as mf
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import trading_environment as te
import data_manager


# --- Set device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
SMA_window = 10

# -- Supervised learning --- 
class Supervised_learning:

    # # 1. Configuration
    # FEATURES = [] # All features used by the model
    # TARGETS = []
    # SEQ_LENGTH = 1
    # data_processor = None
    # train_loader, test_loader = None, None

    def __init__(self, features, targets, sequence_length = 6):
        self.FEATURES = features
        self.TARGETS = targets
        self.SEQ_LENGTH = sequence_length

    def train_specific_model(self, fileName: str, SYMBOLS, epochs = 50):
        '''
         Supervised Learning for a single model 
        '''
        with open(fileName, 'r') as file:
            config = mf.yaml.safe_load(file)

        # You can now pass this dictionary to your model
        model = mf.FlexibleModel(config, fileName.split(".")[0])

        # Fetch data for multiple symbols
        month = 6
        day = 9
        start = max(1, month - 6)
        historical_data = data_manager.EnhancedDataManager.get_market_data(SYMBOLS, f"2024-{start}-{day}", f"2025-{month}-{day}")
        
        # Add your feature engineering here, applied to each group
        
        historical_data['High_Low_Spread'] = historical_data['High'] - historical_data['Low']
        historical_data['Future_Close'] = historical_data['Close'].shift(-5) # predict the close 5 steps ahead
        historical_data['Is_Volatile'] = (historical_data['Close'].pct_change().abs() > 0.02).astype(int) # a classification target
        historical_data['Volume_Gradient'] = historical_data['Volume'].diff()
        historical_data[f'SMA_{SMA_window}'] = historical_data.groupby('symbol')['Close'].rolling(SMA_window).mean().reset_index(0, drop=True)

        historical_data.dropna(inplace=True)
        
        # Process the combined dataframe
        self.data_processor = dp(self.FEATURES, self.TARGETS, self.SEQ_LENGTH)
        self.data_processor.process_historical_data(historical_data)
        self.train_loader, self.test_loader = self.data_processor.get_dataloaders(batch_size=64)

        print(f"\n--- {fileName} Architecture ---")
        print(model)
        
        # model.name -= " Post-training"
        
        self.model_evaluation(model, self.data_processor)
        self.train_and_evaluate_model(model, self.train_loader, self.test_loader, model.name, num_epochs=epochs)
        model.name += " Post-training"
        self.model_evaluation(model, self.data_processor)

    def run_training_cycle(self, model, train_loader, test_loader, num_epochs, lr, display_int=10):
        """A focused training/validation loop used by main training and tuners."""
        model.to(device)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            model.train()
            for sequences, labels in train_loader:
                sequences, labels = sequences.to(device), labels.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            epoch_val_loss = 0
            with torch.no_grad():
                for sequences, labels in test_loader:
                    sequences, labels = sequences.to(device), labels.to(device)
                    outputs = model(sequences)
                    epoch_val_loss += criterion(outputs, labels).item()
            
            avg_epoch_val_loss = epoch_val_loss / len(test_loader)
            if avg_epoch_val_loss < best_val_loss:
                best_val_loss = avg_epoch_val_loss
            
            if (epoch + 1) % display_int == 0 and num_epochs > 1:
                print(f'  Epoch [{epoch+1:02d}/{num_epochs}], Val Loss: {avg_epoch_val_loss:.6f}')
                
        return best_val_loss

    def train_and_evaluate_model(self, model, train_loader, test_loader, model_name, num_epochs=50, lr=0.001):
        """Main training function that saves the best model."""
        print(f"\n--- Starting Full Training for {model_name} ---")
        val_loss = self.run_training_cycle(model, train_loader, test_loader, num_epochs, lr)
        model_save_path = f"{model_name}_best.pth"
        torch.save(model.state_dict(), model_save_path)
        print(f"--- Training Complete ---")
        print(f"Final validation loss: {val_loss:.6f}. Best model saved to: {model_save_path}")

    def plot_evaluation(self, predictions_real, actuals_real, target_names, model_name, symbol_name=None):
        """
        UPDATED: Plots predictions and actuals, adding the symbol name to the title.
        """
        num_targets = predictions_real.shape[1]
        fig, axes = plt.subplots(num_targets, 1, figsize=(7, 5 * num_targets), sharex=True)
        if num_targets == 1:
            axes = [axes]

        # --- UPDATE THIS BLOCK ---
        title = f"Model Evaluation: {model_name}"
        if symbol_name:
            title = f"Model Evaluation for {symbol_name}: {model_name}"
        fig.suptitle(title, fontsize=16)
        # --- END OF BLOCK ---

        for i in range(num_targets):
            axes[i].plot(actuals_real[:, i], label="Actual Values", color='blue', alpha=0.8)
            axes[i].plot(predictions_real[:, i], label="Predicted Values", color='red', linestyle='--', alpha=0.9)
            axes[i].set_title(f"Target: {target_names[i]}", fontsize=14)
            axes[i].set_ylabel("Value (Inverse Transformed)", fontsize=12)
            axes[i].legend()
            axes[i].grid(True, which='both', linestyle='--', linewidth=0.5)

        axes[-1].set_xlabel("Time Steps (Test Set)", fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

    def model_evaluation(self, model, data_processor, batch_size=64):
        """
        REFACTORED: Evaluates the model per-symbol and shows aggregate results.
        """
        print("\n--- Evaluating Model ---")
        model.to(device)
        model.eval()

        if len(data_processor.X_test) == 0:
            print("  No test data to evaluate.")
            return

        # Create a test loader with the full test set
        X_test_tensor = torch.tensor(data_processor.X_test, dtype=torch.float32)
        y_test_tensor = torch.tensor(data_processor.y_test, dtype=torch.float32)
        if data_processor.num_targets == 1 and len(y_test_tensor.shape) == 1:
            y_test_tensor = y_test_tensor.unsqueeze(1)
        test_loader_full = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=batch_size)

        all_predictions_scaled, all_actuals_scaled = [], []
        with torch.no_grad():
            for sequences, labels in test_loader_full:
                sequences = sequences.to(device)
                outputs = model(sequences)
                all_predictions_scaled.extend(outputs.cpu().numpy())
                all_actuals_scaled.extend(labels.numpy())

        predictions_real = data_processor.inverse_transform_targets(np.array(all_predictions_scaled))
        actuals_real = data_processor.inverse_transform_targets(np.array(all_actuals_scaled))

        # --- NEW PER-SYMBOL EVALUATION LOGIC ---
        # Combine results into a DataFrame for easy filtering
        results_df = pd.DataFrame(data_processor.symbols_test, columns=['symbol'])
        for i, name in enumerate(data_processor.target_columns):
            results_df[f'pred_{name}'] = predictions_real[:, i]
            results_df[f'actual_{name}'] = actuals_real[:, i]

        avg_rmse_scores = {name: [] for name in data_processor.target_columns}

        # Evaluate each symbol and plot
        for symbol, symbol_df in results_df.groupby('symbol'):
            print(f"\n  --- Results for {symbol} ---")
            symbol_preds = symbol_df[[f'pred_{name}' for name in data_processor.target_columns]].values
            symbol_actuals = symbol_df[[f'actual_{name}' for name in data_processor.target_columns]].values

            for i, name in enumerate(data_processor.target_columns):
                mse = np.mean((symbol_preds[:, i] - symbol_actuals[:, i])**2)
                rmse = np.sqrt(mse)
                avg_rmse_scores[name].append(rmse)
                print(f"    Target '{name}' - Test RMSE: {rmse:.4f}")
            
            # Call the updated plotting function
            self.plot_evaluation(symbol_preds, symbol_actuals, data_processor.target_columns, model.name, symbol_name=symbol)

        # --- NEW AVERAGE RMSE CALCULATION ---
        print("\n  --- Average RMSE Across All Symbols ---")
        for name, scores in avg_rmse_scores.items():
            if scores:
                print(f"    Target '{name}' - Avg. Test RMSE: {np.mean(scores):.4f}")

    # === OPTION 2: Run Optuna to find the best hyperparameters ===
    # Uncomment the following lines to run Optuna tuning
    # optuna_tuner = OptunaTuner(data_processor, n_trials=20, tune_epochs=10)
    # best_params = optuna_tuner.tune()
    # print("\nBest hyperparameters found by Optuna:", best_params)
    

    # === OPTION 3: Run Genetic Algorithm to evolve the best architecture ===
    # Uncomment the following lines to run GA tuning
    # ga_tuner = GeneticTuner(data_processor, generations=10, pop_size=8, tune_epochs=5)
    # best_config_from_ga = ga_tuner.tune()
    # print("\nTraining final model with best config from GA...")
    # final_model = mf.FlexibleModel(best_config_from_ga)
    # final_train_loader, final_test_loader = data_processor.get_dataloaders(int(best_config_from_ga['batch_size']))
    # train_and_evaluate_model(final_model, final_train_loader, final_test_loader, "GA_Optimized_Model", num_epochs=50, lr=best_config_from_ga['lr'])
    # model_evaluation(final_model, data_processor)


# --- Model Management --- 
def save_model(model, name: str):
    model_path = f"{name}_model_{time.strftime('%Y%m%d-%H%M%S')}.pth" # .pth or .pt are common extensions
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

def load_model(config: dict, model_path: str, model_name: str = "Loaded Model"):
    """
    FIXED: Loads a model by first initializing its architecture from a config,
    then loading the saved weights (state_dict).
    """
    print(f"\n--- Loading model from {model_path} ---")
    # Step 1: Create a model instance with the correct architecture
    loaded_model = mf.FlexibleModel(config, model_name)
    
    # Step 2: Load the saved weights into the model instance
    try:
        loaded_model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model state_dict loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"An error occurred while loading the model state_dict: {e}")
        return None

    # Step 3: Prepare the model for inference
    loaded_model.to(device) 
    loaded_model.eval() 
    
    return loaded_model

if __name__ == '__main__':

    FEATURES = ['Close', 'High', 'Open', 'Low']
    TARGETS = ['Close', 'High', 'Low',  f'High_Low_Spread', 'Future_Close', 'Is_Volatile']
    
    SEQ_LENGTH = 6  
    
    # Define the symbols you want to train on
    SYMBOLS = ['AAPL', 'MSFT', 'GOOGL']

    sl = Supervised_learning(FEATURES, TARGETS, SEQ_LENGTH)
    # Train your model as before

    # sl.train_specific_model("transformerExample.yaml", SYMBOLS, 150)
    # load_model("transformerExample_best.pth")
    sl.train_specific_model("model_1config.yaml", SYMBOLS, 150)