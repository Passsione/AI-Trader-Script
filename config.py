# config.py
"""
Central configuration file for the trading bot project.
Acts as a single source of truth for all modules.
"""
import os
import torch
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()
# --- Load Environment Variables ---
ALPHA_VANTAGE_API_KEY= os.getenv('Alpha_Vantage_API_Key')

BINANCE_API_KEY= os.getenv('Binance_Main_Acc_API_Key')
BINANCE_SECRET_KEY= os.getenv('Binance_Secret_Key')
BINANCE_TAX_REPORT_KEY= os.getenv('Binance_Tax_Report_API_Key')

# For Binance Testnet, get keys from: https://testnet.binance.vision/
BINANCE_TESTNET_API_KEY= os.getenv('Binance_TestNet_API_Key')
BINANCE_TESTNET_SECRET_KEY= os.getenv('Binance_TestNet_Secret_Key')

ALPACA_PAPER_API_KEY = os.getenv('ALPACA_PAPER_API_KEY')
ALPACA_PAPER_SECRET_KEY = os.getenv('ALPACA_PAPER_SECRET_KEY')
ALPACA_LIVE_API_KEY = os.getenv('ALPACA_API_KEY')
ALPACA_LIVE_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY')


OANDA_PRACTICE_ACCOUNT_ID = os.getenv('OANDA_PRACTICE_ACCOUNT_ID')
OANDA_PRACTICE_ACCESS_TOKEN = os.getenv('OANDA_PRACTICE_ACCESS_TOKEN')
OANDA_LIVE_ACCOUNT_ID = os.getenv('OANDA_ACCOUNT_ID')
OANDA_LIVE_ACCESS_TOKEN = os.getenv('OANDA_ACCESS_TOKEN')
# --- General Project Settings ---
PROJECT_NAME = "AI_Trading_Framework"
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT_DIR, "../models")
DATA_CACHE_DIR = os.path.join(ROOT_DIR, "../data_cache")
ARCH_CONFIG_PATH = os.path.join(ROOT_DIR, "model_architectures.yaml") # Path to YAML


# --- Model & Training Settings ---
class TrainingConfig:
    """Configuration for the Reinforcement Learning model and training process."""
    
    # --- Agent Selection ---
    AGENT_TYPE_LIST = ['PPO', 'A2C', 'DDPG', 'SAC', 'TD3']
    # NOTE: DDPG, SAC, TD3 are off-policy and may require different environment setups or wrappers.
    # NOTE: For NEAT, you would need a separate training script.
    AGENT_TYPE = AGENT_TYPE_LIST[0]
  
    # Early stopping
    EARLY_STOPPING_PATIENCE = 5  # Stop if no improvement after 5 evaluations
    MIN_IMPROVEMENT = 0.01  # Minimum improvement threshold

    # --- Policy Network Architecture ---
    # 'MlpLstmPolicy': Recurrent network 
    # 'MlpPolicy': Standard feed-forward network.
    # 'CustomKANPolicy': Our new custom policy using Kolmogorov-Arnold Networks.
    # 'RecurrentKANPolicy': A KAN feature extractor followed by an LSTM.
    # 'TransformerPolicy': Our new attention-based policy.

    POLICY_TYPES = ['MlpLstmPolicy', 'MlpPolicy', 'CustomKANPolicy', 'RecurrentKANPolicy', 'TransformerPolicy']
    POLICY_TYPE = POLICY_TYPES[0]

    # The name of the model architecture to load from the YAML file
    MODEL_ARCHITECTURE = f'{AGENT_TYPE}_{POLICY_TYPE}'
    # --- RNN Specific Settings ---
    RNN_SEQUENCE_LENGTH = 5
    
    # --- KAN Specific Settings ---
    KAN_ARCHITECTURE = [6, 12] # Input -> KAN ARCHITECTURE -> Output
    KAN_N_STEPS = 512
    KAN_BATCH_SIZE = 32  # Smaller batch size for memory efficiency

    # --- Transformer Specific Settings ---
    class TransformerConfig:
        N_HEAD = 14  # Number of attention heads.
        K = 40      # Number of multiples of N_HEAD 
        D_MODEL = N_HEAD * K    # The main dimension of the transformer. Must be divisible by N_HEAD.
        NUM_ENCODER_LAYERS = 14 # Number of transformer layers to stack.
        DROPOUT = 0.1       # Dropout rate.


    # --- Core Hyperparameters ---
    # How many past time steps the agent sees 
    SEQUENCE_LENGTH = 15 if POLICY_TYPE not in [POLICY_TYPES[0], POLICY_TYPES[3]] else RNN_SEQUENCE_LENGTH
    TOTAL_TIMESTEPS = 400000  # Total steps for training
    INITIAL_BALANCE = 10013
    TRANSACTION_FEE_PERCENT = 0.005 # Standard fee for many exchanges

    # --- Environment Settings ---
    # Shuffle the order of assets in the observation at each step.
    SHUFFLE_ASSETS =  False
    # When trained on shuffled assests the model: when below half the initial and made 11,928.16 in 15 days when unshuffled
    
    # --- Optuna Hyperparameter Tuning ---
    # Set to True to run Optuna before the main training session.
    ENABLE_OPTUNA_TUNING = False
    OPTUNA_TRIALS = 20
    OPTUNA_TIMEOUT_SECONDS = 7200  # 2 hours

# --- Data Management Settings ---
class DataConfig:
    """Configuration for data fetching and processing."""
    # List of data sources to use.
    # Add more as you implement them in data_manager.py
    SOURCES = ['binance', 'alpaca', 'oanda', 'yahoo']
    
    # Priority of sources for fetching data. Lower index = higher priority.
    SOURCE_PRIORITY = ['binance', 'alpaca', 'oanda', 'yahoo']

    # --- Symbol Configuration ---
    # Symbol ids will be normalized against this
    MAX_SYMBOLS = 10000

    SYMBOL_MODES = ['manual', 'dynamic']
    SYMBOL_MODE = SYMBOL_MODES[1] 
    # Manually define symbols
    SYMBOLS_TO_TRADE = ['DOGEUSDT', 'TRXUSDT', 'ADAUSDT', 'SUIUSDT', 'BTCUSDT', 'ETHUSDT'] # For Binance
    SYMBOL_COUNT = 30 # Number of symbols should the agent expect
    

    # --- Timeframe and Date Range ---
    TIMEFRAMES = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']
    TIMEFRAME = TIMEFRAMES[0]
    
    START_DATE_TRAIN = "2025-01-31"
    END_DATE_TRAIN = "2025-09-21"

    EVAL_START_DATE = "2025-09-22"
    EVAL_END_DATE = "2025-10-03"

    # --- Feature Engineering ---
    # List of features to be used by the agent
    FEATURES = ['Open', 'High', 'Low', 'Close', 'Volume',
                'symbol_id',
                'hour_sin', 'hour_cos', 
                'minute_sin', 'minute_cos', 
                'year',
                'day_of_year_sin', 'day_of_year_cos',
                # 'day_of_week_sin', 'day_of_week_cos',
                'SMA_20', 'RSI_14', 'MACD', 'Upper_BB', 'Lower_BB']
    if TrainingConfig.SHUFFLE_ASSETS and 'symbol_id' not in FEATURES:
        FEATURES.append('symbol_id')


class PerformanceConfig:
    """Configuration for the performance tax and dynamic baseline."""
    # The percentage of new profits to 'tax' and secure.
    TAX_RATE = .75  # Secure 75% of new profits

    # The drawdown percentage from the high-water mark that triggers a baseline reset.
    BASELINE_RESET_THRESHOLD = 0.20 # If value drops 20% from the peak, reset baseline

class OffPolicyConfig:
    """Hyperparameters specific to off-policy RL agents (SAC, DDPG, TD3)."""
    # The size of the replay buffer.
    BUFFER_SIZE = int(1e6)  # 1,000,000 transitions

    # How many steps of random actions to take to initially fill the buffer.
    LEARNING_STARTS = 10000

    # The soft update coefficient (polyak averaging) for target networks.
    TAU = 0.005
    
    # Batch size for learning from the replay buffer.
    # We can reuse the KAN batch size for simplicity.
    BATCH_SIZE = TrainingConfig.KAN_BATCH_SIZE

class EvaluationConfig:
    """Configuration for faster evaluation"""
    # Reduce evaluation data size
    EVAL_DAYS = 30  # Only use last 30 days for evaluation instead of full period
    EVAL_FREQ = 10000  # Increase eval frequency (was 5000)
    EVAL_EPISODES = 1  # Number of episodes to run during evaluation
    
    # Fast evaluation mode
    FAST_EVAL = TrainingConfig.POLICY_TYPE in [TrainingConfig.POLICY_TYPES[2], TrainingConfig.POLICY_TYPES[3]]  # Enable fast evaluation mode for KANs
    EVAL_DETERMINISTIC = True  # Use deterministic actions for consistency
    
    # Memory optimization
    CLEAR_CACHE_FREQ = 100  # Clear GPU cache every N steps
    BATCH_SIZE_EVAL = 32  # Smaller batch size for evaluation

# --- Live Trading & Broker Settings ---
class LiveTraderConfig:
    """Configuration for the live trading simulation and broker connection."""

    
    ACCOUNTS = [
        'binance_testnet',
        'binance_main',
        'alpaca_paper',
        'alpaca_main',
        'oanda_practice',
        'oanda_main',
        'paper_in_memory'
    ]
    ACTIVE_ACCOUNT = ACCOUNTS[2]
    BROKER_CONFIGS = {
        "binance_testnet": {
            "api_key": BINANCE_TESTNET_API_KEY,
            "api_secret": BINANCE_TESTNET_SECRET_KEY,
            "paper": False, # It's not our paper sim, but it is a testnet
            "testnet": True # Flag for binance client
        },
        "binance_main": {
            "api_key": BINANCE_API_KEY,
            "api_secret": BINANCE_SECRET_KEY,
            "paper": False, # This is a live account
            "testnet": False # This is not a testnet account
        },
        "alpaca_paper": {
            "api_key": ALPACA_PAPER_API_KEY,
            "api_secret": ALPACA_PAPER_SECRET_KEY,
            "paper_url": "https://paper-api.alpaca.markets", # Specific URL for paper trading
            "paper": True,
            "asset_class": "us_equity"
        },
         "alpaca_main": {
            "api_key": ALPACA_LIVE_API_KEY, 
            "api_secret": ALPACA_LIVE_SECRET_KEY,
            "live_url": "https://api.alpaca.markets", 
            "paper": False, 
            "asset_class": "us_equity"
        },
        "oanda_practice": {
            "account_id": OANDA_PRACTICE_ACCOUNT_ID, 
            "access_token": OANDA_PRACTICE_ACCESS_TOKEN,
            "environment": "practice", 
            "paper": True, 
            "asset_class": "forex"
        },
        "oanda_main": {
            "account_id": OANDA_LIVE_ACCOUNT_ID, 
            "access_token": OANDA_LIVE_ACCESS_TOKEN,
            "environment": "live", 
            "paper": False, 
            "asset_class": "forex"
        },
        "paper_in_memory": {
            "paper": True
        },
    }
    STATUS_UPDATE_INTERVAL_SECONDS = 30

# --- WebSocket Configuration ---
class WebSocketConfig:
    """Configuration for WebSocket data streams."""
    BINANCE_COMBINED_STREAM_URL = "wss://stream.binance.com:9443/stream?streams="
    BINANCE_TESTNET_STREAM_URL = "wss://stream.testnet.binance.vision/stream?streams="

# --- Live Retraining Configuration ---
class RetrainingConfig:
    """Configuration for periodic model retraining on live data."""
    RETRAIN_TRIGGER_COUNT = 1000
    RETRAIN_TIMESTEPS = 50000
    # Unified cache path for both historical and live data
    MARKET_DATA_CACHE_PATH = os.path.join(DATA_CACHE_DIR, 'market_data_cache.parquet')

# --- Hyperparameter Optimizer Configuration ---
class HyperparameterOptimizationConfig:
    """Configuration for hyperparameter optimization"""
    
    # Enable/disable optimization
    ENABLE_OPTIMIZATION = True
    
    # Optimization method: 'optuna', 'ray_tune', 'hyperopt', 'grid_search'
    OPTIMIZATION_METHOD = 'optuna'
    
    # Number of optimization trials
    N_TRIALS = 100
    
    # Training timesteps per trial (reduce for faster optimization)
    TRIAL_TIMESTEPS = 30000
    
    # Evaluation episodes per trial
    EVAL_EPISODES_PER_TRIAL = 5
    
    # Optimization timeout (seconds, None for no timeout)
    OPTIMIZATION_TIMEOUT = 3600  # 1 hour
    
    # Parallel trials (for Ray Tune)
    CONCURRENT_TRIALS = 4
    
    # Early stopping patience for individual trials
    TRIAL_PATIENCE = 5
    
    # Save optimization results
    SAVE_OPTIMIZATION_RESULTS = True
    
    # Resume from previous optimization
    RESUME_OPTIMIZATION = False
    OPTIMIZATION_STUDY_NAME = "rl_trading_optimization"
    
    # Database for Optuna (SQLite)
    OPTUNA_DB_URL = f"sqlite:///{os.path.join(MODELS_DIR, 'optuna_studies.db')}"
    
    # Advanced options
    USE_PRUNING = True  # Early stopping of unpromising trials
    PRUNING_WARMUP_STEPS = 10
    
    # Multi-objective optimization (experimental)
    MULTI_OBJECTIVE = False
    OBJECTIVES = ['reward', 'sharpe_ratio', 'max_drawdown']

class HyperparameterSearchSpaces:
    """Define search spaces for different components"""
    
    @staticmethod
    def get_network_architecture_space():
        """Network architecture search space"""
        return {
            'n_layers_pi': (1, 5),  # Policy network layers
            'n_layers_vf': (1, 5),  # Value function layers
            'layer_sizes': [32, 64, 128, 256, 512, 1024],
            'activation_functions': ['relu', 'tanh', 'elu', 'swish'],
            'use_batch_norm': [True, False],
            'dropout_rate': (0.0, 0.5),
            'layer_norm': [True, False]
        }
    
    @staticmethod
    def get_learning_params_space():
        """Learning parameters search space"""
        return {
            'learning_rate': (1e-6, 1e-2),  # Log scale
            'lr_schedule': ['constant', 'linear', 'cosine'],
            'optimizer': ['adam', 'rmsprop', 'sgd'],
            'weight_decay': (0.0, 1e-3),
            'gradient_clip': (0.1, 2.0)
        }
    
    @staticmethod
    def get_ppo_specific_space():
        """PPO-specific hyperparameters"""
        return {
            'n_steps': [256, 512, 1024, 2048, 4096, 8192],
            'batch_size': [32, 64, 128, 256, 512],
            'n_epochs': (3, 20),
            'gamma': (0.9, 0.9999),
            'gae_lambda': (0.8, 1.0),
            'clip_range': (0.1, 0.4),
            'clip_range_vf': (0.1, 0.4),
            'ent_coef': (1e-8, 1e-2),  # Log scale
            'vf_coef': (0.1, 1.0),
            'max_grad_norm': (0.3, 2.0),
            'target_kl': (0.001, 0.05)
        }
    
    @staticmethod
    def get_sac_specific_space():
        """SAC-specific hyperparameters"""
        return {
            'buffer_size': [50000, 100000, 200000, 500000, 1000000],
            'learning_starts': (1000, 10000),
            'batch_size': [64, 128, 256, 512],
            'tau': (0.001, 0.02),
            'gamma': (0.95, 0.9999),
            'train_freq': [1, 4, 8, 16],
            'ent_coef': ['auto', 0.01, 0.1, 0.5, 1.0],
            'target_update_interval': [1, 2, 4],
            'gradient_steps': [1, 2, 4, 8]
        }
    
    @staticmethod
    def get_environment_space():
        """Environment-specific parameters"""
        return {
            'reward_scaling': (0.1, 10.0),
            'transaction_cost': (0.0001, 0.01),
            'max_position_size': (0.1, 1.0),
            'risk_penalty': (0.0, 1.0),
            'diversification_reward': (0.0, 0.5)
        }

class OptimizationCallbacks:
    """Custom callbacks for optimization"""
    
    @staticmethod
    def optuna_callback(study, trial):
        """Callback for Optuna optimization"""
        if trial.value is not None:
            print(f"Trial {trial.number}: {trial.value:.4f}")
            
            # Save intermediate results every 10 trials
            if trial.number % 10 == 0:
                best_params = study.best_params
                best_value = study.best_value
                print(f"Best so far: {best_value:.4f} with params: {best_params}")
    
    @staticmethod
    def early_stopping_callback(study, trial):
        """Early stopping if no improvement"""
        if trial.number > 20:  # Start checking after 20 trials
            recent_trials = study.trials[-10:]  # Last 10 trials
            recent_values = [t.value for t in recent_trials if t.value is not None]
            
            if len(recent_values) >= 10:
                improvement = max(recent_values) - study.best_value
                if improvement < 0.01:  # Less than 1% improvement
                    study.stop()
                    print("Early stopping: No significant improvement in last 10 trials")

class AutoMLConfig:
    """Configuration for AutoML-style model selection"""
    
    # Enable automatic model selection
    ENABLE_AUTO_MODEL_SELECTION = False
    
    # Models to compare
    MODELS_TO_COMPARE = ['PPO', 'A2C', 'SAC', 'TD3']
    
    # Policies to compare
    POLICIES_TO_COMPARE = ['MlpPolicy', 'CustomKANPolicy', 'TransformerPolicy']
    
    # Cross-validation folds for model comparison
    CV_FOLDS = 3
    
    # Ensemble methods
    USE_ENSEMBLE = False
    ENSEMBLE_METHODS = ['voting', 'stacking', 'weighted_average']
    
    # Meta-learning
    USE_META_LEARNING = False
    META_LEARNING_EPISODES = 1000


def setup_optimization_directories():
    """Setup directories for optimization results"""
    opt_dir = os.path.join(MODELS_DIR, "optimization")
    os.makedirs(opt_dir, exist_ok=True)
    
    subdirs = ['studies', 'trials', 'best_models', 'reports']
    for subdir in subdirs:
        os.makedirs(os.path.join(opt_dir, subdir), exist_ok=True)
    
    return opt_dir

# Utility functions for parameter validation
def validate_optimization_config():
    """Validate optimization configuration"""
    config = HyperparameterOptimizationConfig()
    
    if config.ENABLE_OPTIMIZATION:
        if config.OPTIMIZATION_METHOD not in ['optuna', 'ray_tune', 'hyperopt', 'grid_search']:
            raise ValueError(f"Invalid optimization method: {config.OPTIMIZATION_METHOD}")
        
        if config.N_TRIALS <= 0:
            raise ValueError("N_TRIALS must be positive")
        
        if config.TRIAL_TIMESTEPS <= 0:
            raise ValueError("TRIAL_TIMESTEPS must be positive")
    
    return True

def get_optimized_hyperparameters(agent_type='PPO'):
    """Get optimized hyperparameters or fallback to defaults"""
    
    # Try to load from previous optimization
    opt_results_path = os.path.join(MODELS_DIR, f"optimization/best_params_{agent_type}.pkl")
    
    if os.path.exists(opt_results_path):
        import pickle
        with open(opt_results_path, 'rb') as f:
            results = pickle.load(f)
        return results['best_params']
    
    # Fallback to sensible defaults
    default_params = {
        'PPO': {
            'learning_rate': 3e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_range': 0.2,
            'ent_coef': 0.0,
            'vf_coef': 0.5,
            'max_grad_norm': 0.5,
            'policy_kwargs': {
                'net_arch': dict(pi=[256, 256], vf=[256, 256]),
                'activation_fn': torch.nn.Tanh
            }
        },
        'SAC': {
            'learning_rate': 3e-4,
            'buffer_size': 200000,
            'learning_starts': 10000,
            'batch_size': 256,
            'tau': 0.005,
            'gamma': 0.99,
            'train_freq': 1,
            'ent_coef': 'auto',
            'policy_kwargs': {
                'net_arch': dict(pi=[256, 256], qf=[256, 256])
            }
        }
    }
    
    return default_params.get(agent_type, default_params['PPO'])

# --- Function to create necessary directories ---
def setup_directories():
    """Creates required directories if they don't exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)

