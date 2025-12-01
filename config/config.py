import torch
from pathlib import Path

class Config:
    PROJECT_ROOT = Path(__file__).parent.parent
    
    NUM_CLASSES = 29
    CLASS_NAMES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space"
    ]
    
    INPUT_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    BATCH_SIZE = 32
    NUM_WORKERS = 2
    PIN_MEMORY = False
    PERSISTENT_WORKERS = False
    PREFETCH_FACTOR = 2
    
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS = 100
    PATIENCE = 10
    
    SEED = 42
    
    DEVICE = torch.device("cpu")
    
    USE_AMP = False
    USE_COMPILE = False
    
    @classmethod
    def get_data_dir(cls, default="./dataset"):
        return Path(default)
    
    @classmethod
    def get_checkpoint_dir(cls, default="./checkpoints"):
        path = Path(default)
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @classmethod
    def get_results_dir(cls, default="./results"):
        path = Path(default)
        path.mkdir(parents=True, exist_ok=True)
        return path
