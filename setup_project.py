import os
from pathlib import Path

def create_file(filepath, content):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Creado: {filepath}")

print("🚀 Creando estructura del proyecto ASL Classification...")
print("="*70)

create_file('config/__init__.py', '''from .config import Config

__all__ = ['Config']
''')

create_file('config/config.py', '''import torch
from pathlib import Path

class Config:
    PROJECT_ROOT = Path(__file__).parent.parent
    
    NUM_CLASSES = 52
    CLASS_NAMES = [
        "A_I", "A_D", "B_I", "B_D", "C_I", "C_D", "D_I", "D_D",
        "E_I", "E_D", "F_I", "F_D", "G_I", "G_D", "H_I", "H_D",
        "I_I", "I_D", "J_I", "J_D", "K_I", "K_D", "L_I", "L_D",
        "M_I", "M_D", "N_I", "N_D", "O_I", "O_D", "P_I", "P_D",
        "Q_I", "Q_D", "R_I", "R_D", "S_I", "S_D", "T_I", "T_D",
        "U_I", "U_D", "V_I", "V_D", "W_I", "W_D", "X_I", "X_D",
        "Y_I", "Y_D", "Z_I", "Z_D"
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
''')

create_file('models/__init__.py', '''from .densenet import initialize_densenet, load_checkpoint

__all__ = ['initialize_densenet', 'load_checkpoint']
''')

create_file('models/densenet.py', '''import torch
import torch.nn as nn
from torchvision import models

def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

def initialize_densenet(num_classes, feature_extract=False, use_pretrained=True):
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if use_pretrained else None)
    
    set_parameter_requires_grad(model, feature_extract)
    
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, num_classes)
    
    return model

def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model
''')

create_file('data/__init__.py', '''from .dataloader import create_dataloader, get_transforms

__all__ = ['create_dataloader', 'get_transforms']
''')

create_file('data/dataloader.py', '''import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config.config import Config

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize(Config.INPUT_SIZE),
            transforms.RandomCrop(Config.INPUT_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(Config.MEAN, Config.STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(Config.INPUT_SIZE),
            transforms.CenterCrop(Config.INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(Config.MEAN, Config.STD)
        ])

def create_dataloader(data_dir, split='train', batch_size=None, num_workers=None, shuffle=True):
    batch_size = batch_size or Config.BATCH_SIZE
    num_workers = num_workers or Config.NUM_WORKERS
    
    transform = get_transforms(train=(split == 'train'))
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': Config.PIN_MEMORY,
    }
    
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = Config.PERSISTENT_WORKERS
        loader_kwargs['prefetch_factor'] = Config.PREFETCH_FACTOR
    
    return DataLoader(dataset, **loader_kwargs)
''')

create_file('utils/__init__.py', '''from .logging_utils import setup_logger
from .metrics import compute_metrics, save_metrics, save_confusion_matrix, get_classification_report, save_training_history
from .visualization import plot_confusion_matrix, plot_training_history

__all__ = [
    'setup_logger',
    'compute_metrics',
    'save_metrics',
    'save_confusion_matrix',
    'get_classification_report',
    'save_training_history',
    'plot_confusion_matrix',
    'plot_training_history'
]
''')

create_file('utils/logging_utils.py', '''import logging
import sys
from pathlib import Path

def setup_logger(name, log_file=None, level=logging.INFO):
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger
''')

create_file('utils/metrics.py', '''import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

def compute_metrics(y_true, y_pred, class_names):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'num_samples': len(y_true)
    }
    
    return metrics, conf_matrix

def save_metrics(metrics, save_path):
    save_path = Path(save_path)
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)

def save_confusion_matrix(conf_matrix, class_names, save_path):
    save_path = Path(save_path)
    df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)
    df.to_csv(save_path)

def get_classification_report(y_true, y_pred, class_names):
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

def save_training_history(history, save_path):
    save_path = Path(save_path)
    with open(save_path, 'w') as f:
        json.dump(history, f, indent=4)
''')

create_file('utils/visualization.py', '''import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

def plot_confusion_matrix(conf_matrix, class_names, save_path, normalize=False, figsize=(20, 20)):
    if normalize:
        conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if len(class_names) > 30:
        annot = False
        font_scale = 0.8
    else:
        annot = True
        font_scale = 1.0
    
    sns.set(font_scale=font_scale)
    sns.heatmap(
        conf_matrix,
        annot=annot,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
        ax=ax
    )
    
    ax.set_xlabel('Predicted labels', fontsize=12)
    ax.set_ylabel('True labels', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14)
    
    plt.xticks(rotation=90, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_training_history(history, save_path):
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
''')

create_file('train.py', '''import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config.config import Config
from models.densenet import initialize_densenet
from data.dataloader import create_dataloader
from utils.logging_utils import setup_logger
from utils.metrics import save_training_history
from utils.visualization import plot_training_history

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_epoch(model, dataloader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        if use_amp:
            with torch.amp.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device, use_amp):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.inference_mode():
        for inputs, labels in tqdm(dataloader, desc='Validation'):
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            if use_amp:
                with torch.amp.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def train(args):
    set_seed(Config.SEED)
    
    logger = setup_logger('train', args.log_file)
    logger.info(f"Training on device: {Config.DEVICE}")
    logger.info(f"Using AMP: {Config.USE_AMP and Config.DEVICE.type == 'cuda'}")
    logger.info(f"Using torch.compile: {Config.USE_COMPILE}")
    
    train_dir = Config.get_data_dir(args.data_dir) / 'train'
    val_dir = Config.get_data_dir(args.data_dir) / 'val'
    
    train_loader = create_dataloader(train_dir, split='train', shuffle=True)
    val_loader = create_dataloader(val_dir, split='val', shuffle=False)
    
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    
    model = initialize_densenet(Config.NUM_CLASSES, feature_extract=False, use_pretrained=True)
    model = model.to(Config.DEVICE)
    
    if Config.USE_COMPILE and hasattr(torch, 'compile'):
        model = torch.compile(model)
        logger.info("Model compiled with torch.compile()")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    use_amp = Config.USE_AMP and Config.DEVICE.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    checkpoint_dir = Config.get_checkpoint_dir(args.checkpoint_dir)
    best_checkpoint_path = checkpoint_dir / 'best.pt'
    
    for epoch in range(Config.NUM_EPOCHS):
        logger.info(f"\\nEpoch {epoch+1}/{Config.NUM_EPOCHS}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, Config.DEVICE, use_amp)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, Config.DEVICE, use_amp)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            model_to_save = model.module if hasattr(model, 'module') else model
            if hasattr(model_to_save, '_orig_mod'):
                model_to_save = model_to_save._orig_mod
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }, best_checkpoint_path)
            logger.info(f"Saved best model to {best_checkpoint_path}")
        else:
            patience_counter += 1
            logger.info(f"Patience: {patience_counter}/{Config.PATIENCE}")
            
            if patience_counter >= Config.PATIENCE:
                logger.info("Early stopping triggered")
                break
    
    results_dir = Config.get_results_dir(args.results_dir)
    save_training_history(history, results_dir / 'training_history.json')
    plot_training_history(history, results_dir / 'training_curves.png')
    logger.info(f"Training completed. Results saved to {results_dir}")

def main():
    parser = argparse.ArgumentParser(description='Train ASL Classification Model')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Path to dataset')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Path to save checkpoints')
    parser.add_argument('--results_dir', type=str, default='./results', help='Path to save results')
    parser.add_argument('--log_file', type=str, default=None, help='Log file path')
    
    args = parser.parse_args()
    train(args)

if __name__ == '__main__':
    main()
''')

create_file('evaluate.py', '''import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config.config import Config
from models.densenet import initialize_densenet, load_checkpoint
from data.dataloader import create_dataloader
from utils.logging_utils import setup_logger
from utils.metrics import compute_metrics, save_metrics, save_confusion_matrix, get_classification_report
from utils.visualization import plot_confusion_matrix

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def evaluate(args):
    set_seed(Config.SEED)
    
    logger = setup_logger('evaluate', args.log_file)
    logger.info(f"Evaluating on device: {Config.DEVICE}")
    
    val_dir = Config.get_data_dir(args.data_dir) / 'val'
    val_loader = create_dataloader(val_dir, split='val', shuffle=False)
    
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    model = initialize_densenet(Config.NUM_CLASSES, feature_extract=False, use_pretrained=False)
    model = load_checkpoint(model, args.checkpoint, Config.DEVICE)
    model = model.to(Config.DEVICE)
    model.eval()
    
    if Config.USE_COMPILE and hasattr(torch, 'compile'):
        model = torch.compile(model)
        logger.info("Model compiled with torch.compile()")
    
    y_true = []
    y_pred = []
    
    use_amp = Config.USE_AMP and Config.DEVICE.type == 'cuda'
    
    with torch.inference_mode():
        for inputs, labels in tqdm(val_loader, desc='Evaluating'):
            inputs, labels = inputs.to(Config.DEVICE, non_blocking=True), labels.to(Config.DEVICE, non_blocking=True)
            
            if use_amp:
                with torch.amp.autocast(device_type='cuda'):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
            
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
    
    metrics, conf_matrix = compute_metrics(y_true, y_pred, Config.CLASS_NAMES)
    
    logger.info("\\n" + "="*50)
    logger.info("Evaluation Results:")
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall: {metrics['recall']:.4f}")
    logger.info(f"F1-Score: {metrics['f1_score']:.4f}")
    logger.info("="*50)
    
    results_dir = Config.get_results_dir(args.results_dir)
    
    save_metrics(metrics, results_dir / 'evaluation_metrics.json')
    logger.info(f"Metrics saved to {results_dir / 'evaluation_metrics.json'}")
    
    save_confusion_matrix(conf_matrix, Config.CLASS_NAMES, results_dir / 'confusion_matrix.csv')
    logger.info(f"Confusion matrix saved to {results_dir / 'confusion_matrix.csv'}")
    
    plot_confusion_matrix(conf_matrix, Config.CLASS_NAMES, results_dir / 'confusion_matrix.png', normalize=False)
    logger.info(f"Confusion matrix plot saved to {results_dir / 'confusion_matrix.png'}")
    
    if args.normalize:
        plot_confusion_matrix(conf_matrix, Config.CLASS_NAMES, results_dir / 'confusion_matrix_normalized.png', normalize=True)
        logger.info(f"Normalized confusion matrix saved to {results_dir / 'confusion_matrix_normalized.png'}")
    
    report = get_classification_report(y_true, y_pred, Config.CLASS_NAMES)
    logger.info("\\nClassification Report:")
    logger.info("\\n" + report)
    
    with open(results_dir / 'classification_report.txt', 'w') as f:
        f.write(report)
    logger.info(f"Classification report saved to {results_dir / 'classification_report.txt'}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate ASL Classification Model')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Path to dataset')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--results_dir', type=str, default='./results', help='Path to save results')
    parser.add_argument('--normalize', action='store_true', help='Save normalized confusion matrix')
    parser.add_argument('--log_file', type=str, default=None, help='Log file path')
    
    args = parser.parse_args()
    evaluate(args)

if __name__ == '__main__':
    main()
''')

create_file('extract_frames.py', '''import argparse
import cv2
import os
from pathlib import Path
from tqdm import tqdm
from utils.logging_utils import setup_logger

def extract_frames(video_path, output_dir, frame_rate=1, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        return 0
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps / frame_rate) if frame_rate > 0 else 1
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_filename = output_dir / f"frame_{saved_count:06d}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            saved_count += 1
            
            if max_frames and saved_count >= max_frames:
                break
        
        frame_count += 1
    
    cap.release()
    return saved_count

def process_videos(args):
    logger = setup_logger('extract_frames', args.log_file)
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    
    if args.recursive:
        video_files = [f for f in input_dir.rglob('*') if f.suffix.lower() in video_extensions]
    else:
        video_files = [f for f in input_dir.glob('*') if f.suffix.lower() in video_extensions]
    
    if not video_files:
        logger.warning(f"No video files found in {input_dir}")
        return
    
    logger.info(f"Found {len(video_files)} video files")
    logger.info(f"Frame rate: {args.frame_rate} fps")
    logger.info(f"Max frames per video: {args.max_frames if args.max_frames else 'unlimited'}")
    
    total_frames = 0
    
    for video_file in tqdm(video_files, desc='Processing videos'):
        if args.preserve_structure:
            relative_path = video_file.relative_to(input_dir)
            video_output_dir = output_dir / relative_path.parent / video_file.stem
        else:
            video_output_dir = output_dir / video_file.stem
        
        frames_saved = extract_frames(
            video_file,
            video_output_dir,
            frame_rate=args.frame_rate,
            max_frames=args.max_frames
        )
        
        total_frames += frames_saved
        logger.info(f"Extracted {frames_saved} frames from {video_file.name}")
    
    logger.info(f"\\nExtraction complete!")
    logger.info(f"Total frames extracted: {total_frames}")
    logger.info(f"Output directory: {output_dir}")

def organize_dataset(args):
    logger = setup_logger('organize_dataset')
    
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    
    train_dir = output_dir / 'train'
    val_dir = output_dir / 'val'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    import shutil
    import random
    
    random.seed(42)
    
    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    
    logger.info(f"Found {len(class_dirs)} classes")
    
    for class_dir in tqdm(class_dirs, desc='Organizing classes'):
        class_name = class_dir.name
        
        images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        random.shuffle(images)
        
        split_idx = int(len(images) * args.train_split)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(exist_ok=True)
        val_class_dir.mkdir(exist_ok=True)
        
        for img in train_images:
            shutil.copy2(img, train_class_dir / img.name)
        
        for img in val_images:
            shutil.copy2(img, val_class_dir / img.name)
        
        logger.info(f"{class_name}: {len(train_images)} train, {len(val_images)} val")
    
    logger.info(f"\\nDataset organized successfully!")
    logger.info(f"Train directory: {train_dir}")
    logger.info(f"Val directory: {val_dir}")

def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos or organize dataset')
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    extract_parser = subparsers.add_parser('extract', help='Extract frames from videos')
    extract_parser.add_argument('--input_dir', type=str, required=True, help='Directory containing videos')
    extract_parser.add_argument('--output_dir', type=str, required=True, help='Directory to save frames')
    extract_parser.add_argument('--frame_rate', type=float, default=1.0, help='Frames per second to extract')
    extract_parser.add_argument('--max_frames', type=int, default=None, help='Maximum frames per video')
    extract_parser.add_argument('--recursive', action='store_true', help='Process videos recursively')
    extract_parser.add_argument('--preserve_structure', action='store_true', help='Preserve directory structure')
    extract_parser.add_argument('--log_file', type=str, default=None, help='Log file path')
    
    organize_parser = subparsers.add_parser('organize', help='Organize extracted frames into train/val split')
    organize_parser.add_argument('--source_dir', type=str, required=True, help='Directory with class folders')
    organize_parser.add_argument('--output_dir', type=str, required=True, help='Output directory for train/val')
    organize_parser.add_argument('--train_split', type=float, default=0.8, help='Train split ratio')
    
    args = parser.parse_args()
    
    if args.command == 'extract':
        process_videos(args)
    elif args.command == 'organize':
        organize_dataset(args)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()
''')

create_file('requirements.txt', '''torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
scikit-learn>=1.3.0
seaborn>=0.12.0
pandas>=2.0.0
matplotlib>=3.7.0
tqdm>=4.65.0
numpy>=1.24.0
''')

create_file('README.md', '''# ASL Classification with DenseNet121

Professional PyTorch implementation for American Sign Language classification with 52 classes.

## Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\\Scripts\\activate

# Install PyTorch CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Training
```bash
python train.py --data_dir D:/dataset --checkpoint_dir D:/checkpoints
```

### 3. Run Evaluation
```bash
python evaluate.py --data_dir D:/dataset --checkpoint D:/checkpoints/best.pt --normalize
```

## Project Structure
```
asl_classification/
├── config/          # Configuration
├── models/          # Model definitions
├── data/            # Data loading
├── utils/           # Utilities
├── train.py         # Training script (Lab 171)
├── evaluate.py      # Evaluation script (Lab 173)
└── extract_frames.py # Frame extraction (Lab 172)
```

## Features
- ✅ CPU optimized (AMD Radeon compatible)
- ✅ Early stopping with patience
- ✅ Professional logging
- ✅ Metrics export (JSON/CSV)
- ✅ Confusion matrix visualization
- ✅ Reproducible (fixed seeds)

## Configuration
Edit `config/config.py` for:
- Batch size (default: 32)
- Learning rate (default: 1e-4)
- Number of epochs (default: 100)
- Early stopping patience (default: 10)
''')

create_file('.gitignore', '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# PyTorch
*.pt
*.pth
*.ckpt

# Data
dataset/
frames/
videos/
checkpoints/
results/
logs/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db
''')

print("="*70)
print("✅ ¡Proyecto creado exitosamente!")
print("="*70)
print()
print("📁 Estructura creada:")
print("   ├── config/")
print("   ├── models/")
print("   ├── data/")
print("   ├── utils/")
print("   ├── train.py")
print("   ├── evaluate.py")
print("   ├── extract_frames.py")
print("   ├── requirements.txt")
print("   ├── README.md")
print("   └── .gitignore")
print()
print("🚀 Próximos pasos:")
print("   1. Activar entorno virtual: venv\\Scripts\\activate")
print("   2. Instalar PyTorch CPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
print("   3. Instalar dependencias: pip install -r requirements.txt")
print("   4. Ejecutar entrenamiento: python train.py --data_dir D:/dataset")
print()
print("💡 Tip: El código está optimizado para CPU (AMD Radeon compatible)")
print("="*70)