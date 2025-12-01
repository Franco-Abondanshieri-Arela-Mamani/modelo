import argparse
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
        logger.info(f"\nEpoch {epoch+1}/{Config.NUM_EPOCHS}")
        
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
