import argparse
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
    
    logger.info("\n" + "="*50)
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
    logger.info("\nClassification Report:")
    logger.info("\n" + report)
    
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
