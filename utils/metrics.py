import json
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
