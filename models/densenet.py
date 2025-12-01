import torch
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
