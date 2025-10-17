"""
NXNSMamba: Mamba-based network traffic classification model

This module implements a deep learning model for DNS traffic analysis, combining
Mamba architecture, residual blocks, and PSFM feature fusion modules for network
traffic classification tasks.

Main components:
- NXNSMamba: Main classification model
- Training and validation functions
- Data preprocessing and loading
- Logging system
"""

import os
import sys
import math
import logging
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import numpy as np
from torchvision import datasets, transforms
from sklearn.utils import compute_class_weight
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix

from timm.models.layers import DropPath, trunc_normal_
from tqdm import tqdm

from models_mamba import create_block, RMSNorm, rms_norm_fn, StrideEmbed
from PSFM import PSFM
from Undersampler import *
from ResidualBlock import ResidualBlock


# ===========================
# Logging Configuration
# ===========================
def setup_logging(log_dir='logs'):
    """Setup logging configuration"""
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(log_dir, f'training_{timestamp}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return logging.getLogger(__name__)


# ===========================
# NXNSMamba Model Definition
# ===========================

class NXNSMamba(nn.Module):
    """
    NXNSMamba: Mamba-based network traffic classification model
    
    Combines Mamba architecture, residual blocks, and PSFM feature fusion
    for DNS network traffic classification.
    """
    def __init__(self, img_size=40, stride_size=4, in_chans=1,
                 embed_dim=256, depth=4,
                 decoder_embed_dim=128, decoder_depth=2,
                 num_classes=1000,
                 norm_pix_loss=False,
                 drop_path_rate=0.1,
                 bimamba_type="none",
                 is_pretrain=False,
                 device=None, dtype=None,
                 **kwargs):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        kwargs.update(factory_kwargs)
        
        # Basic configuration
        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim
        self.is_pretrain = is_pretrain
        self.norm_pix_loss = norm_pix_loss

        # Convolutional layers
        self.conv1 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()

        # Residual block for local feature extraction
        self.residual_block = ResidualBlock(channels=256)

        # Patch embedding
        self.patch_embed = StrideEmbed(img_size, img_size, stride_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        
        # Classification token and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        num_cls_token = 1
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + num_cls_token, embed_dim))
        
        # DropPath configuration
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        
        # Mamba blocks
        self.blocks = nn.ModuleList([
            create_block(
                embed_dim,
                ssm_cfg=None,
                norm_epsilon=1e-5,
                rms_norm=True,
                residual_in_fp32=True,
                fused_add_norm=True,
                layer_idx=i,
                if_bimamba=False,
                bimamba_type=bimamba_type,
                drop_path=inter_dpr[i],
                if_devide_out=True,
                init_layer_scale=None,
            ) for i in range(depth)
        ])
        
        # Final normalization
        self.norm_f = RMSNorm(embed_dim, eps=1e-5)

        # Classification head
        if not is_pretrain:
            self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        # Additional layers
        self.ln = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.BatchNorm1d(401)

        # PSFM feature fusion module
        self.PSFM = PSFM(Channel=401)

        # Initialize weights
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize model weights"""
        trunc_normal_(self.pos_embed, std=.02)
        torch.nn.init.normal_(self.cls_token, std=.02)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """Initialize layer weights"""
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_model(self, x):
        """Core forward pass logic"""
        B, C, H, W = x.shape
        
        # Patch embedding
        x = self.patch_embed(x.reshape(B, C, -1))
        x = x + self.pos_embed[:, :-1, :]

        # Add classification token
        cls_token = self.cls_token + self.pos_embed[:, -1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((x, cls_tokens), dim=1)
        
        # Residual block processing
        x, residual = self.residual_block(x)
        hidden_states = x

        # Mamba blocks processing
        for blk in self.blocks:
            hidden_states, residual = blk(hidden_states, residual)

        # Final normalization and residual connection
        fused_add_norm_fn = rms_norm_fn
        x = fused_add_norm_fn(
            self.drop_path(hidden_states),
            self.norm_f.weight,
            self.norm_f.bias,
            eps=self.norm_f.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )

        # Additional feature processing
        x_res = self.relu(self.norm(self.ln(x)))
        
        # PSFM feature fusion
        B, C, L = x.shape
        H = W = int(math.sqrt(L))
        x = x.reshape(B, C, H, W)
        x_res = x_res.reshape(B, C, H, W)
        out = self.PSFM([x, x_res])
        out = out.reshape(B, C, L)
        
        return out

    def forward(self, imgs):
        """Complete forward pass"""
        x = self.forward_model(imgs)
        return self.head(x[:, -1, :])


def nxns_mamba_classifier(**kwargs):
    """Create NXNSMamba classifier instance"""
    model = NXNSMamba(
        is_pretrain=False, 
        img_size=40, 
        stride_size=4, 
        embed_dim=256, 
        depth=4,
        **kwargs
    )
    return model


# ===========================
# Training and Validation Functions
# ===========================

def train_one_epoch(model, data_loader, criterion, optimizer, device, logger):
    """Train model for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(data_loader, desc='Training')

    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{running_loss / total:.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    epoch_loss = running_loss / len(data_loader)
    accuracy = 100. * correct / total
    return epoch_loss, accuracy


def print_evaluation_results(metrics, phase='Validation', logger=None):
    """Print evaluation results"""
    logger.info(f"\n{phase} Results:")
    logger.info("-" * 50)

    # Overall metrics
    logger.info(f"Overall Metrics:")
    logger.info(f"Loss: {metrics['loss']:.4f}")
    logger.info(f"Accuracy: {metrics['overall_accuracy']:.2f}%")
    logger.info(f"Precision: {metrics['overall_precision']:.4f}")
    logger.info(f"Recall: {metrics['overall_recall']:.4f}")
    logger.info(f"F1-score: {metrics['overall_f1']:.4f}")

    # Per-class metrics
    logger.info("\nPer-class Metrics:")
    for class_name, class_metric in metrics['class_metrics'].items():
        logger.info(f"\nClass: {class_name} (Total samples: {class_metric['total_samples']})")
        logger.info(f"Accuracy: {class_metric['accuracy']:.2f}%")
        logger.info(f"Precision: {class_metric['precision']:.4f}")
        logger.info(f"Recall: {class_metric['recall']:.4f}")
        logger.info(f"F1-score: {class_metric['f1']:.4f}")

    # Confusion matrix
    logger.info("\nConfusion Matrix:")
    logger.info(metrics['confusion_matrix'])
    logger.info("-" * 50)


def validate(model, data_loader, criterion, device):
    """Validate model and compute metrics"""
    model.eval()
    running_loss = 0.0
    total = 0

    class_correct = {}
    class_total = {}
    all_labels = []
    all_preds = []

    class_names = data_loader.dataset.classes
    for i, class_name in enumerate(class_names):
        class_correct[i] = 0
        class_total[i] = 0

    with torch.no_grad():
        for imgs, labels in data_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)

            for label, pred in zip(labels, predicted):
                label_idx = label.item()
                class_total[label_idx] += 1
                if label_idx == pred.item():
                    class_correct[label_idx] += 1

            total += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    # Compute per-class metrics
    class_metrics = {}
    for i, class_name in enumerate(class_names):
        accuracy = 100 * class_correct[i] / max(class_total[i], 1)
        precision = precision_score(
            [1 if label == i else 0 for label in all_labels],
            [1 if pred == i else 0 for pred in all_preds],
            zero_division=0
        )
        recall = recall_score(
            [1 if label == i else 0 for label in all_labels],
            [1 if pred == i else 0 for pred in all_preds],
            zero_division=0
        )
        f1 = f1_score(
            [1 if label == i else 0 for label in all_labels],
            [1 if pred == i else 0 for pred in all_preds],
            zero_division=0
        )
        class_metrics[class_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'total_samples': class_total[i]
        }

    # Compute overall metrics
    overall_accuracy = 100. * sum(class_correct.values()) / total
    overall_precision = precision_score(all_labels, all_preds, average='macro')
    overall_recall = recall_score(all_labels, all_preds, average='macro')
    overall_f1 = f1_score(all_labels, all_preds, average='macro')

    conf_matrix = confusion_matrix(all_labels, all_preds)
    epoch_loss = running_loss / len(data_loader)

    return {
        'loss': epoch_loss,
        'overall_accuracy': overall_accuracy,
        'overall_precision': overall_precision,
        'overall_recall': overall_recall,
        'overall_f1': overall_f1,
        'class_metrics': class_metrics,
        'confusion_matrix': conf_matrix
    }


def test(model, data_loader, criterion, device):
    """Test model and return metrics"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in data_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')

    epoch_loss = running_loss / len(data_loader)
    accuracy = 100. * correct / total
    return epoch_loss, accuracy, precision, recall, f1


# ===========================
# Main Training Function
# ===========================


def main():
    """Main training function"""
    # Setup logging
    logger = setup_logging()
    logger.info("Starting training process...")

    # Data preparation
    transform = transforms.Compose([
        transforms.Resize((40, 40)),
        transforms.Grayscale(),
        transforms.ToTensor(),
    ])

    # Model configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    model = nxns_mamba_classifier(num_classes=3)
    model = model.to(device)

    # Dataset loading
    train_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/train/', transform=transform)
    val_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/valid/', transform=transform)
    test_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/test/', transform=transform)

    # Create balanced datasets
    ratios = [1, 3, 1]  # Attack:Normal:Suspicious ratio
    train_sampled = Undersampler(train_dataset, ratios)
    val_sampled = Undersampler(val_dataset, ratios)
    test_sampled = Undersampler(test_dataset, ratios)

    # Create data loaders with balanced datasets
    train_loader = DataLoader(train_sampled, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_sampled, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_sampled, batch_size=32, shuffle=False)

    # Calculate class weights
    train_targets = [label for _, label in train_dataset.samples]
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_targets),
        y=train_targets
    )
    class_weights = torch.FloatTensor(class_weights).to(device)
    logger.info(f"Class weights: {class_weights.cpu().numpy()}")

    # Training setup
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    initial_lr = 1e-4
    optimizer = Adam(model.parameters(), lr=initial_lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3, verbose=True, min_lr=1e-5)

    early_stopping_patience = 10
    no_improve_epochs = 0
    best_val_acc = 0

    # Training loop
    num_epochs = 30
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch [{epoch + 1}/{num_epochs}]")
        logger.info(f"Current learning rate: {optimizer.param_groups[0]['lr']:.2e}")
        logger.info("=" * 50)

        # Training phase
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, logger)
        logger.info(f"\nTraining - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")

        # Validation phase
        val_metrics = validate(model, val_loader, criterion, device)
        print_evaluation_results(val_metrics, 'Validation', logger)

        # Testing phase
        test_metrics = validate(model, test_loader, criterion, device)
        print_evaluation_results(test_metrics, 'Test', logger)

        # Update learning rate
        scheduler.step(val_metrics['overall_accuracy'])

        # Save best model and check early stopping
        if val_metrics['overall_accuracy'] > best_val_acc:
            best_val_acc = val_metrics['overall_accuracy']
            no_improve_epochs = 0

            checkpoint_path = 'best_model.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'class_weights': class_weights,
                'train_loss': train_loss,
                'val_metrics': val_metrics,
            }, checkpoint_path)
            logger.info(f"\nSaved new best model with validation accuracy: {best_val_acc:.2f}%")
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= early_stopping_patience:
            logger.info(f"\nEarly stopping triggered after {epoch + 1} epochs")
            break

    logger.info("\nTraining completed!")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")

    # Load best model and perform final test
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    final_test_metrics = validate(model, test_loader, criterion, device)
    logger.info("\nFinal Test Results with Best Model:")
    print_evaluation_results(final_test_metrics, 'Test', logger)


if __name__ == '__main__':
    main()