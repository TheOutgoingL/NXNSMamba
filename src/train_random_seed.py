import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils import compute_class_weight
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import Adam
import logging
from datetime import datetime
import math
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from collections import defaultdict

# 导入自定义模块（确保这些模块在工程中存在）
from models_mamba import create_block, RMSNorm, rms_norm_fn, StrideEmbed
from timm.models.layers import DropPath
from timm.models.layers import trunc_normal_
from PSFM import PSFM
from Undersampler import Undersampler
from ResidualBlock import ResidualBlock


# ---------------------------
# NXNSMamba 模型定义
# ---------------------------
class NXNSMamba(nn.Module):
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
        self.num_classes = num_classes
        self.d_model = self.num_features = self.embed_dim = embed_dim
        self.is_pretrain = is_pretrain

        self.conv1 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()

        # 添加残差块
        self.residual_block = ResidualBlock(channels=256)

        # Encoder部分
        self.patch_embed = StrideEmbed(img_size, img_size, stride_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        # 分类token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        num_cls_token = 1
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + num_cls_token, embed_dim))
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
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
        self.norm_f = RMSNorm(embed_dim, eps=1e-5)

        # 分类器部分
        if not is_pretrain:
            self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.norm_pix_loss = norm_pix_loss
        self.initialize_weights()

        self.ln = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.BatchNorm1d(401)
        # self.norm = nn.BatchNorm1d(embed_dim)

        self.PSFM = PSFM(Channel=401)

    def initialize_weights(self):
        trunc_normal_(self.pos_embed, std=.02)
        torch.nn.init.normal_(self.cls_token, std=.02)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_model(self, x):
        B, C, H, W = x.shape
        # 将输入数据嵌入到特征维度
        x = self.patch_embed(x.reshape(B, C, -1))
        x = x + self.pos_embed[:, :-1, :]

        # 拼接分类token
        cls_token = self.cls_token + self.pos_embed[:, -1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((x, cls_tokens), dim=1)
        # 添加局部特征提取器 ResNet+CNN
        x, residual = self.residual_block(x)
        hidden_states = x

        # 依次通过Mamba block
        for blk in self.blocks:
            hidden_states, residual = blk(hidden_states, residual)

        # 残差连接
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

        x_res = self.relu(self.norm(self.ln(x)))
        # 经过PSFM模块进行特征融合
        B, C, L = x.shape
        H = W = int(math.sqrt(L))
        x = x.reshape(B, C, H, W)
        x_res = x_res.reshape(B, C, H, W)
        out = self.PSFM([x, x_res])
        out = out.reshape(B, C, L)
        return out

    def forward(self, imgs):
        x = self.forward_model(imgs)
        return self.head(x[:, -1, :])


def nxns_mamba_classifier(**kwargs):
    model = NXNSMamba(
        is_pretrain=False, img_size=40, stride_size=4, embed_dim=256, depth=4,
        **kwargs)
    return model

class MetricsCalculator:
    """用于计算和存储各种评估指标的类"""

    @staticmethod
    def calculate_metrics(all_labels, all_preds, running_loss, data_loader, class_names):
        total = len(all_labels)
        # 计算整体指标
        overall_accuracy = 100. * sum(np.array(all_labels) == np.array(all_preds)) / total
        overall_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        overall_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        overall_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        conf_matrix = confusion_matrix(all_labels, all_preds)

        # 计算每个类别的指标
        class_metrics = {}
        for i, class_name in enumerate(class_names):
            class_metrics[class_name] = {
                'accuracy': 100 * sum((np.array(all_labels) == i) & (np.array(all_preds) == i)) / max(
                    sum(np.array(all_labels) == i), 1),
                'precision': precision_score([1 if label == i else 0 for label in all_labels],
                                             [1 if pred == i else 0 for pred in all_preds],
                                             zero_division=0),
                'recall': recall_score([1 if label == i else 0 for label in all_labels],
                                       [1 if pred == i else 0 for pred in all_preds],
                                       zero_division=0),
                'f1': f1_score([1 if label == i else 0 for label in all_labels],
                               [1 if pred == i else 0 for pred in all_preds],
                               zero_division=0),
                'total_samples': sum(np.array(all_labels) == i)
            }

        return {
            'loss': running_loss / len(data_loader),
            'overall_accuracy': overall_accuracy,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'class_metrics': class_metrics,
            'confusion_matrix': conf_matrix
        }


class ExperimentLogger:
    """实验日志记录类"""

    @staticmethod
    def setup(seed, log_dir="experiment_logs"):
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f"seed_{seed}_{timestamp}.log")
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        return logging.getLogger(f"Seed_{seed}")

    @staticmethod
    def print_metrics(metrics, phase='Validation', logger=None):
        logger.info(f"\n{phase} Results:")
        logger.info("-" * 50)
        logger.info(f"Overall Metrics:")
        logger.info(f"Loss: {metrics['loss']:.4f}")
        logger.info(f"Accuracy: {metrics['overall_accuracy']:.2f}%")
        logger.info(f"Precision: {metrics['overall_precision']:.4f}")
        logger.info(f"Recall: {metrics['overall_recall']:.4f}")
        logger.info(f"F1-score: {metrics['overall_f1']:.4f}")

        logger.info("\nClass-wise Metrics:")
        for class_name, class_metric in metrics['class_metrics'].items():
            logger.info(f"\nClass: {class_name} (Total samples: {class_metric['total_samples']})")
            logger.info(f"Accuracy: {class_metric['accuracy']:.2f}%")
            logger.info(f"Precision: {class_metric['precision']:.4f}")
            logger.info(f"Recall: {class_metric['recall']:.4f}")
            logger.info(f"F1-score: {class_metric['f1']:.4f}")

        logger.info("\nConfusion Matrix:")
        logger.info(metrics['confusion_matrix'])
        logger.info("-" * 50)


class ModelTrainer:
    """模型训练类"""

    def __init__(self, model, criterion, optimizer, scheduler, device, logger):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.logger = logger

    def train_epoch(self, data_loader):
        self.model.train()
        running_loss = 0.0
        all_labels = []
        all_preds = []

        pbar = tqdm(data_loader, desc='Training')
        for imgs, labels in pbar:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            current_loss = running_loss / len(all_labels)
            current_acc = 100. * sum(np.array(all_labels) == np.array(all_preds)) / len(all_labels)
            pbar.set_postfix({'loss': f'{current_loss:.4f}', 'acc': f'{current_acc:.2f}%'})

        return MetricsCalculator.calculate_metrics(
            all_labels, all_preds, running_loss, data_loader, data_loader.dataset.classes
        )

    def validate(self, data_loader):
        self.model.eval()
        running_loss = 0.0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for imgs, labels in data_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())

        return MetricsCalculator.calculate_metrics(
            all_labels, all_preds, running_loss, data_loader, data_loader.dataset.classes
        )


class ExperimentRunner:
    """实验运行管理类"""

    def __init__(self, num_runs=5, seeds=None):
        # 使用固定的种子集合而不是随机生成
        self.seeds = seeds or [42, 123, 456, 789, 1024]
        self.results = defaultdict(list)

    def prepare_data(self, dataset):
        # 保持数据的时序性
        indices = list(range(len(dataset)))
        return torch.utils.data.Subset(dataset, indices)

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False

    def run_single_experiment(self, seed):
        logger = ExperimentLogger.setup(seed)
        self.set_seed(seed)

        # 设备配置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 数据预处理时保持时序
        transform = transforms.Compose([
            transforms.Resize((40, 40)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # 添加标准化
        ])

        # 加载数据集
        train_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/train/', transform=transform)
        val_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/valid/', transform=transform)
        test_dataset = datasets.ImageFolder(root='/usr/local/bin/dataset_sampled/test/', transform=transform)

        # 应用欠采样
        train_sampled = Undersampler(train_dataset, ratios=[1, 3, 1])
        val_sampled = Undersampler(val_dataset, ratios=[1, 3, 1])
        test_sampled = Undersampler(test_dataset, ratios=[1, 3, 1])

        # 创建数据加载器
        # 使用顺序加载
        train_loader = DataLoader(
            train_sampled,
            batch_size=32,
            shuffle=False,
            drop_last=True  # 确保每个batch大小一致
        )
        val_loader = DataLoader(val_sampled, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_sampled, batch_size=32, shuffle=False)

        # 模型配置
        model = nxns_mamba_classifier(num_classes=3).to(device)

        # 计算类别权重
        train_targets = [label for _, label in train_dataset.samples]
        class_weights = compute_class_weight('balanced', classes=np.unique(train_targets), y=train_targets)
        class_weights = torch.FloatTensor(class_weights).to(device)

        # 训练配置
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = Adam(model.parameters(), lr=1e-6)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3, min_lr=1e-9)

        # 创建训练器
        trainer = ModelTrainer(model, criterion, optimizer, scheduler, device, logger)

        # 训练循环
        best_metrics = {}
        early_stopping_patience = 10
        no_improve = 0
        best_val_acc = 0

        for epoch in range(30):
            # 训练和验证
            train_metrics = trainer.train_epoch(train_loader)
            val_metrics = trainer.validate(val_loader)

            # 记录结果
            logger.info(f"\nEpoch {epoch + 1}:")
            logger.info(f"[Epoch {epoch + 1}] Training Metrics:")
            ExperimentLogger.print_metrics(train_metrics, 'Training', logger)
            logger.info(f"[Epoch {epoch + 1}] Validation Metrics:")
            ExperimentLogger.print_metrics(val_metrics, 'Validation', logger)

            # 学习率调整
            scheduler.step(val_metrics['overall_accuracy'])

            # 早停检查
            if val_metrics['overall_accuracy'] > best_val_acc:
                best_val_acc = val_metrics['overall_accuracy']
                best_metrics = trainer.validate(test_loader)
                no_improve = 0
                logger.info(f"[Epoch {epoch + 1}] New best validation accuracy: {best_val_acc:.4f}")
            else:
                no_improve += 1
                logger.info(f"[Epoch {epoch + 1}] No improvement in validation accuracy for {no_improve} epochs")

            if no_improve >= early_stopping_patience:
                logger.info(f"[Epoch {epoch + 1}] Early stopping triggered")
                break

        # 记录最终结果
        logger.info(f"[Final Results] Test Accuracy: {best_metrics['overall_accuracy']:.4f}")
        logger.info(f"[Final Results] Test F1: {best_metrics['overall_f1']:.4f}")
        logger.info(f"[Final Results] Test Precision: {best_metrics['overall_precision']:.4f}")
        logger.info(f"[Final Results] Test Recall: {best_metrics['overall_recall']:.4f}")

        self.results['test_acc'].append(best_metrics['overall_accuracy'])
        self.results['test_f1'].append(best_metrics['overall_f1'])
        self.results['test_precision'].append(best_metrics['overall_precision'])
        self.results['test_recall'].append(best_metrics['overall_recall'])

        return best_metrics

    def run_all_experiments(self):
        i = 1
        for seed in self.seeds:
            print(f"\n=== Starting Experiment {i}- Seed {seed} ===")
            self.run_single_experiment(seed)
            i = i + 1
        self.calculate_statistics()

    def calculate_statistics(self):
        print("\n=== Experiment Statistics ===")
        for metric, values in self.results.items():
            mean = np.mean(values)
            std = np.std(values)
            print(f"{metric}: {mean:.4f} ± {std:.4f}")


if __name__ == "__main__":
    # 运行实验
    experiment = ExperimentRunner(num_runs=5)
    experiment.run_all_experiments()