"""DeepFM精排模型训练器模块

提供完整的模型训练、验证、早停、checkpoint保存加载等功能，支持：
- 单epoch训练和验证
- 完整训练循环带早停
- 学习率调度（ReduceLROnPlateau等）
- tqdm进度条展示
- 最佳模型保存和checkpoint管理
- 增量训练（加载已有模型继续训练）
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..utils import get_device, get_logger, set_seed
from .deepfm import DeepFM
from .loss import MultiTaskLoss
from .metrics import MultiTaskMetrics

logger = get_logger(__name__)


class RankerTrainer:
    """DeepFM精排模型训练器

    封装模型训练、验证、评估、保存、加载等功能，提供简洁的训练接口。
    支持CPU/GPU自适应，自动处理设备迁移。
    """

    TASKS = ['click', 'add_to_cart', 'purchase']

    def __init__(
        self,
        model: DeepFM,
        optimizer: torch.optim.Optimizer,
        loss_fn: MultiTaskLoss,
        device: Optional[torch.device] = None,
        config: Optional[Dict[str, Any]] = None,
        scheduler: Optional[Any] = None,
        grad_clip: float = 5.0
    ) -> None:
        """初始化训练器

        Args:
            model: DeepFM模型
            optimizer: 优化器
            loss_fn: 多任务损失函数
            device: 计算设备，None则自动检测
            config: 训练配置字典
            scheduler: 学习率调度器（可选）
            grad_clip: 梯度裁剪阈值，0表示不裁剪
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config or {}
        self.scheduler = scheduler
        self.grad_clip = grad_clip

        if device is None:
            self.device = get_device(verbose=False)
        else:
            self.device = device

        self.model = self.model.to(self.device)

        self.best_val_auc = 0.0
        self.best_epoch = 0
        self.best_model_state = None
        self.patience_counter = 0
        self.history: Dict[str, list] = {
            'train_loss': [],
            'val_loss': [],
            'train_click_auc': [],
            'val_click_auc': []
        }

        logger.info(f"RankerTrainer初始化完成，设备: {self.device}")

    def _prepare_batch(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """准备batch数据，处理单标签兼容

        将DataLoader返回的batch转换为模型需要的格式，自动处理单标签兼容。

        Args:
            batch: DataLoader返回的batch字典

        Returns:
            (dense_features, sparse_features, labels)三元组
        """
        dense = batch['dense'].to(self.device)
        sparse = batch['sparse'].to(self.device)

        if 'labels' in batch and isinstance(batch['labels'], dict):
            labels = {}
            for task in self.TASKS:
                if task in batch['labels']:
                    labels[task] = batch['labels'][task].to(self.device)
                else:
                    labels[task] = torch.zeros(dense.size(0), device=self.device)
        elif 'label' in batch:
            label = batch['label'].to(self.device)
            labels = {
                'click': label,
                'add_to_cart': label,
                'purchase': label
            }
        else:
            labels = {task: torch.zeros(dense.size(0), device=self.device) for task in self.TASKS}

        return dense, sparse, labels

    def train_epoch(self, train_loader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        """训练一个epoch

        Args:
            train_loader: 训练数据DataLoader
            epoch: 当前epoch编号

        Returns:
            训练指标字典，包含loss和各任务auc/logloss
        """
        self.model.train()
        metrics = MultiTaskMetrics()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)

        for batch in pbar:
            dense, sparse, labels = self._prepare_batch(batch)

            self.optimizer.zero_grad()

            logits = self.model(dense, sparse)
            loss_dict = self.loss_fn(logits, labels)
            loss = loss_dict['loss']

            loss.backward()

            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            with torch.no_grad():
                probs = {task: torch.sigmoid(logit).cpu().numpy() for task, logit in logits.items()}
                labels_np = {task: lab.cpu().numpy() for task, lab in labels.items()}
                metrics.update(probs, labels_np)

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}'
            })

        avg_loss = total_loss / max(num_batches, 1)
        metric_results = metrics.compute_flat()
        metric_results['loss'] = avg_loss

        return metric_results

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        """验证模型

        Args:
            val_loader: 验证数据DataLoader
            epoch: 当前epoch编号

        Returns:
            验证指标字典
        """
        self.model.eval()
        metrics = MultiTaskMetrics()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", leave=False)

        for batch in pbar:
            dense, sparse, labels = self._prepare_batch(batch)

            logits = self.model(dense, sparse)
            loss_dict = self.loss_fn(logits, labels)
            loss = loss_dict['loss']

            probs = {task: torch.sigmoid(logit).cpu().numpy() for task, logit in logits.items()}
            labels_np = {task: lab.cpu().numpy() for task, lab in labels.items()}
            metrics.update(probs, labels_np)

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}'
            })

        avg_loss = total_loss / max(num_batches, 1)
        metric_results = metrics.compute_flat()
        metric_results['loss'] = avg_loss

        return metric_results

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
        early_stop_patience: int = 5,
        save_dir: Optional[Union[str, Path]] = None,
        model_name: str = 'deepfm'
    ) -> Dict[str, list]:
        """完整训练循环

        Args:
            train_loader: 训练数据DataLoader
            val_loader: 验证数据DataLoader（可选，为None则不验证和早停）
            epochs: 最大训练轮数
            early_stop_patience: 早停耐心值，验证集AUC不提升的轮数，0表示禁用早停
            save_dir: 模型保存目录，None则不保存
            model_name: 模型名称前缀

        Returns:
            训练历史字典
        """
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 60)
        logger.info(f"开始训练: epochs={epochs}, early_stop_patience={early_stop_patience}")
        logger.info("=" * 60)

        self.best_val_auc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {'train_loss': [], 'val_loss': []}

        for epoch in range(epochs):
            train_metrics = self.train_epoch(train_loader, epoch)

            self.history['train_loss'].append(train_metrics['loss'])
            for k, v in train_metrics.items():
                if k != 'loss':
                    if f'train_{k}' not in self.history:
                        self.history[f'train_{k}'] = []
                    self.history[f'train_{k}'].append(v)

            if val_loader is not None:
                val_metrics = self.evaluate(val_loader, epoch)

                self.history['val_loss'].append(val_metrics['loss'])
                for k, v in val_metrics.items():
                    if k != 'loss':
                        if f'val_{k}' not in self.history:
                            self.history[f'val_{k}'] = []
                        self.history[f'val_{k}'].append(v)

                val_auc = val_metrics.get('click_auc', 0.5)

                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_auc)
                    else:
                        self.scheduler.step()

                if val_auc > self.best_val_auc:
                    self.best_val_auc = val_auc
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    self.best_model_state = copy.deepcopy(self.model.state_dict())

                    if save_dir is not None:
                        best_path = save_dir / f'{model_name}_best.pth'
                        self.save_checkpoint(best_path, epoch, val_metrics)
                        logger.info(f"  -> 新的最佳模型已保存: click_auc={val_auc:.4f}")
                else:
                    self.patience_counter += 1

                log_str = f"Epoch {epoch+1}/{epochs}"
                log_str += f" | train_loss={train_metrics['loss']:.4f}"
                log_str += f" | val_loss={val_metrics['loss']:.4f}"
                log_str += f" | click_auc={val_metrics.get('click_auc', 0):.4f}"
                if 'add_to_cart_auc' in val_metrics:
                    log_str += f" | add_auc={val_metrics['add_to_cart_auc']:.4f}"
                if 'purchase_auc' in val_metrics:
                    log_str += f" | pur_auc={val_metrics['purchase_auc']:.4f}"
                log_str += f" | best={self.best_val_auc:.4f}@ep{self.best_epoch+1}"
                logger.info(log_str)

                if early_stop_patience > 0 and self.patience_counter >= early_stop_patience:
                    logger.info(f"早停触发，连续{early_stop_patience}轮验证集AUC未提升")
                    break
            else:
                log_str = f"Epoch {epoch+1}/{epochs}"
                log_str += f" | train_loss={train_metrics['loss']:.4f}"
                logger.info(log_str)

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"已恢复最佳模型权重（epoch {self.best_epoch+1}, click_auc={self.best_val_auc:.4f}）")

        logger.info("=" * 60)
        logger.info(f"训练完成！最佳epoch: {self.best_epoch+1}, 最佳click_auc: {self.best_val_auc:.4f}")
        logger.info("=" * 60)

        return self.history

    def save_checkpoint(
        self,
        path: Union[str, Path],
        epoch: int = 0,
        metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """保存模型checkpoint

        Args:
            path: 保存路径
            epoch: 当前epoch
            metrics: 当前指标字典
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_auc': self.best_val_auc,
            'best_epoch': self.best_epoch,
            'metrics': metrics or {}
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, path)
        logger.debug(f"Checkpoint已保存到 {path}")

    def load_checkpoint(
        self,
        path: Union[str, Path],
        load_optimizer: bool = True,
        load_scheduler: bool = True
    ) -> Dict[str, Any]:
        """加载模型checkpoint

        Args:
            path: checkpoint路径
            load_optimizer: 是否加载优化器状态
            load_scheduler: 是否加载学习率调度器状态

        Returns:
            checkpoint中的元信息字典（epoch, metrics等）
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint文件不存在: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if load_scheduler and self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_auc = checkpoint.get('best_val_auc', 0.0)
        self.best_epoch = checkpoint.get('best_epoch', 0)

        logger.info(f"Checkpoint已从 {path} 加载 (epoch {checkpoint.get('epoch', 0)})")

        return {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'best_val_auc': self.best_val_auc,
            'best_epoch': self.best_epoch
        }

    def incremental_train(
        self,
        new_train_loader: DataLoader,
        new_val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        lr: Optional[float] = None,
        early_stop_patience: int = 3,
        save_dir: Optional[Union[str, Path]] = None,
        model_name: str = 'deepfm_incremental'
    ) -> Dict[str, list]:
        """增量训练接口

        在已有模型基础上，使用新数据继续训练。
        可以选择使用较小的学习率以避免破坏已学习的模式。

        Args:
            new_train_loader: 新训练数据DataLoader
            new_val_loader: 新验证数据DataLoader
            epochs: 增量训练轮数
            lr: 增量训练学习率，None则使用当前优化器学习率
            early_stop_patience: 早停耐心值
            save_dir: 模型保存目录
            model_name: 模型名称前缀

        Returns:
            训练历史
        """
        if lr is not None:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            logger.info(f"增量训练使用学习率: {lr}")

        logger.info("开始增量训练...")
        return self.train(
            train_loader=new_train_loader,
            val_loader=new_val_loader,
            epochs=epochs,
            early_stop_patience=early_stop_patience,
            save_dir=save_dir,
            model_name=model_name
        )

    @classmethod
    def from_config(
        cls,
        model: DeepFM,
        config: 'Config'
    ) -> 'RankerTrainer':
        """从配置对象创建训练器

        Args:
            model: DeepFM模型
            config: 配置对象

        Returns:
            初始化好的RankerTrainer
        """
        training_cfg = config.get('training', {})
        optimizer_cfg = config.get('optimizer', {})

        lr = training_cfg.get('lr', 1e-3)
        weight_decay = training_cfg.get('weight_decay', 1e-5)

        opt_type = optimizer_cfg.get('type', 'adamw').lower()
        if opt_type == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif opt_type == 'adamw':
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif opt_type == 'sgd':
            momentum = optimizer_cfg.get('momentum', 0.9)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        loss_fn = MultiTaskLoss.from_config(config)

        scheduler = None
        sched_type = training_cfg.get('scheduler', 'none').lower()
        if sched_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=2, verbose=True
            )
        elif sched_type == 'cosine':
            epochs = training_cfg.get('epochs', 30)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        device_str = training_cfg.get('device', 'auto')
        if device_str == 'auto':
            device = get_device(verbose=False)
        else:
            from ..utils import get_device_from_config
            device = get_device_from_config(device_str, verbose=False)

        grad_clip = training_cfg.get('grad_clip', 5.0)

        return cls(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            config=config,
            scheduler=scheduler,
            grad_clip=grad_clip
        )
