"""排序评估指标模块

提供精排模型训练和评估常用的指标计算，包括：
- AUC (Area Under ROC Curve)：衡量排序能力的核心指标
- LogLoss (对数损失/交叉熵损失)：衡量概率预测的准确性

支持批量累积计算，适用于训练过程中按epoch计算整体指标。

指标说明：
1. AUC：ROC曲线下面积，取值范围[0,1]，随机猜测为0.5，完美排序为1.0
   - AUC > 0.7：较好
   - AUC > 0.8：优秀
   - AUC > 0.9：非常优秀
   - 计算方式：基于sklearn的roc_auc_score

2. LogLoss：对数损失，衡量预测概率与真实标签的偏差
   - 公式：-1/N * Σ [y*log(p) + (1-y)*log(1-p)]
   - LogLoss越小越好，最小值为0
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    from sklearn.metrics import roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    roc_auc_score = None

from ..utils import get_logger

logger = get_logger(__name__)


class AUCScore:
    """AUC指标累积计算器

    支持分batch累积预测分数和标签，最后计算整体AUC。
    适用于训练过程中收集整个epoch的预测结果后计算AUC。
    """

    def __init__(self) -> None:
        """初始化AUC计算器"""
        self._predictions: List[np.ndarray] = []
        self._labels: List[np.ndarray] = []

    def reset(self) -> None:
        """重置累积状态"""
        self._predictions = []
        self._labels = []

    def update(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> None:
        """累积一个batch的预测结果和标签

        Args:
            predictions: 预测概率（sigmoid后的结果），形状(batch_size,)或(batch_size, 1)
            labels: 真实标签(0/1)，形状同predictions
        """
        preds = np.asarray(predictions).reshape(-1)
        labs = np.asarray(labels).reshape(-1)

        assert len(preds) == len(labs), f"预测长度{len(preds)}与标签长度{len(labs)}不匹配"

        self._predictions.append(preds.astype(np.float64))
        self._labels.append(labs.astype(np.float64))

    def compute(self) -> float:
        """计算累积的AUC分数

        Returns:
            AUC分数，取值范围[0,1]。
            如果没有足够样本或只有一个类别，返回0.5。
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("sklearn未安装，无法计算AUC")
            return 0.5

        if len(self._predictions) == 0:
            return 0.5

        all_preds = np.concatenate(self._predictions)
        all_labels = np.concatenate(self._labels)

        unique_labels = np.unique(all_labels)
        if len(unique_labels) < 2:
            return 0.5

        try:
            auc = roc_auc_score(all_labels, all_preds)
            return float(auc)
        except ValueError as e:
            logger.warning(f"AUC计算失败: {e}")
            return 0.5


class LogLoss:
    """LogLoss（对数损失）累积计算器

    支持分batch累积计算整体对数损失，使用数值稳定的计算方式。
    对数损失公式：
    L = -1/N * Σ [y_i * log(p_i) + (1-y_i) * log(1-p_i)]
    """

    def __init__(self, eps: float = 1e-15) -> None:
        """初始化LogLoss计算器

        Args:
            eps: 数值稳定性参数，防止log(0)，默认为1e-15
        """
        self.eps = eps
        self._total_loss: float = 0.0
        self._total_samples: int = 0

    def reset(self) -> None:
        """重置累积状态"""
        self._total_loss = 0.0
        self._total_samples = 0

    def update(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> None:
        """累积一个batch的预测结果和标签

        Args:
            predictions: 预测概率（sigmoid后的结果），形状(batch_size,)或(batch_size, 1)
            labels: 真实标签(0/1)，形状同predictions
        """
        preds = np.asarray(predictions).reshape(-1).astype(np.float64)
        labs = np.asarray(labels).reshape(-1).astype(np.float64)

        assert len(preds) == len(labs), f"预测长度{len(preds)}与标签长度{len(labs)}不匹配"

        preds = np.clip(preds, self.eps, 1 - self.eps)

        batch_loss = -np.mean(labs * np.log(preds) + (1 - labs) * np.log(1 - preds))
        self._total_loss += batch_loss * len(preds)
        self._total_samples += len(preds)

    def compute(self) -> float:
        """计算累积的LogLoss

        Returns:
            平均对数损失，值越小越好。
            如果没有样本，返回0.0。
        """
        if self._total_samples == 0:
            return 0.0
        return self._total_loss / self._total_samples


class MultiTaskMetrics:
    """多任务评估指标管理器

    为每个任务（click、add_to_cart、purchase）分别维护AUC和LogLoss计算器，
    方便训练和验证时统一计算所有任务的指标。
    """

    TASKS = ['click', 'add_to_cart', 'purchase']

    def __init__(self) -> None:
        """初始化多任务指标管理器"""
        self.auc_metrics: Dict[str, AUCScore] = {task: AUCScore() for task in self.TASKS}
        self.logloss_metrics: Dict[str, LogLoss] = {task: LogLoss() for task in self.TASKS}

    def reset(self) -> None:
        """重置所有任务的累积状态"""
        for task in self.TASKS:
            self.auc_metrics[task].reset()
            self.logloss_metrics[task].reset()

    def update(
        self,
        predictions: Dict[str, np.ndarray],
        labels: Dict[str, np.ndarray]
    ) -> None:
        """更新一个batch的预测结果和标签

        Args:
            predictions: 各任务预测概率字典，值为sigmoid后的概率
            labels: 各任务真实标签字典，值为0/1
        """
        for task in self.TASKS:
            if task in predictions and task in labels:
                self.auc_metrics[task].update(predictions[task], labels[task])
                self.logloss_metrics[task].update(predictions[task], labels[task])

    def compute(self) -> Dict[str, Dict[str, float]]:
        """计算所有任务的指标

        Returns:
            嵌套字典，格式为：
            {
                'click': {'auc': 0.85, 'logloss': 0.32},
                'add_to_cart': {'auc': 0.78, 'logloss': 0.15},
                'purchase': {'auc': 0.72, 'logloss': 0.08}
            }
        """
        results = {}
        for task in self.TASKS:
            results[task] = {
                'auc': self.auc_metrics[task].compute(),
                'logloss': self.logloss_metrics[task].compute()
            }
        return results

    def compute_flat(self) -> Dict[str, float]:
        """计算所有任务的指标，返回扁平字典

        Returns:
            扁平字典，key为'{task}_{metric}'格式，如'click_auc', 'click_logloss'等
        """
        results = self.compute()
        flat_results = {}
        for task, metrics in results.items():
            for metric_name, value in metrics.items():
                flat_results[f'{task}_{metric_name}'] = value
        return flat_results
