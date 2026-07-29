"""DeepFM精排预测器模块

提供训练好模型的预测功能，支持：
- 单样本和批量预测
- 召回候选集打分排序
- 多任务概率融合排序
- CPU/GPU自适应
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from ..utils import get_device, get_logger
from .deepfm import DeepFM

logger = get_logger(__name__)


class RankerPredictor:
    """DeepFM精排预测器

    加载训练好的DeepFM模型，提供在线/离线预测和排序功能。

    排序分数融合策略：
    - click: 点击概率（主要排序信号）
    - add_to_cart: 加购概率（高价值行为信号）
    - purchase: 购买概率（最终转化信号）
    可通过配置权重融合多个任务的概率作为最终排序分数。
    """

    TASKS = ['click', 'add_to_cart', 'purchase']

    def __init__(
        self,
        model: DeepFM,
        device: Optional[torch.device] = None,
        task_weights: Optional[Dict[str, float]] = None
    ) -> None:
        """初始化预测器

        Args:
            model: 训练好的DeepFM模型
            device: 计算设备，None则自动检测
            task_weights: 排序融合时各任务的权重，默认为{'click': 1.0, 'add_to_cart': 0.3, 'purchase': 0.5}
        """
        self.model = model
        if device is None:
            self.device = get_device(verbose=False)
        else:
            self.device = device

        self.model = self.model.to(self.device)
        self.model.eval()

        if task_weights is None:
            self.task_weights = {
                'click': 1.0,
                'add_to_cart': 0.3,
                'purchase': 0.5
            }
        else:
            self.task_weights = task_weights

        logger.info(f"RankerPredictor初始化完成，设备: {self.device}")
        logger.info(f"  任务权重: {self.task_weights}")

    @torch.no_grad()
    def predict(
        self,
        dense_features: Union[np.ndarray, torch.Tensor],
        sparse_features: Union[np.ndarray, torch.Tensor],
        return_numpy: bool = True
    ) -> Dict[str, Union[np.ndarray, torch.Tensor]]:
        """批量预测各任务概率

        Args:
            dense_features: 稠密特征，形状(batch_size, num_dense)，numpy array或torch tensor
            sparse_features: 稀疏特征ID，形状(batch_size, num_sparse)，numpy array或torch tensor
            return_numpy: 是否返回numpy数组，False则返回torch tensor

        Returns:
            各任务概率字典，形状(batch_size,)
            {
                'click': 点击概率,
                'add_to_cart': 加购概率,
                'purchase': 购买概率
            }
        """
        if isinstance(dense_features, np.ndarray):
            dense_tensor = torch.tensor(dense_features, dtype=torch.float32, device=self.device)
        else:
            dense_tensor = dense_features.to(self.device).float()

        if isinstance(sparse_features, np.ndarray):
            sparse_tensor = torch.tensor(sparse_features, dtype=torch.long, device=self.device)
        else:
            sparse_tensor = sparse_features.to(self.device).long()

        if dense_tensor.dim() == 1:
            dense_tensor = dense_tensor.unsqueeze(0)
        if sparse_tensor.dim() == 1:
            sparse_tensor = sparse_tensor.unsqueeze(0)

        probs = self.model.predict_proba(dense_tensor, sparse_tensor)

        if return_numpy:
            return {task: prob.squeeze(-1).cpu().numpy() for task, prob in probs.items()}
        else:
            return {task: prob.squeeze(-1) for task, prob in probs.items()}

    @torch.no_grad()
    def predict_single(
        self,
        dense_features: Union[np.ndarray, torch.Tensor],
        sparse_features: Union[np.ndarray, torch.Tensor]
    ) -> Dict[str, float]:
        """预测单个样本的概率

        Args:
            dense_features: 稠密特征，形状(num_dense,)
            sparse_features: 稀疏特征ID，形状(num_sparse,)

        Returns:
            各任务概率字典，值为float
        """
        if isinstance(dense_features, np.ndarray):
            dense_features = dense_features.reshape(1, -1)
        else:
            dense_features = dense_features.unsqueeze(0)

        if isinstance(sparse_features, np.ndarray):
            sparse_features = sparse_features.reshape(1, -1)
        else:
            sparse_features = sparse_features.unsqueeze(0)

        probs = self.predict(dense_features, sparse_features, return_numpy=True)
        return {task: float(prob[0]) for task, prob in probs.items()}

    def _compute_rank_score(self, probs: Dict[str, np.ndarray]) -> np.ndarray:
        """计算融合排序分数

        将多个任务的概率按权重加权融合为最终排序分数。

        Args:
            probs: 各任务概率数组

        Returns:
            融合后的排序分数数组
        """
        score = np.zeros_like(probs['click'], dtype=np.float64)
        for task, weight in self.task_weights.items():
            if task in probs:
                score += weight * probs[task]
        return score

    @torch.no_grad()
    def rank(
        self,
        recall_items: List[Any],
        feature_fn: Optional[Callable[[Any], Tuple[np.ndarray, np.ndarray]]] = None,
        batch_size: int = 256,
        top_n: Optional[int] = None
    ) -> List[Tuple[Any, Dict[str, float], float]]:
        """对召回候选集进行打分排序

        Args:
            recall_items: 召回的物品列表，可以是item_id列表或物品对象列表
            feature_fn: 特征构建函数，输入单个item，输出(dense_features, sparse_features)
                        如果为None，则使用默认的特征构造（假设recall_items是(dense, sparse)元组列表）
            batch_size: 批量预测的batch大小
            top_n: 返回Top N结果，None则返回全部排序结果

        Returns:
            排序后的列表，每个元素为(item_id, scores_dict, rank_score)，按rank_score降序排列：
            - item_id: 物品ID/对象
            - scores_dict: 各任务概率字典 {'click': p1, 'add_to_cart': p2, 'purchase': p3}
            - rank_score: 融合后的排序分数
        """
        if not recall_items:
            return []

        all_dense = []
        all_sparse = []

        for item in recall_items:
            if feature_fn is not None:
                dense, sparse = feature_fn(item)
            else:
                if isinstance(item, tuple) and len(item) == 3:
                    _, dense, sparse = item
                elif isinstance(item, tuple) and len(item) == 2:
                    dense, sparse = item
                else:
                    raise ValueError("feature_fn为None时，recall_items应为(item_id, dense, sparse)或(dense, sparse)格式")
            all_dense.append(dense)
            all_sparse.append(sparse)

        dense_arr = np.stack(all_dense, axis=0).astype(np.float32)
        sparse_arr = np.stack(all_sparse, axis=0).astype(np.int64)

        num_items = len(recall_items)
        all_probs = {task: [] for task in self.TASKS}

        for start in range(0, num_items, batch_size):
            end = min(start + batch_size, num_items)
            batch_dense = dense_arr[start:end]
            batch_sparse = sparse_arr[start:end]

            batch_probs = self.predict(batch_dense, batch_sparse, return_numpy=True)
            for task in self.TASKS:
                all_probs[task].append(batch_probs[task])

        for task in self.TASKS:
            all_probs[task] = np.concatenate(all_probs[task], axis=0)

        rank_scores = self._compute_rank_score(all_probs)

        item_scores = []
        for i, item in enumerate(recall_items):
            if isinstance(item, tuple) and len(item) >= 1:
                item_id = item[0] if feature_fn is not None or len(item) > 2 else i
            else:
                item_id = item

            scores_dict = {task: float(all_probs[task][i]) for task in self.TASKS}
            item_scores.append((item_id, scores_dict, float(rank_scores[i])))

        item_scores.sort(key=lambda x: x[2], reverse=True)

        if top_n is not None:
            item_scores = item_scores[:top_n]

        return item_scores

    def set_task_weights(self, task_weights: Dict[str, float]) -> None:
        """设置排序融合的任务权重

        Args:
            task_weights: 任务权重字典，如{'click': 1.0, 'purchase': 1.0}
        """
        self.task_weights.update(task_weights)
        logger.info(f"排序任务权重已更新: {self.task_weights}")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        model: DeepFM,
        device: Optional[torch.device] = None,
        task_weights: Optional[Dict[str, float]] = None,
        load_optimizer: bool = False
    ) -> 'RankerPredictor':
        """从checkpoint创建预测器

        Args:
            checkpoint_path: checkpoint文件路径
            model: 未初始化/已初始化的DeepFM模型（需要和checkpoint结构一致）
            device: 计算设备
            task_weights: 排序任务权重
            load_optimizer: 是否加载优化器状态（预测时通常不需要）

        Returns:
            初始化好的RankerPredictor
        """
        checkpoint_path = Path(checkpoint_path)
        if device is None:
            device = get_device(verbose=False)

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        logger.info(f"从checkpoint加载模型: {checkpoint_path}")
        logger.info(f"  checkpoint epoch: {checkpoint.get('epoch', 0)}")
        logger.info(f"  best click_auc: {checkpoint.get('best_val_auc', 0):.4f}")

        return cls(model=model, device=device, task_weights=task_weights)
