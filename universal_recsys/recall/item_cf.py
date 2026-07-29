"""ItemCF物品协同过滤召回模块

基于物品的协同过滤（Item-based Collaborative Filtering）是业界应用最广泛的
协同过滤算法之一，由亚马逊最早提出并应用于电商推荐。其核心思想是：
跟用户之前喜欢的物品相似的物品，用户也可能喜欢。

算法原理：
1. 构建物品共现矩阵：统计同时交互过两个物品的用户数
2. 计算物品相似度：基于共现矩阵计算物品之间的相似度
3. 评分预测：基于用户历史交互物品，推荐相似的物品

数学公式（带惩罚项的ItemCF）：
1. 物品相似度（余弦相似度+热门物品惩罚）：
   sim(i, j) = \\frac{|N(i) \\cap N(j)|}{\\sqrt{|N(i)| \\cdot |N(j)|}}
   其中N(i)是交互过物品i的用户集合

2. 惩罚项改进（ItemCF-IUF，Inverse User Frequency）：
   sim(i, j) = \\frac{\\sum_{u \\in N(i) \\cap N(j)} \\frac{1}{\\log(1 + |N(u)|)}}{\\sqrt{|N(i)| \\cdot |N(j)|}}
   对活跃用户进行惩罚，避免过于活跃的用户主导相似度计算

3. 评分预测：
   \\hat{r}_{u,i} = \\sum_{j \\in H(u)} sim(i, j) \\cdot r_{u,j}
   其中H(u)是用户u历史交互过的物品集合

优点：
- 物品相似度相对稳定，适合离线预计算
- 可解释性强（"因为你喜欢A，所以推荐类似的B"）
- 适用于物品数远小于用户数的场景（大多数推荐场景）

缺点：
- 热门物品容易与大量物品相似，需要惩罚
- 新物品冷启动问题
- 无法挖掘用户潜在兴趣（基于历史行为）
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_recall import BaseRecall

logger = get_logger(__name__)


class ItemCF(BaseRecall):
    """物品协同过滤召回模型（ItemCF）

    通过预计算物品相似度矩阵，根据用户历史行为快速召回相似物品。

    Attributes:
        n_similar_items (int): 每个物品保留的相似物品数量K
        use_penalty (bool): 是否使用惩罚项（ItemCF-IUF）
        interaction_matrix (np.ndarray): 用户-物品交互矩阵，形状(n_users, n_items)
        item_similarity (np.ndarray): 物品相似度矩阵，形状(n_items, n_items)
        item_popularity (np.ndarray): 物品流行度（交互用户数），形状(n_items,)
        user_interacted_items (Dict[int, Set[int]]): 用户已交互物品集合
        user_interacted_scores (Dict[int, Dict[int, float]]): 用户交互物品的得分
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化ItemCF模型

        Args:
            config: 配置参数字典，可包含：
                - n_similar_items: 相似物品数量，默认50
                - min_common_users: 最小共同交互用户数，默认2
                - use_penalty: 是否使用IUF惩罚，默认True
                - action_cols: 行为列名列表，默认['click']
                - action_weights: 行为权重字典
        """
        default_config = {
            'n_similar_items': 50,
            'min_common_users': 1,
            'use_penalty': True,
            'action_cols': ['click'],
            'action_weights': {'click': 1.0, 'add_to_cart': 2.0, 'purchase': 3.0}
        }
        if config is not None:
            default_config.update(config)
        super().__init__(default_config)

        self.interaction_matrix: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.item_popularity: Optional[np.ndarray] = None
        self.user_interacted_items: Dict[int, Set[int]] = {}
        self.user_interacted_scores: Dict[int, Dict[int, float]] = {}

        logger.info("ItemCF模型初始化完成")

    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None
    ) -> 'ItemCF':
        """训练ItemCF模型

        训练流程：
        1. 构建ID映射和交互矩阵
        2. 计算物品流行度
        3. 计算物品共现矩阵和相似度矩阵
        4. 对每个物品保留TopK个相似物品

        Args:
            user_item_df: 用户行为数据
            items_df: 物品元数据
            config: 可选配置参数

        Returns:
            self: 返回自身
        """
        if config is not None:
            self.config.update(config)

        logger.info("开始训练ItemCF模型...")

        self._build_id_mappings(user_item_df, items_df)

        self.interaction_matrix = self._build_interaction_matrix(
            user_item_df,
            action_cols=self.config['action_cols'],
            action_weights=self.config['action_weights']
        )

        self._build_user_interacted_data()

        self._compute_item_similarity()

        self.is_fitted = True
        logger.info("ItemCF模型训练完成")
        return self

    def _build_user_interacted_data(self) -> None:
        """构建用户交互物品集合和得分数组

        记录每个用户交互过哪些物品以及对应的行为得分，
        用于推荐时快速计算用户对候选物品的预测得分。
        """
        self.user_interacted_items = {}
        self.user_interacted_scores = {}
        self.item_popularity = np.zeros(self.n_items, dtype=np.float32)

        binary_interactions = (self.interaction_matrix > 0).astype(np.float32)
        self.item_popularity = binary_interactions.sum(axis=0)

        for u_idx in range(self.n_users):
            interacted_indices = np.where(self.interaction_matrix[u_idx] > 0)[0]
            self.user_interacted_items[u_idx] = set(interacted_indices.tolist())
            self.user_interacted_scores[u_idx] = {
                i_idx: float(self.interaction_matrix[u_idx, i_idx])
                for i_idx in interacted_indices
            }

    def _compute_item_similarity(self) -> None:
        """计算物品相似度矩阵

        使用共现矩阵计算物品之间的相似度，步骤：
        1. 构建0-1二值交互矩阵（不考虑行为强度，只考虑是否交互）
        2. 计算物品共现矩阵 C = A^T @ A，C[i,j]表示同时交互i和j的用户数
        3. 如果使用惩罚项，对每个用户的贡献按1/log(1+用户交互数)衰减
        4. 计算余弦相似度 = C / sqrt(|N(i)| * |N(j)|)
        5. 对每个物品保留TopK个最相似的物品
        """
        logger.info("计算物品相似度矩阵...")

        binary_interactions = (self.interaction_matrix > 0).astype(np.float32)

        if self.config['use_penalty']:
            user_activity = binary_interactions.sum(axis=1)
            log_activity = np.log(1 + user_activity)
            log_activity[log_activity < 1e-8] = 1e-8
            user_weights = 1.0 / log_activity
            user_weights = user_weights.reshape(-1, 1)
            weighted_interactions = binary_interactions * user_weights
        else:
            weighted_interactions = binary_interactions

        cooccurrence = weighted_interactions.T @ binary_interactions

        pop_sqrt = np.sqrt(self.item_popularity)
        pop_sqrt[pop_sqrt == 0] = 1e-8
        norm_outer = np.outer(pop_sqrt, pop_sqrt)
        similarity = cooccurrence / norm_outer

        np.fill_diagonal(similarity, 0)

        n_similar = min(self.config['n_similar_items'], self.n_items - 1)
        self.item_similarity = np.zeros_like(similarity)

        for i_idx in range(self.n_items):
            sim_scores = similarity[i_idx]
            if self.config['min_common_users'] > 0:
                sim_scores[cooccurrence[i_idx] < self.config['min_common_users']] = 0
            kth = min(n_similar - 1, len(sim_scores) - 1)
            if kth >= 0:
                top_k_indices = np.argpartition(-sim_scores, kth)[:n_similar]
                self.item_similarity[i_idx, top_k_indices] = sim_scores[top_k_indices]

        logger.info(f"物品相似度矩阵计算完成，每个物品保留Top{n_similar}个相似物品")

    def recall(
        self,
        user_id: Any,
        top_n: int = 100,
        **kwargs: Any
    ) -> List[Tuple[Any, float]]:
        """为指定用户召回TopN物品

        召回流程：
        1. 获取用户历史交互物品及得分
        2. 遍历历史物品，找到每个物品的相似物品
        3. 累加相似物品的加权得分（相似度 * 用户对历史物品的行为得分）
        4. 过滤已交互物品
        5. 返回TopN得分最高的物品

        Args:
            user_id: 用户ID
            top_n: 返回物品数量，默认100
            **kwargs: 可选参数：
                - filter_interacted: 是否过滤已交互物品，默认True

        Returns:
            List[Tuple[item_id, score]]: 召回结果列表
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit方法")

        if user_id not in self.user_id_map:
            logger.warning(f"用户{user_id}不在训练集中，返回空列表")
            return []

        u_idx = self.user_id_map[user_id]
        filter_interacted = kwargs.get('filter_interacted', True)

        interacted_items = self.user_interacted_items.get(u_idx, set())
        if not interacted_items:
            logger.debug(f"用户{user_id}没有历史交互")
            return []

        interacted_scores = self.user_interacted_scores.get(u_idx, {})

        candidate_scores = np.zeros(self.n_items, dtype=np.float32)

        for j_idx in interacted_items:
            r_uj = interacted_scores.get(j_idx, 1.0)
            similar_items = self.item_similarity[j_idx]
            similar_indices = np.where(similar_items > 0)[0]
            candidate_scores[similar_indices] += similar_items[similar_indices] * r_uj

        if filter_interacted:
            for i_idx in interacted_items:
                candidate_scores[i_idx] = -np.inf

        top_n_actual = min(top_n, self.n_items)
        kth = min(top_n_actual - 1, len(candidate_scores) - 1)
        if kth < 0:
            return []
        top_indices = np.argpartition(-candidate_scores, kth)[:top_n_actual]
        top_indices = top_indices[candidate_scores[top_indices] > 0]

        if len(top_indices) == 0:
            return []

        top_scores = candidate_scores[top_indices]
        sorted_order = np.argsort(-top_scores)
        top_indices = top_indices[sorted_order]
        top_scores = top_scores[sorted_order]

        results = []
        for i_idx, score in zip(top_indices, top_scores):
            item_id = self.reverse_item_map[i_idx]
            results.append((item_id, float(score)))

        return results

    def _get_model_params(self) -> Dict[str, Any]:
        """获取需要保存的模型参数

        Returns:
            模型参数字典
        """
        return {
            'interaction_matrix': self.interaction_matrix,
            'item_similarity': self.item_similarity,
            'item_popularity': self.item_popularity,
            'user_interacted_items': self.user_interacted_items,
            'user_interacted_scores': self.user_interacted_scores
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """加载模型参数

        Args:
            params: 模型参数字典
        """
        self.interaction_matrix = params.get('interaction_matrix')
        self.item_similarity = params.get('item_similarity')
        self.item_popularity = params.get('item_popularity')
        self.user_interacted_items = params.get('user_interacted_items', {})
        self.user_interacted_scores = params.get('user_interacted_scores', {})
