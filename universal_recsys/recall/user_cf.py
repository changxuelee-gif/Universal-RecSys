"""UserCF用户协同过滤召回模块

基于用户的协同过滤（User-based Collaborative Filtering）是推荐系统中
最经典的算法之一。其核心思想是：兴趣相似的用户可能喜欢相同的物品。

算法原理：
1. 用户相似度计算：基于用户的历史行为向量，计算用户之间的相似度
2. 邻居选择：找到与目标用户最相似的TopK个用户作为邻居
3. 评分预测：根据邻居用户对物品的评分/行为，加权预测目标用户对未交互物品的偏好

数学公式：
1. 余弦相似度：
   sim(u, v) = cos(\\vec{r_u}, \\vec{r_v}) = \\frac{\\vec{r_u} \\cdot \\vec{r_v}}{||\\vec{r_u}|| \\cdot ||\\vec{r_v}||}
   其中 \\vec{r_u} 是用户u的交互向量

2. 评分预测：
   \\hat{r}_{u,i} = \\frac{\\sum_{v \\in N(u)} sim(u, v) \\cdot r_{v,i}}{\\sum_{v \\in N(u)} |sim(u, v)|}
   其中N(u)是用户u的相似邻居集合，r_{v,i}是用户v对物品i的行为值

优点：
- 原理简单，易于理解和实现
- 适用于用户数较少的场景
- 具有良好的可解释性

缺点：
- 用户数增长时，相似度矩阵存储和计算开销大
- 新用户冷启动问题（无历史行为无法计算相似度）
- 稀疏场景下效果有限
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_recall import BaseRecall

logger = get_logger(__name__)


class UserCF(BaseRecall):
    """用户协同过滤召回模型

    通过计算用户之间的相似度，找到相似用户喜欢的物品推荐给目标用户。

    Attributes:
        n_neighbors (int): 相似邻居用户数量K值
        interaction_matrix (np.ndarray): 用户-物品交互矩阵，形状(n_users, n_items)
        user_similarity (np.ndarray): 用户相似度矩阵，形状(n_users, n_users)
        user_norm (np.ndarray): 用户向量的L2范数，用于加速相似度计算
        user_interacted_items (Dict[int, Set[int]]): 每个用户已交互的物品集合
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化UserCF模型

        Args:
            config: 配置参数字典，可包含：
                - n_neighbors: 相似邻居用户数量，默认50
                - min_common_items: 最小共同交互物品数，默认1（太少则相似度不可靠）
                - action_cols: 行为列名列表，默认['click']
                - action_weights: 行为权重字典，默认{'click': 1.0, 'add_to_cart': 2.0, 'purchase': 3.0}
        """
        default_config = {
            'n_neighbors': 50,
            'min_common_items': 1,
            'action_cols': ['click'],
            'action_weights': {'click': 1.0, 'add_to_cart': 2.0, 'purchase': 3.0}
        }
        if config is not None:
            default_config.update(config)
        super().__init__(default_config)

        self.interaction_matrix: Optional[np.ndarray] = None
        self.user_similarity: Optional[np.ndarray] = None
        self.user_norm: Optional[np.ndarray] = None
        self.user_interacted_items: Dict[int, Set[int]] = {}

        logger.info("UserCF模型初始化完成")

    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None
    ) -> 'UserCF':
        """训练UserCF模型

        训练流程：
        1. 构建用户ID和物品ID的映射
        2. 构建用户-物品交互矩阵
        3. 计算用户余弦相似度矩阵
        4. 对每个用户保留TopK个相似邻居

        Args:
            user_item_df: 用户行为数据
            items_df: 物品元数据
            config: 可选配置参数

        Returns:
            self: 返回自身
        """
        if config is not None:
            self.config.update(config)

        logger.info("开始训练UserCF模型...")

        self._build_id_mappings(user_item_df, items_df)

        self.interaction_matrix = self._build_interaction_matrix(
            user_item_df,
            action_cols=self.config['action_cols'],
            action_weights=self.config['action_weights']
        )

        self._build_user_interacted_sets()

        self._compute_user_similarity()

        self.is_fitted = True
        logger.info("UserCF模型训练完成")
        return self

    def _build_user_interacted_sets(self) -> None:
        """构建每个用户已交互的物品集合

        用于召回时快速过滤用户已交互过的物品，避免重复推荐。
        """
        self.user_interacted_items = {}
        for u_idx in range(self.n_users):
            interacted = set(np.where(self.interaction_matrix[u_idx] > 0)[0])
            self.user_interacted_items[u_idx] = interacted

    def _compute_user_similarity(self) -> None:
        """计算用户余弦相似度矩阵

        使用矩阵运算高效计算所有用户对之间的余弦相似度：
        1. 计算交互矩阵和其转置的乘积 -> 得到分子（点积）
        2. 计算每个用户向量的L2范数
        3. 相似度 = 点积 / (范数i * 范数j)

        为了减少计算量和噪声，对每个用户只保留TopK个最相似的邻居。
        """
        logger.info("计算用户相似度矩阵...")

        interaction_sparse = self.interaction_matrix.astype(np.float32)

        dot_product = interaction_sparse @ interaction_sparse.T

        self.user_norm = np.linalg.norm(interaction_sparse, axis=1)
        self.user_norm[self.user_norm == 0] = 1e-8

        norm_outer = np.outer(self.user_norm, self.user_norm)
        similarity = dot_product / norm_outer

        np.fill_diagonal(similarity, 0)

        n_neighbors = min(self.config['n_neighbors'], self.n_users - 1)
        self.user_similarity = np.zeros_like(similarity)

        for u_idx in range(self.n_users):
            sim_scores = similarity[u_idx]
            kth = min(n_neighbors - 1, len(sim_scores) - 1)
            if kth >= 0:
                top_k_indices = np.argpartition(-sim_scores, kth)[:n_neighbors]
                self.user_similarity[u_idx, top_k_indices] = sim_scores[top_k_indices]

        logger.info(f"用户相似度矩阵计算完成，每个用户保留Top{n_neighbors}个邻居")

    def recall(
        self,
        user_id: Any,
        top_n: int = 100,
        **kwargs: Any
    ) -> List[Tuple[Any, float]]:
        """为指定用户召回TopN物品

        召回流程：
        1. 找到用户的TopK相似邻居
        2. 收集邻居用户交互过的物品
        3. 用相似度加权计算每个候选物品的推荐得分
        4. 过滤用户已交互过的物品
        5. 返回得分最高的TopN物品

        Args:
            user_id: 用户ID
            top_n: 返回物品数量，默认100
            **kwargs: 可选参数：
                - filter_interacted: 是否过滤已交互物品，默认True

        Returns:
            List[Tuple[item_id, score]]: 召回结果列表，按得分降序排列
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit方法")

        if user_id not in self.user_id_map:
            logger.warning(f"用户{user_id}不在训练集中，返回空列表")
            return []

        u_idx = self.user_id_map[user_id]
        filter_interacted = kwargs.get('filter_interacted', True)

        user_sim_scores = self.user_similarity[u_idx]
        similar_users = np.where(user_sim_scores > 0)[0]

        if len(similar_users) == 0:
            logger.debug(f"用户{user_id}没有相似邻居")
            return []

        sim_weights = user_sim_scores[similar_users].reshape(-1, 1)
        neighbor_interactions = self.interaction_matrix[similar_users]

        weighted_scores = (sim_weights * neighbor_interactions).sum(axis=0)
        sim_sum = np.abs(user_sim_scores[similar_users]).sum()
        if sim_sum > 0:
            weighted_scores /= sim_sum

        if filter_interacted:
            interacted = self.user_interacted_items.get(u_idx, set())
            for i_idx in interacted:
                weighted_scores[i_idx] = -np.inf

        top_n_actual = min(top_n, self.n_items)
        kth = min(top_n_actual - 1, len(weighted_scores) - 1)
        if kth < 0:
            return []
        top_indices = np.argpartition(-weighted_scores, kth)[:top_n_actual]
        top_indices = top_indices[weighted_scores[top_indices] > 0]

        if len(top_indices) == 0:
            return []

        top_scores = weighted_scores[top_indices]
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
            'user_similarity': self.user_similarity,
            'user_norm': self.user_norm,
            'user_interacted_items': self.user_interacted_items
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """加载模型参数

        Args:
            params: 模型参数字典
        """
        self.interaction_matrix = params.get('interaction_matrix')
        self.user_similarity = params.get('user_similarity')
        self.user_norm = params.get('user_norm')
        self.user_interacted_items = params.get('user_interacted_items', {})
