"""全局热度召回模块

热度召回是最简单但最基础的召回策略，作为其他个性化召回的兜底和补充。
核心思想：统计全局热门物品推荐给用户，解决冷启动问题，保证基础体验。

算法原理：
1. 统计物品的交互量（点击、购买、播放等）
2. 引入时间衰减因子，越新的物品热度得分越高
3. 支持不同行为类型的权重配置
4. 对所有用户返回相同的热门物品列表（非个性化）

数学公式：
hot_score(i) = w_click * clicks(i) * exp(-alpha * days_since_publish(i))
             + w_cart * carts(i) * exp(-alpha * days_since_publish(i))
             + w_purchase * purchases(i) * exp(-alpha * days_since_publish(i))

其中：
- clicks/carts/purchases: 各行为类型的统计次数
- w_click/w_cart/w_purchase: 各行为类型权重（如购买权重高于点击）
- alpha: 时间衰减系数，越大衰减越快
- days_since_publish: 物品发布距今的天数

场景化配置示例：
1. 电商场景：购买权重高，关注销量
   weights = {'click': 0.1, 'add_to_cart': 0.5, 'purchase': 1.0}
2. 新闻场景：阅读权重高，时效性要求高（alpha大）
   weights = {'click': 0.2, 'read_complete': 0.8, 'like': 1.0}, alpha=0.3
3. 视频场景：播放和完播权重高
   weights = {'click': 0.1, 'play': 0.3, 'complete_play': 1.0, 'like': 0.8}

优点：
- 实现简单，性能高，不需要用户历史行为
- 解决新用户冷启动问题
- 保证推荐结果的基础质量和流行度

缺点：
- 非个性化，所有用户推荐相同内容
- 容易推马太效应，热门物品越推越热
- 缺乏新颖性和多样性
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_recall import BaseRecall

logger = get_logger(__name__)


SCENE_DEFAULT_WEIGHTS = {
    'ecommerce': {
        'click': 0.1,
        'add_to_cart': 0.5,
        'purchase': 1.0
    },
    'news': {
        'click': 0.2,
        'read_complete': 0.6,
        'like': 1.0,
        'collect': 0.8,
        'forward': 0.9
    },
    'video': {
        'click': 0.1,
        'play': 0.3,
        'complete_play': 1.0,
        'like': 0.8,
        'comment': 0.7,
        'share': 0.9
    }
}

SCENE_DEFAULT_ALPHA = {
    'ecommerce': 0.05,
    'news': 0.3,
    'video': 0.1
}


class HotRecall(BaseRecall):
    """全局热度召回模型

    统计物品的热度得分，返回全局热门物品。支持时间衰减和多行为权重配置。

    Attributes:
        time_decay_alpha (float): 时间衰减系数
        action_weights (Dict[str, float]): 行为类型权重
        item_hot_scores (np.ndarray): 物品热度分数数组，形状(n_items,)
        hot_items_sorted (List[Tuple[Any, float]]): 排序后的热门物品列表
        publish_times (Dict[int, datetime]): 物品发布时间映射
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化热度召回模型

        Args:
            config: 配置参数字典，可包含：
                - scene: 场景类型（ecommerce/news/video），用于自动设置默认权重
                - time_decay_alpha: 时间衰减系数，默认根据场景设置
                - action_weights: 行为类型权重字典
                - time_col: 时间列名，默认'timestamp'
                - publish_time_col: 物品发布时间列名，默认'publish_time'
        """
        default_config = {
            'scene': 'ecommerce',
            'time_decay_alpha': None,
            'action_weights': None,
            'time_col': 'timestamp',
            'publish_time_col': 'publish_time'
        }
        if config is not None:
            default_config.update(config)
        super().__init__(default_config)

        scene = self.config['scene']
        if self.config['action_weights'] is None:
            self.action_weights = SCENE_DEFAULT_WEIGHTS.get(scene, SCENE_DEFAULT_WEIGHTS['ecommerce'])
        else:
            self.action_weights = self.config['action_weights']

        if self.config['time_decay_alpha'] is None:
            self.time_decay_alpha = SCENE_DEFAULT_ALPHA.get(scene, SCENE_DEFAULT_ALPHA['ecommerce'])
        else:
            self.time_decay_alpha = self.config['time_decay_alpha']

        self.item_hot_scores: Optional[np.ndarray] = None
        self.hot_items_sorted: List[Tuple[Any, float]] = []
        self.publish_times: Dict[int, datetime] = {}

        logger.info(f"HotRecall初始化完成，场景: {scene}, 时间衰减系数: {self.time_decay_alpha}")

    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None
    ) -> 'HotRecall':
        """训练热度召回模型

        训练流程：
        1. 构建ID映射
        2. 解析物品发布时间
        3. 统计各行为类型的物品交互次数
        4. 应用行为权重和时间衰减计算最终热度分数
        5. 排序存储热门物品列表

        Args:
            user_item_df: 用户行为数据
            items_df: 物品元数据，需包含发布时间列
            config: 可选配置参数

        Returns:
            self: 返回自身
        """
        if config is not None:
            self.config.update(config)
            if 'action_weights' in config:
                self.action_weights = config['action_weights']
            if 'time_decay_alpha' in config:
                self.time_decay_alpha = config['time_decay_alpha']

        logger.info("开始训练HotRecall模型...")

        self._build_id_mappings(user_item_df, items_df)

        self._parse_publish_times(items_df)

        self._compute_hot_scores(user_item_df)

        self._sort_hot_items()

        self.is_fitted = True
        logger.info(f"HotRecall训练完成，共{self.n_items}个物品")
        return self

    def _parse_publish_times(self, items_df: pd.DataFrame) -> None:
        """解析物品发布时间

        Args:
            items_df: 物品元数据DataFrame
        """
        publish_time_col = self.config['publish_time_col']
        self.publish_times = {}

        if publish_time_col not in items_df.columns:
            logger.warning(f"物品数据中缺少{publish_time_col}列，将不使用时间衰减")
            now = datetime.now()
            for i_idx in range(self.n_items):
                self.publish_times[i_idx] = now
            return

        for _, row in items_df.iterrows():
            iid = row['item_id']
            if iid in self.item_id_map:
                i_idx = self.item_id_map[iid]
                try:
                    publish_time = pd.to_datetime(row[publish_time_col])
                    if isinstance(publish_time, pd.Timestamp):
                        publish_time = publish_time.to_pydatetime()
                    self.publish_times[i_idx] = publish_time
                except (ValueError, TypeError):
                    self.publish_times[i_idx] = datetime.now()

        now = datetime.now()
        for i_idx in range(self.n_items):
            if i_idx not in self.publish_times:
                self.publish_times[i_idx] = now

    def _compute_hot_scores(self, user_item_df: pd.DataFrame) -> None:
        """计算物品热度分数

        热度分数计算步骤：
        1. 初始化热度分数为0
        2. 按行为类型统计每个物品的交互次数
        3. 加权求和各行为类型的次数
        4. 应用时间衰减因子

        Args:
            user_item_df: 用户行为数据
        """
        logger.info("计算物品热度分数...")
        self.item_hot_scores = np.zeros(self.n_items, dtype=np.float32)

        action_counts = {}
        for action_col, weight in self.action_weights.items():
            if action_col in user_item_df.columns:
                filtered = user_item_df[user_item_df[action_col] > 0]
                counts = filtered.groupby('item_id').size().to_dict()
                action_counts[action_col] = (counts, weight)

        for action_col, (counts, weight) in action_counts.items():
            for iid, count in counts.items():
                if iid in self.item_id_map:
                    i_idx = self.item_id_map[iid]
                    self.item_hot_scores[i_idx] += count * weight

        now = datetime.now()
        for i_idx in range(self.n_items):
            publish_time = self.publish_times.get(i_idx, now)
            days_since_publish = (now - publish_time).total_seconds() / (24 * 3600)
            days_since_publish = max(0, days_since_publish)
            decay = np.exp(-self.time_decay_alpha * days_since_publish)
            self.item_hot_scores[i_idx] *= decay

        max_score = self.item_hot_scores.max() if self.item_hot_scores.max() > 0 else 1.0
        self.item_hot_scores /= max_score

        logger.info(f"热度分数统计: max={self.item_hot_scores.max():.4f}, "
                   f"mean={self.item_hot_scores.mean():.4f}, "
                   f"nonzero={np.count_nonzero(self.item_hot_scores)}")

    def _sort_hot_items(self) -> None:
        """对物品按热度降序排序"""
        sorted_indices = np.argsort(-self.item_hot_scores)
        self.hot_items_sorted = []
        for i_idx in sorted_indices:
            score = self.item_hot_scores[i_idx]
            if score <= 0:
                break
            item_id = self.reverse_item_map[i_idx]
            self.hot_items_sorted.append((item_id, float(score)))

    def recall(
        self,
        user_id: Any,
        top_n: int = 100,
        **kwargs: Any
    ) -> List[Tuple[Any, float]]:
        """召回热门物品

        热度召回是全局的，对所有用户返回相同的热门列表。
        可选过滤用户已交互物品。

        Args:
            user_id: 用户ID（热度召回不区分用户，此参数仅为统一接口）
            top_n: 返回物品数量，默认100
            **kwargs: 可选参数：
                - filter_interacted: 是否过滤已交互物品，默认False
                - interacted_items: 用户已交互物品集合

        Returns:
            List[Tuple[item_id, score]]: 热门物品列表
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit方法")

        filter_interacted = kwargs.get('filter_interacted', False)
        interacted_items = kwargs.get('interacted_items', set())

        if filter_interacted and user_id in self.user_id_map:
            u_idx = self.user_id_map[user_id]
            results = []
            for item_id, score in self.hot_items_sorted:
                i_idx = self.item_id_map.get(item_id)
                if i_idx is not None and i_idx not in interacted_items:
                    results.append((item_id, score))
                if len(results) >= top_n:
                    break
            return results[:top_n]
        else:
            return self.hot_items_sorted[:top_n]

    def batch_recall(
        self,
        user_ids: List[Any],
        top_n: int = 100,
        **kwargs: Any
    ) -> Dict[Any, List[Tuple[Any, float]]]:
        """批量召回，利用热度召回对所有用户相同的特性优化性能

        Args:
            user_ids: 用户ID列表
            top_n: 每个用户返回数量
            **kwargs: 其他参数

        Returns:
            用户到召回结果的映射
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit方法")

        default_results = self.hot_items_sorted[:top_n]
        results = {}
        for user_id in user_ids:
            filter_interacted = kwargs.get('filter_interacted', False)
            if filter_interacted:
                results[user_id] = self.recall(user_id, top_n=top_n, **kwargs)
            else:
                results[user_id] = default_results.copy()
        return results

    def _get_model_params(self) -> Dict[str, Any]:
        """获取模型参数用于保存

        Returns:
            模型参数字典
        """
        return {
            'item_hot_scores': self.item_hot_scores,
            'hot_items_sorted': self.hot_items_sorted,
            'publish_times': self.publish_times
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """加载模型参数

        Args:
            params: 模型参数字典
        """
        self.item_hot_scores = params.get('item_hot_scores')
        self.hot_items_sorted = params.get('hot_items_sorted', [])
        self.publish_times = params.get('publish_times', {})
