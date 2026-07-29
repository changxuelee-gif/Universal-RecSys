"""新用户冷启动策略模块

解决新用户冷启动问题：当新用户注册或低活跃用户进入系统时，由于缺乏历史行为数据，
协同过滤等基于行为的推荐算法无法有效工作，需要采用专门的冷启动策略。

本模块实现三种新用户冷启动策略，按优先级和比例组合：

策略1：人群画像匹配（Demographic-based Recommendation）
- 原理：根据用户注册时提供的属性（年龄、性别、城市等级、设备等）找到相似人群
- 实现：使用简单的规则匹配（如年龄段+性别），找到相似人群的热门内容
- 优势：个性化程度较高，能快速捕获用户基本偏好

策略2：全域热门兜底（Popularity-based Recommendation）
- 原理：使用全站/场景内的热门内容作为兜底推荐
- 实现：
  * 电商：热销TopN（按销量/点击，带时间衰减）
  * 资讯：热点TopN（按阅读量/热度/时间衰减）
  * 视频：热门TopN（按播放/完播/时间衰减）
- 优势：内容质量有保证，CTR相对稳定
- 支持跨场景混合（如电商场景混合一定比例的资讯/视频热门）

策略3：品类/标签探索（Exploration Recommendation）
- 原理：从各大类中选取代表性内容，保证推荐多样性
- 实现：按类目轮询选取，避免推荐结果同质化
- 优势：帮助快速探索用户兴趣，避免信息茧房

策略配比（可配置）：
- 人群画像匹配：40%
- 全域热门兜底：40%
- 品类探索：20%
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_coldstart import BaseColdStartStrategy, RecommendationResult

logger = get_logger(__name__)


class NewUserColdStart(BaseColdStartStrategy):
    """新用户冷启动策略实现

    针对新用户和低活跃用户的冷启动推荐策略，融合人群画像匹配、
    全域热门兜底、品类/标签探索三种策略，生成个性化且多样化的推荐结果。

    Attributes:
        hot_items_df (Optional[pd.DataFrame]): 热门物品DataFrame，含item_id、hot_score
        demographic_hot_items (Dict[str, List[Tuple[Any, float]]]): 人群画像热门物品
        category_representative_items (Dict[str, List[Tuple[Any, float]]]): 类目代表物品
        strategy_ratios (Dict[str, float]): 各策略配比
        age_bins (List[int]): 年龄段分箱
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化新用户冷启动策略

        Args:
            config: 配置参数字典，支持以下配置项：
                - scenario: 业务场景，'ecommerce'/'news'/'video'，默认'ecommerce'
                - min_user_behaviors: 新用户行为数阈值，默认5
                - strategy_ratios: 策略配比字典，默认：
                    {'demographic': 0.4, 'popular': 0.4, 'explore': 0.2}
                - cross_scenario_ratio: 跨场景热门混合比例，默认0（单场景不混合）
                - age_bins: 年龄段分箱，默认[0, 18, 25, 35, 45, 60, 120]
                - category_col: 类目列名，默认'category'
        """
        default_config = {
            'scenario': 'ecommerce',
            'min_user_behaviors': 5,
            'strategy_ratios': {
                'demographic': 0.4,
                'popular': 0.4,
                'explore': 0.2
            },
            'cross_scenario_ratio': 0.0,
            'age_bins': [0, 18, 25, 35, 45, 60, 120],
            'category_col': 'category'
        }

        if config is not None:
            merged_config = default_config.copy()
            merged_config.update(config)
            if 'strategy_ratios' in config:
                merged_config['strategy_ratios'] = {
                    **default_config['strategy_ratios'],
                    **config['strategy_ratios']
                }
            config = merged_config
        else:
            config = default_config

        super().__init__(config)

        self.hot_items_df: Optional[pd.DataFrame] = None
        self.demographic_hot_items: Dict[str, List[Tuple[Any, float]]] = {}
        self.category_representative_items: Dict[str, List[Tuple[Any, float]]] = {}
        self.strategy_ratios: Dict[str, float] = self.config['strategy_ratios']
        self.age_bins: List[int] = self.config['age_bins']
        self.category_col: str = self.config['category_col']

        self.all_categories: List[str] = []

        logger.info(f"新用户冷启动策略初始化完成，策略配比: {self.strategy_ratios}")

    def is_cold_start(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """判断是否为新用户冷启动场景

        判定规则：
        - 用户ID为None或不在历史用户集中
        - 用户行为次数低于阈值（默认<5次）

        Args:
            user_id: 用户ID
            item_id: 物品ID（新用户冷启动时不使用）
            context: 上下文信息

        Returns:
            bool: True表示需要新用户冷启动
        """
        return self._is_new_user(user_id)

    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        recall_models: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> 'NewUserColdStart':
        """训练/拟合新用户冷启动策略

        准备以下数据：
        1. 基础统计信息（历史用户/物品集合、行为计数）
        2. 全域热门榜单
        3. 各人群画像的热门榜单
        4. 各类目代表物品

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 用户行为数据
            recall_models: 召回模型（可选，可复用hot模型结果）
            config: 额外配置

        Returns:
            self: 返回自身，支持链式调用
        """
        if config is not None:
            self.config.update(config)
            self.strategy_ratios = self.config.get('strategy_ratios', self.strategy_ratios)

        logger.info("开始拟合新用户冷启动策略...")

        self._build_basic_stats(users_df, items_df, behaviors_df)
        self.recall_models = recall_models

        self.hot_items_df = self._calculate_hot_scores(behaviors_df, items_df)

        self._build_demographic_hot_items(users_df, items_df, behaviors_df)

        self._build_category_representative_items(items_df)

        self.is_fitted = True
        logger.info("新用户冷启动策略拟合完成")
        return self

    def _build_demographic_hot_items(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame
    ) -> None:
        """构建人群画像热门物品映射

        根据用户属性（年龄段、性别、城市等级等）划分人群，
        统计每个人群的热门物品，用于人群匹配推荐。

        人群划分维度（可组合）：
        - 年龄段：0-18, 18-25, 25-35, 35-45, 45-60, 60+
        - 性别：男/女/未知
        - 城市等级：一线/二线/三线及以下

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 用户行为数据
        """
        if users_df is None or behaviors_df is None:
            logger.warning("用户数据或行为数据为空，跳过人脉画像构建")
            return

        self.demographic_hot_items = {}

        user_groups = self._assign_user_demographic_groups(users_df)

        scenario_config = self._get_scenario_config()
        hot_weights = scenario_config['hot_weight']

        merged = behaviors_df.merge(user_groups, on='user_id', how='left')

        group_item_scores: Dict[str, Dict[Any, float]] = {}

        for _, row in merged.iterrows():
            group = row.get('demographic_group', 'unknown')
            item_id = row['item_id']

            if group not in group_item_scores:
                group_item_scores[group] = {}

            behavior_score = 0.0
            for action, weight in hot_weights.items():
                if action in row and row[action] > 0:
                    behavior_score += weight

            group_item_scores[group][item_id] = group_item_scores[group].get(item_id, 0.0) + behavior_score

        for group, item_scores in group_item_scores.items():
            sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
            self.demographic_hot_items[group] = sorted_items[:200]

        logger.info(f"人群画像热门构建完成，共{len(self.demographic_hot_items)}个人群分组")

    def _assign_user_demographic_groups(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """为用户分配人群分组标签

        根据用户的年龄、性别等属性，分配到对应的人群分组。
        分组键格式："年龄分段_性别"，如"25-35_男"

        Args:
            users_df: 用户数据

        Returns:
            DataFrame，包含user_id和demographic_group列
        """
        result = users_df[['user_id']].copy()
        groups = []

        for _, user in users_df.iterrows():
            age = user.get('age', 25)
            gender = user.get('gender', '未知')

            age_group = self._get_age_group(age)

            group_key = f"{age_group}_{gender}"
            groups.append(group_key)

        result['demographic_group'] = groups
        return result

    def _get_age_group(self, age: float) -> str:
        """根据年龄获取年龄段标签

        Args:
            age: 年龄

        Returns:
            年龄段标签，如"0-18"、"18-25"等
        """
        try:
            age = float(age)
        except (TypeError, ValueError):
            age = 25

        bins = self.age_bins
        for i in range(len(bins) - 1):
            if bins[i] <= age < bins[i + 1]:
                return f"{bins[i]}-{bins[i + 1]}"
        return f"{bins[-2]}+"

    def _get_user_demographic_group(self, user_attributes: Optional[Dict[str, Any]]) -> str:
        """根据用户属性获取人群分组

        从上下文或用户属性中提取年龄、性别等信息，确定人群分组。

        Args:
            user_attributes: 用户属性字典，可包含age、gender等

        Returns:
            人群分组键
        """
        if user_attributes is None:
            return "25-35_未知"

        age = user_attributes.get('age', 25)
        gender = user_attributes.get('gender', '未知')

        age_group = self._get_age_group(age)
        return f"{age_group}_{gender}"

    def _build_category_representative_items(self, items_df: pd.DataFrame) -> None:
        """构建各类目代表物品

        从每个类目中选取热门/优质物品作为类目代表，用于多样性探索。
        优先选择热度高的物品，保证类目代表的质量。

        Args:
            items_df: 物品数据
        """
        if items_df is None or self.category_col not in items_df.columns:
            logger.warning(f"物品数据中无{self.category_col}列，跳过类目代表构建")
            self.all_categories = []
            return

        self.category_representative_items = {}

        hot_score_map = {}
        if self.hot_items_df is not None and not self.hot_items_df.empty:
            hot_score_map = dict(zip(
                self.hot_items_df['item_id'],
                self.hot_items_df['hot_score']
            ))

        for category, group in items_df.groupby(self.category_col):
            items_with_scores = []
            for _, item in group.iterrows():
                item_id = item['item_id']
                score = hot_score_map.get(item_id, 0.5)
                items_with_scores.append((item_id, score))

            items_with_scores.sort(key=lambda x: x[1], reverse=True)
            self.category_representative_items[category] = items_with_scores[:50]

        self.all_categories = list(self.category_representative_items.keys())
        logger.info(f"类目代表物品构建完成，共{len(self.all_categories)}个类目")

    def get_recommendations(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        top_n: int = 20
    ) -> List[RecommendationResult]:
        """获取新用户冷启动推荐

        融合三种策略的结果，按配置比例分配：
        1. 人群画像匹配（40%）
        2. 全域热门兜底（40%）
        3. 品类探索（20%）

        Args:
            user_id: 用户ID
            item_id: 物品ID（不使用）
            context: 上下文信息，可包含：
                - user_attributes: 用户属性字典（age, gender, city_tier, device等）
                - scenario: 当前场景
                - timestamp: 当前时间戳
            top_n: 返回推荐数量

        Returns:
            推荐结果列表，每个元素为(item_id, score, reason)三元组
        """
        if not self.is_fitted:
            logger.warning("策略未拟合，返回空列表")
            return []

        context = context or {}
        user_attributes = context.get('user_attributes', {})

        n_demographic = int(top_n * self.strategy_ratios.get('demographic', 0.4))
        n_popular = int(top_n * self.strategy_ratios.get('popular', 0.4))
        n_explore = top_n - n_demographic - n_popular

        results: List[RecommendationResult] = []
        used_items: set = set()

        demographic_recs = self._get_demographic_recommendations(
            user_attributes, n_demographic * 2
        )
        for item_id_rec, score in demographic_recs:
            if len([r for r in results if r[2] == "人群相似推荐"]) >= n_demographic:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "人群相似推荐"))
                used_items.add(item_id_rec)

        popular_recs = self._get_popular_recommendations(n_popular * 2)
        for item_id_rec, score in popular_recs:
            if len([r for r in results if r[2] == "热门推荐"]) >= n_popular:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "热门推荐"))
                used_items.add(item_id_rec)

        explore_recs = self._get_explore_recommendations(n_explore * 2)
        for item_id_rec, score in explore_recs:
            if len([r for r in results if r[2] == "探索推荐"]) >= n_explore:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "探索推荐"))
                used_items.add(item_id_rec)

        if len(results) < top_n:
            remaining = top_n - len(results)
            backup_recs = self._get_popular_recommendations(remaining + len(used_items))
            for item_id_rec, score in backup_recs:
                if len(results) >= top_n:
                    break
                if item_id_rec not in used_items:
                    results.append((item_id_rec, score * 0.9, "热门推荐"))
                    used_items.add(item_id_rec)

        results = results[:top_n]

        logger.debug(f"新用户冷启动推荐完成: user_id={user_id}, 返回{len(results)}个结果")
        return results

    def _get_demographic_recommendations(
        self,
        user_attributes: Optional[Dict[str, Any]],
        n: int
    ) -> List[Tuple[Any, float]]:
        """获取人群画像匹配推荐

        根据用户属性找到对应人群，返回该人群的热门物品。
        如果找不到对应人群，降级为通用热门。

        Args:
            user_attributes: 用户属性
            n: 返回数量

        Returns:
            推荐列表，(item_id, score)元组
        """
        group_key = self._get_user_demographic_group(user_attributes)

        if group_key in self.demographic_hot_items:
            items = self.demographic_hot_items[group_key][:n]
            max_score = max([s for _, s in items]) if items else 1.0
            normalized = [(iid, s / max_score * 0.95) for iid, s in items]
            return normalized

        if group_key.replace('_未知', '_') in self.demographic_hot_items:
            partial_key = group_key.replace('_未知', '_')
            for key in self.demographic_hot_items.keys():
                if key.startswith(partial_key) or partial_key in key:
                    items = self.demographic_hot_items[key][:n]
                    max_score = max([s for _, s in items]) if items else 1.0
                    return [(iid, s / max_score * 0.85) for iid, s in items]

        return self._get_popular_recommendations(n, score_scale=0.8)

    def _get_popular_recommendations(
        self,
        n: int,
        score_scale: float = 1.0
    ) -> List[Tuple[Any, float]]:
        """获取全域热门推荐

        返回热度分数最高的物品列表。

        Args:
            n: 返回数量
            score_scale: 分数缩放因子

        Returns:
            推荐列表，(item_id, score)元组
        """
        if self.hot_items_df is None or self.hot_items_df.empty:
            logger.warning("热门数据为空")
            return []

        items = []
        for _, row in self.hot_items_df.head(n).iterrows():
            items.append((row['item_id'], float(row['hot_score']) * score_scale))

        if items:
            max_score = max(s for _, s in items)
            if max_score > 0:
                items = [(iid, s / max_score * score_scale) for iid, s in items]

        return items

    def _get_explore_recommendations(self, n: int) -> List[Tuple[Any, float]]:
        """获取品类探索推荐

        从每个类目中轮询选取代表物品，保证多样性，
        帮助新用户快速探索不同类目的内容。

        Args:
            n: 返回数量

        Returns:
            推荐列表，(item_id, score)元组
        """
        if not self.category_representative_items:
            return self._get_popular_recommendations(n, score_scale=0.7)

        results: List[Tuple[Any, float]] = []
        used_items: set = set()
        categories = list(self.all_categories)
        cat_idx = 0
        cat_pointers = {cat: 0 for cat in categories}

        while len(results) < n and categories:
            cat = categories[cat_idx % len(categories)]
            pointer = cat_pointers.get(cat, 0)
            cat_items = self.category_representative_items.get(cat, [])

            if pointer < len(cat_items):
                item_id, score = cat_items[pointer]
                if item_id not in used_items:
                    results.append((item_id, score * 0.7))
                    used_items.add(item_id)
                cat_pointers[cat] = pointer + 1
            else:
                if cat in categories:
                    categories.remove(cat)

            cat_idx += 1

        return results[:n]

    def _get_model_params(self) -> Dict[str, Any]:
        """获取需要保存的模型参数

        Returns:
            模型参数字典
        """
        return {
            'hot_items_df': self.hot_items_df,
            'demographic_hot_items': self.demographic_hot_items,
            'category_representative_items': self.category_representative_items,
            'strategy_ratios': self.strategy_ratios,
            'age_bins': self.age_bins,
            'category_col': self.category_col,
            'all_categories': self.all_categories
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        Args:
            params: 模型参数字典
        """
        self.hot_items_df = params.get('hot_items_df')
        self.demographic_hot_items = params.get('demographic_hot_items', {})
        self.category_representative_items = params.get('category_representative_items', {})
        self.strategy_ratios = params.get('strategy_ratios', self.strategy_ratios)
        self.age_bins = params.get('age_bins', self.age_bins)
        self.category_col = params.get('category_col', self.category_col)
        self.all_categories = params.get('all_categories', [])
