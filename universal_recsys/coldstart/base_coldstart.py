"""冷启动策略基类模块

定义所有冷启动策略的统一抽象基类，规范冷启动接口。

冷启动（Cold Start）是推荐系统面临的核心挑战之一，指系统缺乏足够数据时如何进行推荐。
冷启动主要分为三类：
1. 用户冷启动（User Cold Start）：新用户注册或低活跃用户，缺乏行为数据
2. 物品冷启动（Item Cold Start）：新商品/新资讯/新视频上线，缺乏交互数据
3. 系统/场景冷启动（System/Scenario Cold Start）：新场景接入，完全没有该场景数据

本模块定义的BaseColdStartStrategy基类提供统一接口，确保不同冷启动策略
可以互换使用和组合，便于策略管理和扩展。
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from ..utils import get_logger

logger = get_logger(__name__)

RecommendationResult = Tuple[Any, float, str]


class BaseColdStartStrategy(ABC):
    """冷启动策略抽象基类

    所有冷启动策略都必须继承此类，并实现is_cold_start、get_recommendations、
    fit、save、load等核心方法。提供统一的接口规范，确保不同冷启动策略
    可以互换使用和组合。

    设计原则：
    1. 单一职责：每个冷启动策略只负责一种冷启动场景
    2. 接口统一：所有冷启动策略使用相同的fit/get_recommendations接口
    3. 可持久化：支持模型/数据保存和加载，便于线上部署
    4. 可配置：通过config字典灵活配置参数
    5. 可解释：推荐结果附带原因标记，便于调试和业务分析

    Attributes:
        config (Dict[str, Any]): 冷启动策略配置参数
        is_fitted (bool): 策略是否已初始化/拟合
        scenario (str): 业务场景，可选'ecommerce'/'news'/'video'
        users_df (Optional[pd.DataFrame]): 用户数据
        items_df (Optional[pd.DataFrame]): 物品数据
        behaviors_df (Optional[pd.DataFrame]): 用户行为数据
        recall_models (Optional[Dict[str, Any]]): 召回模型字典
        historical_user_ids (set): 历史用户ID集合
        historical_item_ids (set): 历史物品ID集合
        user_behavior_count (Dict[Any, int]): 用户行为次数字典
        item_exposure_count (Dict[Any, int]): 物品曝光次数字典
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化冷启动策略基类

        Args:
            config: 配置参数字典，支持以下常用配置：
                - scenario: 业务场景，'ecommerce'/'news'/'video'，默认'ecommerce'
                - min_user_behaviors: 新用户判定的行为数阈值，默认5
                - new_item_hours: 新物品判定的时间阈值（小时），默认24
                - min_item_exposures: 新物品判定的曝光数阈值，默认100
                - cold_start_traffic_ratio: 冷启动流量比例，默认0.1（10%）
        """
        self.config: Dict[str, Any] = config or {}
        self.is_fitted: bool = False

        self.scenario: str = self.config.get('scenario', 'ecommerce')

        self.users_df: Optional[pd.DataFrame] = None
        self.items_df: Optional[pd.DataFrame] = None
        self.behaviors_df: Optional[pd.DataFrame] = None
        self.recall_models: Optional[Dict[str, Any]] = None

        self.historical_user_ids: set = set()
        self.historical_item_ids: set = set()
        self.user_behavior_count: Dict[Any, int] = {}
        self.item_exposure_count: Dict[Any, int] = {}

        self._scenario_config: Dict[str, Dict[str, Any]] = {
            'ecommerce': {
                'hot_metric': 'sales',
                'hot_weight': {'click': 1.0, 'cart': 2.0, 'purchase': 3.0},
                'time_decay_half_life': 7.0,
                'explore_ratio': 0.2
            },
            'news': {
                'hot_metric': 'views',
                'hot_weight': {'click': 1.0, 'read': 2.0, 'like': 3.0, 'share': 4.0},
                'time_decay_half_life': 1.0,
                'explore_ratio': 0.15
            },
            'video': {
                'hot_metric': 'plays',
                'hot_weight': {'click': 1.0, 'play': 2.0, 'complete': 3.0, 'like': 4.0},
                'time_decay_half_life': 3.0,
                'explore_ratio': 0.15
            }
        }

        logger.debug(f"初始化冷启动策略: {self.__class__.__name__}, 场景={self.scenario}")

    @abstractmethod
    def is_cold_start(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """判断是否需要冷启动

        根据用户ID、物品ID和上下文信息，判断当前请求是否命中冷启动条件。

        Args:
            user_id: 用户ID，可选（如物品冷启动时可能不需要）
            item_id: 物品ID，可选（如用户冷启动时可能不需要）
            context: 上下文信息字典，可包含：
                - timestamp: 当前时间戳
                - scenario: 场景信息
                - device: 设备信息
                - 其他业务上下文

        Returns:
            bool: True表示需要冷启动，False表示不需要
        """
        pass

    @abstractmethod
    def get_recommendations(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        top_n: int = 20
    ) -> List[RecommendationResult]:
        """获取冷启动推荐结果

        为冷启动场景生成推荐列表，返回结果包含物品ID、推荐分数和推荐原因。

        Args:
            user_id: 用户ID
            item_id: 物品ID（物品冷启动时为待探索物品）
            context: 上下文信息字典
            top_n: 返回的推荐数量，默认20

        Returns:
            List[RecommendationResult]: 推荐结果列表，每个元素为三元组：
                (item_id: 物品ID, score: 推荐分数, reason: 推荐原因说明)
                推荐原因示例："人群相似推荐"、"热门推荐"、"探索推荐"、"新物品探索"
        """
        pass

    @abstractmethod
    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        recall_models: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> 'BaseColdStartStrategy':
        """训练/拟合冷启动策略

        根据用户数据、物品数据、行为数据和召回模型，准备冷启动所需的
        统计信息、热门榜单、用户画像等数据。

        Args:
            users_df: 用户数据DataFrame，必须包含user_id列，可包含：
                - age: 年龄
                - gender: 性别
                - city: 城市
                - city_tier: 城市等级
                - device: 设备类型
                - register_time: 注册时间
                - 其他用户属性
            items_df: 物品数据DataFrame，必须包含item_id列，可包含：
                - category: 类目/分类
                - price: 价格
                - tags: 标签
                - author_id: 作者ID
                - author_level: 作者等级
                - publish_time: 发布时间
                - title: 标题
                - description: 描述
                - 其他物品属性
            behaviors_df: 用户行为数据DataFrame，必须包含user_id、item_id列，
                         可包含click/purchase/view等行为列和timestamp列
            recall_models: 召回模型字典，key为模型名称，value为模型实例，
                          可包含hot、user_cf、item_cf、dssm等模型
            config: 可选的额外配置参数，会覆盖初始化时的config

        Returns:
            self: 返回自身，支持链式调用
        """
        pass

    def save(self, path: Union[str, Path]) -> None:
        """保存冷启动策略到磁盘

        使用pickle序列化策略对象到指定路径，包含所有统计数据和配置。

        Args:
            path: 模型保存路径，可以是字符串或Path对象
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'config': self.config,
            'is_fitted': self.is_fitted,
            'scenario': self.scenario,
            'historical_user_ids': self.historical_user_ids,
            'historical_item_ids': self.historical_item_ids,
            'user_behavior_count': self.user_behavior_count,
            'item_exposure_count': self.item_exposure_count,
            '_scenario_config': self._scenario_config,
            'model_params': self._get_model_params()
        }

        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

        logger.info(f"冷启动策略已保存到: {path}")

    def load(self, path: Union[str, Path]) -> 'BaseColdStartStrategy':
        """从磁盘加载冷启动策略

        从pickle文件加载策略参数和统计数据，恢复策略状态。

        Args:
            path: 模型文件路径

        Returns:
            self: 返回自身，支持链式调用

        Raises:
            FileNotFoundError: 模型文件不存在时抛出
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, 'rb') as f:
            save_dict = pickle.load(f)

        self.config = save_dict['config']
        self.is_fitted = save_dict['is_fitted']
        self.scenario = save_dict['scenario']
        self.historical_user_ids = save_dict['historical_user_ids']
        self.historical_item_ids = save_dict['historical_item_ids']
        self.user_behavior_count = save_dict['user_behavior_count']
        self.item_exposure_count = save_dict['item_exposure_count']
        self._scenario_config = save_dict.get('_scenario_config', self._scenario_config)
        self._set_model_params(save_dict['model_params'])

        logger.info(f"冷启动策略已从{path}加载完成")
        return self

    def _get_model_params(self) -> Dict[str, Any]:
        """获取策略需要保存的模型参数

        子类应覆盖此方法，返回需要持久化的特定策略参数字典。
        基类实现返回空字典。

        Returns:
            模型参数字典
        """
        return {}

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        子类应覆盖此方法，从加载的参数字典中恢复策略状态。
        基类实现为空操作。

        Args:
            params: 模型参数字典
        """
        pass

    def _build_basic_stats(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame
    ) -> None:
        """构建基础统计信息

        从输入数据中提取历史用户集合、历史物品集合、用户行为次数、
        物品曝光次数等基础统计信息。

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 行为数据
        """
        self.users_df = users_df
        self.items_df = items_df
        self.behaviors_df = behaviors_df

        if 'user_id' in users_df.columns:
            self.historical_user_ids = set(users_df['user_id'].unique())

        if 'item_id' in items_df.columns:
            self.historical_item_ids = set(items_df['item_id'].unique())

        if 'user_id' in behaviors_df.columns and 'item_id' in behaviors_df.columns:
            self.user_behavior_count = behaviors_df.groupby('user_id').size().to_dict()
            self.item_exposure_count = behaviors_df.groupby('item_id').size().to_dict()

            behavior_users = set(behaviors_df['user_id'].unique())
            behavior_items = set(behaviors_df['item_id'].unique())
            self.historical_user_ids.update(behavior_users)
            self.historical_item_ids.update(behavior_items)

        logger.info(f"基础统计构建完成: {len(self.historical_user_ids)}个历史用户, "
                    f"{len(self.historical_item_ids)}个历史物品")

    def _is_new_user(self, user_id: Any) -> bool:
        """判断是否为新用户

        判定规则：
        1. 用户ID不在历史用户集合中
        2. 用户行为次数低于阈值（默认<5次）

        Args:
            user_id: 用户ID

        Returns:
            bool: True表示是新用户
        """
        if user_id is None:
            return True

        min_behaviors = self.config.get('min_user_behaviors', 5)

        if user_id not in self.historical_user_ids:
            return True

        behavior_count = self.user_behavior_count.get(user_id, 0)
        if behavior_count < min_behaviors:
            return True

        return False

    def _is_new_item(self, item_id: Any, context: Optional[Dict[str, Any]] = None) -> bool:
        """判断是否为新物品

        判定规则：
        1. 物品ID不在历史物品集合中
        2. 物品曝光次数低于阈值（默认<100次）
        3. 发布时间在阈值内（默认24小时内）

        Args:
            item_id: 物品ID
            context: 上下文信息，可包含当前时间戳

        Returns:
            bool: True表示是新物品
        """
        if item_id is None:
            return False

        if item_id not in self.historical_item_ids:
            return True

        min_exposures = self.config.get('min_item_exposures', 100)
        exposure_count = self.item_exposure_count.get(item_id, 0)
        if exposure_count < min_exposures:
            return True

        if self.items_df is not None and 'publish_time' in self.items_df.columns:
            item_info = self.items_df[self.items_df['item_id'] == item_id]
            if not item_info.empty:
                publish_time = item_info.iloc[0]['publish_time']
                current_time = None
                if context is not None and 'timestamp' in context:
                    current_time = context['timestamp']
                if current_time is not None and pd.notna(publish_time):
                    try:
                        if isinstance(publish_time, str):
                            publish_time = pd.to_datetime(publish_time)
                        if isinstance(current_time, (int, float)):
                            current_time = pd.to_datetime(current_time, unit='s')
                        hours_since_publish = (current_time - publish_time).total_seconds() / 3600
                        new_item_hours = self.config.get('new_item_hours', 24)
                        if hours_since_publish < new_item_hours:
                            return True
                    except Exception as e:
                        logger.debug(f"时间计算出错: {e}")

        return False

    def _get_scenario_config(self) -> Dict[str, Any]:
        """获取当前场景的配置

        Returns:
            当前场景的配置字典
        """
        return self._scenario_config.get(self.scenario, self._scenario_config['ecommerce'])

    def _calculate_hot_scores(
        self,
        behaviors_df: pd.DataFrame,
        items_df: pd.DataFrame
    ) -> pd.DataFrame:
        """计算物品热度分数

        根据用户行为和时间衰减计算物品的热度分数，用于热门推荐。

        热度分数计算公式：
        hot_score = Σ(行为权重 * 行为数) * 时间衰减因子

        时间衰减使用指数衰减：
        decay = exp(-ln(2) * hours_since / half_life)

        Args:
            behaviors_df: 用户行为数据
            items_df: 物品数据

        Returns:
            DataFrame，包含item_id和hot_score列，按hot_score降序排列
        """
        scenario_config = self._get_scenario_config()
        hot_weights = scenario_config['hot_weight']
        half_life = scenario_config['time_decay_half_life']

        item_scores: Dict[Any, float] = {}

        if behaviors_df is not None and not behaviors_df.empty:
            current_time = pd.Timestamp.now()
            if 'timestamp' in behaviors_df.columns:
                try:
                    timestamps = pd.to_datetime(behaviors_df['timestamp'], unit='s')
                except Exception:
                    timestamps = pd.to_datetime(behaviors_df['timestamp'])
            else:
                timestamps = pd.Series([current_time] * len(behaviors_df))

            for idx, row in behaviors_df.iterrows():
                item_id = row['item_id']
                if item_id not in item_scores:
                    item_scores[item_id] = 0.0

                behavior_score = 0.0
                for action, weight in hot_weights.items():
                    if action in row and row[action] > 0:
                        behavior_score += weight

                try:
                    hours_since = (current_time - timestamps.iloc[idx]).total_seconds() / 3600
                    decay = math.exp(-math.log(2) * max(hours_since, 0) / (half_life * 24))
                except Exception:
                    decay = 1.0

                item_scores[item_id] += behavior_score * decay

        if items_df is not None and 'publish_time' in items_df.columns:
            for _, row in items_df.iterrows():
                item_id = row['item_id']
                if item_id not in item_scores:
                    item_scores[item_id] = 0.1
                else:
                    item_scores[item_id] += 0.1

        score_df = pd.DataFrame([
            {'item_id': item_id, 'hot_score': score}
            for item_id, score in item_scores.items()
        ])

        if not score_df.empty:
            score_df = score_df.sort_values('hot_score', ascending=False).reset_index(drop=True)

        return score_df

    def _diversify_by_category(
        self,
        candidates: List[RecommendationResult],
        items_df: pd.DataFrame,
        top_n: int,
        category_col: str = 'category'
    ) -> List[RecommendationResult]:
        """按类目/分类进行多样性打散

        保证推荐结果覆盖多个类目，避免全是同一类目的内容。
        使用轮询策略从每个类目中按顺序选取物品。

        Args:
            candidates: 候选推荐列表
            items_df: 物品数据，用于查询类目信息
            top_n: 需要返回的数量
            category_col: 类目列名，默认'category'

        Returns:
            多样性打散后的推荐列表
        """
        if items_df is None or category_col not in items_df.columns or len(candidates) <= top_n:
            return candidates[:top_n]

        item_to_category = dict(zip(items_df['item_id'], items_df[category_col]))

        category_items: Dict[str, List[RecommendationResult]] = {}
        for rec in candidates:
            item_id = rec[0]
            cat = item_to_category.get(item_id, 'unknown')
            if cat not in category_items:
                category_items[cat] = []
            category_items[cat].append(rec)

        result: List[RecommendationResult] = []
        used_items: set = set()
        category_names = list(category_items.keys())
        cat_idx = 0

        while len(result) < top_n and category_items:
            cat = category_names[cat_idx % len(category_names)]
            if cat in category_items and category_items[cat]:
                rec = category_items[cat].pop(0)
                if rec[0] not in used_items:
                    result.append(rec)
                    used_items.add(rec[0])
                if not category_items[cat]:
                    del category_items[cat]
                    category_names.remove(cat)
            cat_idx += 1

        return result[:top_n]

    def __repr__(self) -> str:
        """返回策略的字符串表示"""
        status = "已初始化" if self.is_fitted else "未初始化"
        return (f"{self.__class__.__name__}(status={status}, scenario={self.scenario}, "
                f"n_users={len(self.historical_user_ids)}, n_items={len(self.historical_item_ids)})")


import math
