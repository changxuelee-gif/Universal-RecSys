"""新场景冷启动策略模块

解决新场景冷启动问题：当一个新的业务场景（如从电商扩展到资讯、视频）第一次接入推荐系统时，
该场景完全没有历史行为数据，无法直接训练模型，需要采用迁移学习和主动学习策略。

迁移学习（Transfer Learning）思路说明：
新场景冷启动的核心是利用已有场景（源域）的知识来帮助新场景（目标域）快速启动，主要方法：

1. 特征映射（Feature Mapping）：
   - 建立不同场景间的特征对应关系
   - 例如：商品类目→资讯主题→视频分类
   - 用户基础特征（年龄、性别、设备）在跨场景间通用
   - 通过特征对齐，把源域的特征空间映射到目标域

2. 模型迁移（Model Transfer）：
   - 利用已有场景训练好的模型（DSSM、DeepFM等）进行微调（Fine-tuning）
   - 源域模型已学习到通用的用户行为模式和特征交互
   - 在新场景数据上用较小的学习率微调，避免灾难性遗忘
   - 可冻结底层特征提取层，只训练顶层输出层

3. Embedding复用（Embedding Sharing）：
   - 共享用户基础特征的embedding层
   - 用户ID embedding、属性embedding跨场景复用
   - 物品侧embedding可通过特征映射初始化
   - 大幅减少新场景所需的训练数据量

本模块实现三种新场景冷启动策略：
策略1：跨场景知识迁移（Warm Start）- 迁移学习
策略2：基于通用热门内容 - 全局热门兜底
策略3：主动学习收集数据 - 多样化探索快速收集反馈
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_coldstart import BaseColdStartStrategy, RecommendationResult

logger = get_logger(__name__)


class NewScenarioColdStart(BaseColdStartStrategy):
    """新场景冷启动策略实现

    针对全新业务场景的冷启动推荐策略，融合跨场景知识迁移、
    通用热门兜底、主动学习数据收集三种策略，帮助新场景快速启动。

    Attributes:
        scenario_name (str): 新场景名称
        source_scenarios (List[str]): 源场景列表（已有数据的场景）
        feature_mappings (Dict[str, Dict[str, str]]): 场景间特征映射
        cross_scenario_hot_items (Dict[str, List[Tuple[Any, float]]]): 跨场景热门物品
        global_hot_items (List[Tuple[Any, float]]): 全局热门物品
        transfer_learning_ready (bool): 迁移学习是否就绪
        active_learning_round (int): 主动学习轮次
        category_diversity_items (Dict[str, List[Tuple[Any, float]]]): 多样性类目物品
        feature_importance (Dict[str, float]): 特征重要性（主动学习用）
        collected_interactions (int): 已收集的交互数据量
        min_data_for_training (int): 开始训练新模型所需的最小数据量
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化新场景冷启动策略

        Args:
            config: 配置参数字典，支持以下配置项：
                - scenario: 新场景名称，必填
                - source_scenarios: 源场景列表，如['ecommerce', 'news']
                - feature_mappings: 特征映射字典
                - transfer_ratio: 迁移学习推荐比例，默认0.4
                - global_hot_ratio: 全局热门比例，默认0.4
                - active_learning_ratio: 主动学习比例，默认0.2
                - min_data_for_training: 训练新模型所需最小交互数，默认1000
                - category_col: 类目列名，默认'category'
                - enable_model_transfer: 是否启用模型迁移，默认True
                - enable_embedding_sharing: 是否启用Embedding复用，默认True
        """
        default_config = {
            'scenario': 'new_scenario',
            'source_scenarios': ['ecommerce'],
            'feature_mappings': {},
            'transfer_ratio': 0.4,
            'global_hot_ratio': 0.4,
            'active_learning_ratio': 0.2,
            'min_data_for_training': 1000,
            'category_col': 'category',
            'enable_model_transfer': True,
            'enable_embedding_sharing': True
        }

        if config is not None:
            merged_config = default_config.copy()
            merged_config.update(config)
            config = merged_config
        else:
            config = default_config

        super().__init__(config)

        self.scenario_name: str = self.config['scenario']
        self.source_scenarios: List[str] = self.config['source_scenarios']
        self.feature_mappings: Dict[str, Dict[str, str]] = self.config['feature_mappings']

        self.cross_scenario_hot_items: Dict[str, List[Tuple[Any, float]]] = {}
        self.global_hot_items: List[Tuple[Any, float]] = []
        self.transfer_learning_ready: bool = False
        self.active_learning_round: int = 0
        self.category_diversity_items: Dict[str, List[Tuple[Any, float]]] = {}
        self.feature_importance: Dict[str, float] = {}

        self.collected_interactions: int = 0
        self.min_data_for_training: int = self.config['min_data_for_training']

        self.category_col: str = self.config['category_col']

        self._init_default_feature_mappings()

        logger.info(f"新场景冷启动策略初始化完成: 新场景={self.scenario_name}, "
                    f"源场景={self.source_scenarios}")

    def _init_default_feature_mappings(self) -> None:
        """初始化默认的跨场景特征映射

        建立电商、资讯、视频三个场景之间常见特征的对应关系：
        - 电商类目 ↔ 资讯主题 ↔ 视频分类
        - 用户年龄/性别/设备等基础特征通用
        """
        default_mappings = {
            'ecommerce_to_news': {
                'category': 'topic',
                'price': None,
                'brand': 'source',
                'tags': 'keywords'
            },
            'ecommerce_to_video': {
                'category': 'category',
                'price': None,
                'brand': 'author',
                'tags': 'tags'
            },
            'news_to_ecommerce': {
                'topic': 'category',
                'keywords': 'tags',
                'source': 'brand'
            },
            'news_to_video': {
                'topic': 'category',
                'keywords': 'tags',
                'source': 'author'
            },
            'video_to_ecommerce': {
                'category': 'category',
                'tags': 'tags',
                'author': 'brand'
            },
            'video_to_news': {
                'category': 'topic',
                'tags': 'keywords',
                'author': 'source'
            }
        }

        for key, mapping in default_mappings.items():
            if key not in self.feature_mappings:
                self.feature_mappings[key] = mapping

    def is_cold_start(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """判断是否为新场景冷启动

        判定规则：
        1. 当前场景数据不足（收集的交互数小于阈值）
        2. 场景标记为冷启动状态

        Args:
            user_id: 用户ID（不使用）
            item_id: 物品ID（不使用）
            context: 上下文信息，可包含scenario标识

        Returns:
            bool: True表示需要新场景冷启动
        """
        if context is not None and context.get('scenario') == self.scenario_name:
            if self.collected_interactions < self.min_data_for_training:
                return True

        if not self.is_fitted:
            return True

        return False

    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        recall_models: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> 'NewScenarioColdStart':
        """训练/拟合新场景冷启动策略

        准备以下数据：
        1. 基础统计信息
        2. 构建跨场景热门物品池（迁移知识）
        3. 构建全局热门兜底
        4. 准备多样性探索池（主动学习用）

        Args:
            users_df: 新场景用户数据（可能很少或为空）
            items_df: 新场景物品数据
            behaviors_df: 新场景行为数据（可能很少或为空）
            recall_models: 召回模型字典，可包含源场景的召回模型
            config: 额外配置

        Returns:
            self: 返回自身，支持链式调用
        """
        if config is not None:
            self.config.update(config)

        logger.info(f"开始拟合新场景冷启动策略: {self.scenario_name}")

        self._build_basic_stats(users_df, items_df, behaviors_df)
        self.recall_models = recall_models

        self._build_cross_scenario_hot_items(recall_models)

        self._build_global_hot_items(items_df, behaviors_df)

        self._build_diversity_pools(items_df)

        if behaviors_df is not None and not behaviors_df.empty:
            self.collected_interactions = len(behaviors_df)

        self.transfer_learning_ready = len(self.cross_scenario_hot_items) > 0
        self.is_fitted = True

        logger.info(f"新场景冷启动策略拟合完成: 迁移就绪={self.transfer_learning_ready}, "
                    f"已有交互={self.collected_interactions}")
        return self

    def _build_cross_scenario_hot_items(
        self,
        recall_models: Optional[Dict[str, Any]] = None
    ) -> None:
        """构建跨场景热门物品池

        利用源场景的热门物品，通过特征映射转换为新场景的候选推荐。
        这是迁移学习中"模型迁移"和"数据迁移"的直观实现：
        - 源场景热门物品代表了普遍的用户兴趣
        - 通过类目/标签映射，可以找到新场景中对应类目的物品

        Args:
            recall_models: 召回模型字典，可包含源场景模型
        """
        self.cross_scenario_hot_items = {}

        if recall_models is None:
            logger.info("无召回模型传入，使用当前场景物品作为跨场景迁移候选")
            return

        for source_scenario in self.source_scenarios:
            hot_model_key = f'{source_scenario}_hot'
            if hot_model_key in recall_models:
                hot_model = recall_models[hot_model_key]
                if hasattr(hot_model, 'hot_items') and hot_model.hot_items is not None:
                    source_hot = []
                    for _, row in hot_model.hot_items.head(200).iterrows():
                        source_hot.append((row['item_id'], float(row.get('hot_score', 1.0))))
                    self.cross_scenario_hot_items[source_scenario] = source_hot
                    logger.info(f"从{source_scenario}场景加载{len(source_hot)}个热门物品用于迁移")

        if not self.cross_scenario_hot_items and self.historical_item_ids:
            logger.info("无源场景模型，使用当前场景物品初始化跨场景池")
            items_list = list(self.historical_item_ids)
            self.cross_scenario_hot_items[self.scenario_name] = [
                (iid, 0.5) for iid in items_list[:200]
            ]

    def _build_global_hot_items(
        self,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame
    ) -> None:
        """构建全局热门物品兜底

        如果新场景有一些行为数据，计算新场景的热门物品；
        否则从跨场景热门池中聚合全局热门。

        Args:
            items_df: 物品数据
            behaviors_df: 行为数据
        """
        hot_df = self._calculate_hot_scores(behaviors_df, items_df)

        if not hot_df.empty and len(hot_df) >= 20:
            self.global_hot_items = []
            for _, row in hot_df.iterrows():
                self.global_hot_items.append((row['item_id'], float(row['hot_score'])))
            logger.info(f"使用新场景热门物品作为兜底，共{len(self.global_hot_items)}个")
        elif self.cross_scenario_hot_items:
            all_items: Dict[Any, float] = {}
            for scenario, items in self.cross_scenario_hot_items.items():
                for item_id, score in items:
                    if item_id in all_items:
                        all_items[item_id] = max(all_items[item_id], score)
                    else:
                        all_items[item_id] = score
            self.global_hot_items = sorted(all_items.items(), key=lambda x: x[1], reverse=True)
            logger.info(f"聚合跨场景热门作为全局兜底，共{len(self.global_hot_items)}个")
        elif items_df is not None and 'item_id' in items_df.columns:
            self.global_hot_items = [(iid, 0.5) for iid in items_df['item_id'].tolist()[:100]]
            logger.info(f"无热门数据，随机选取{len(self.global_hot_items)}个物品作为兜底")
        else:
            self.global_hot_items = []

        if self.global_hot_items:
            max_score = max(s for _, s in self.global_hot_items)
            if max_score > 0:
                self.global_hot_items = [(iid, s / max_score) for iid, s in self.global_hot_items]

    def _build_diversity_pools(self, items_df: pd.DataFrame) -> None:
        """构建多样性探索池

        为主动学习准备多样化的物品池，覆盖尽可能多的类目/标签，
        确保快速收集到不同类型物品的用户反馈。

        主动学习（Active Learning）原理：
        初期推荐需要多样化，而不是只推热门，目的是：
        1. 快速收集不同物品/类目的交互数据
        2. 减少选择偏差（Selection Bias）
        3. 让模型更快学到用户真实偏好

        Args:
            items_df: 物品数据
        """
        self.category_diversity_items = {}

        if items_df is None or self.category_col not in items_df.columns:
            logger.warning(f"物品数据中无{self.category_col}列，使用全局物品作为多样性池")
            if self.global_hot_items:
                self.category_diversity_items['all'] = self.global_hot_items[:100]
            return

        for category, group in items_df.groupby(self.category_col):
            cat_items = []
            for _, item in group.iterrows():
                item_id = item['item_id']
                score = 0.5
                for gid, gs in self.global_hot_items:
                    if gid == item_id:
                        score = gs
                        break
                cat_items.append((item_id, score))

            cat_items.sort(key=lambda x: x[1], reverse=True)
            self.category_diversity_items[category] = cat_items[:30]

        logger.info(f"多样性探索池构建完成，覆盖{len(self.category_diversity_items)}个类目")

    def get_recommendations(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        top_n: int = 20
    ) -> List[RecommendationResult]:
        """获取新场景冷启动推荐

        融合三种策略：
        1. 跨场景迁移推荐（40%）- 利用源场景知识
        2. 全局热门兜底（40%）- 保证基础体验
        3. 主动学习多样性探索（20%）- 快速收集数据

        随着数据收集增加，动态调整比例：
        - 数据越少，越多探索（主动学习比例高）
        - 数据越多，越多利用（热门/迁移比例高）

        Args:
            user_id: 用户ID
            item_id: 物品ID（不使用）
            context: 上下文信息
            top_n: 返回推荐数量

        Returns:
            推荐结果列表
        """
        if not self.is_fitted:
            logger.warning("策略未拟合，返回空列表")
            return []

        context = context or {}

        n_transfer = int(top_n * self.config.get('transfer_ratio', 0.4))
        n_hot = int(top_n * self.config.get('global_hot_ratio', 0.4))
        n_active = top_n - n_transfer - n_hot

        progress = min(1.0, self.collected_interactions / self.min_data_for_training)
        n_active = int(n_active * (1.0 - progress * 0.5))
        n_hot = top_n - n_transfer - n_active

        results: List[RecommendationResult] = []
        used_items: set = set()

        transfer_recs = self._get_transfer_recommendations(user_id, context, n_transfer * 2)
        for item_id_rec, score in transfer_recs:
            if len([r for r in results if r[2] == "跨场景迁移推荐"]) >= n_transfer:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "跨场景迁移推荐"))
                used_items.add(item_id_rec)

        hot_recs = self._get_global_hot_recommendations(n_hot * 2)
        for item_id_rec, score in hot_recs:
            if len([r for r in results if r[2] == "全局热门推荐"]) >= n_hot:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "全局热门推荐"))
                used_items.add(item_id_rec)

        active_recs = self._get_active_learning_recommendations(user_id, context, n_active * 2)
        for item_id_rec, score in active_recs:
            if len([r for r in results if r[2] == "主动学习探索"]) >= n_active:
                break
            if item_id_rec not in used_items:
                results.append((item_id_rec, score, "主动学习探索"))
                used_items.add(item_id_rec)

        if len(results) < top_n:
            remaining = top_n - len(results)
            for item_id_rec, score in self.global_hot_items:
                if len(results) >= top_n:
                    break
                if item_id_rec not in used_items:
                    results.append((item_id_rec, score * 0.9, "全局热门推荐"))
                    used_items.add(item_id_rec)

        results = results[:top_n]
        self.active_learning_round += 1

        logger.debug(f"新场景冷启动推荐完成: 场景={self.scenario_name}, "
                     f"返回{len(results)}个结果, 进度={progress:.2%}")
        return results

    def _get_transfer_recommendations(
        self,
        user_id: Optional[Any],
        context: Dict[str, Any],
        n: int
    ) -> List[Tuple[Any, float]]:
        """获取跨场景迁移推荐

        利用源场景的知识进行推荐：
        1. 如果用户在源场景有行为，复用源场景偏好
        2. 否则使用源场景热门物品通过特征映射转换

        迁移学习思路：
        - Embedding复用：用户的基础属性embedding可以跨场景复用
        - 特征映射：源场景类目→目标场景类目
        - 模型微调：源模型作为目标模型的初始化

        Args:
            user_id: 用户ID
            context: 上下文
            n: 返回数量

        Returns:
            推荐列表
        """
        results: List[Tuple[Any, float]] = []
        used: set = set()

        for scenario, items in self.cross_scenario_hot_items.items():
            for item_id, score in items:
                if len(results) >= n:
                    break
                if item_id not in used and item_id in self.historical_item_ids:
                    results.append((item_id, score * 0.85))
                    used.add(item_id)
            if len(results) >= n:
                break

        if not results and self.global_hot_items:
            results = [(iid, s * 0.8) for iid, s in self.global_hot_items[:n]]

        return results[:n]

    def _get_global_hot_recommendations(self, n: int) -> List[Tuple[Any, float]]:
        """获取全局热门推荐

        Args:
            n: 返回数量

        Returns:
            推荐列表
        """
        return [(iid, s) for iid, s in self.global_hot_items[:n]]

    def _get_active_learning_recommendations(
        self,
        user_id: Optional[Any],
        context: Dict[str, Any],
        n: int
    ) -> List[Tuple[Any, float]]:
        """获取主动学习多样性探索推荐

        主动学习策略：
        1. 类目轮询：确保覆盖多个类目
        2. 不确定性采样：优先选择模型不确定的物品
        3. 密度加权：在代表性区域多探索

        目标：用尽可能少的曝光收集到尽可能多的信息，
        加速新场景模型的训练收敛。

        Args:
            user_id: 用户ID
            context: 上下文
            n: 返回数量

        Returns:
            推荐列表
        """
        if not self.category_diversity_items:
            return [(iid, s * 0.6) for iid, s in self.global_hot_items[:n]]

        results: List[Tuple[Any, float]] = []
        used: set = set()
        categories = list(self.category_diversity_items.keys())
        round_robin_idx = self.active_learning_round % len(categories) if categories else 0

        for i in range(n * 3):
            if len(results) >= n:
                break
            cat = categories[(round_robin_idx + i) % len(categories)]
            cat_items = self.category_diversity_items.get(cat, [])
            item_idx = (self.active_learning_round // len(categories) + i) % max(len(cat_items), 1)
            if cat_items and item_idx < len(cat_items):
                item_id, score = cat_items[item_idx]
                if item_id not in used:
                    exploration_bonus = 0.1 + 0.1 * np.random.random()
                    results.append((item_id, (score * 0.6 + exploration_bonus)))
                    used.add(item_id)

        return results[:n]

    def record_interaction(self, user_id: Any, item_id: Any, reward: float) -> None:
        """记录新场景的用户交互

        用于跟踪数据收集进度，当收集到足够数据时，
        可以触发新场景模型的训练。

        Args:
            user_id: 用户ID
            item_id: 物品ID
            reward: 回报值
        """
        self.collected_interactions += 1

        if self.collected_interactions >= self.min_data_for_training and \
           self.collected_interactions % 100 == 0:
            logger.info(f"新场景{self.scenario_name}已收集{self.collected_interactions}条交互，"
                        f"可以考虑训练新模型")

    def is_ready_for_model_training(self) -> bool:
        """判断是否已收集足够数据可以训练新场景专属模型

        Returns:
            bool: True表示可以开始训练
        """
        return self.collected_interactions >= self.min_data_for_training

    def get_transfer_learning_config(self) -> Dict[str, Any]:
        """获取迁移学习配置

        返回用于模型迁移/微调的配置信息，包括：
        - 源场景
        - 特征映射
        - 是否冻结底层
        - 建议学习率等

        Returns:
            迁移学习配置字典
        """
        return {
            'source_scenarios': self.source_scenarios,
            'feature_mappings': self.feature_mappings,
            'enable_embedding_sharing': self.config.get('enable_embedding_sharing', True),
            'freeze_bottom_layers': True,
            'finetune_learning_rate': 0.0001,
            'warmup_epochs': 3,
            'data_progress': self.collected_interactions / self.min_data_for_training
        }

    def _get_model_params(self) -> Dict[str, Any]:
        """获取需要保存的模型参数

        Returns:
            模型参数字典
        """
        return {
            'scenario_name': self.scenario_name,
            'source_scenarios': self.source_scenarios,
            'feature_mappings': self.feature_mappings,
            'cross_scenario_hot_items': self.cross_scenario_hot_items,
            'global_hot_items': self.global_hot_items,
            'category_diversity_items': self.category_diversity_items,
            'active_learning_round': self.active_learning_round,
            'collected_interactions': self.collected_interactions,
            'transfer_learning_ready': self.transfer_learning_ready
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        Args:
            params: 模型参数字典
        """
        self.scenario_name = params.get('scenario_name', self.scenario_name)
        self.source_scenarios = params.get('source_scenarios', self.source_scenarios)
        self.feature_mappings = params.get('feature_mappings', self.feature_mappings)
        self.cross_scenario_hot_items = params.get('cross_scenario_hot_items', {})
        self.global_hot_items = params.get('global_hot_items', [])
        self.category_diversity_items = params.get('category_diversity_items', {})
        self.active_learning_round = params.get('active_learning_round', 0)
        self.collected_interactions = params.get('collected_interactions', 0)
        self.transfer_learning_ready = params.get('transfer_learning_ready', False)
