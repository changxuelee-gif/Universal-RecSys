"""新内容冷启动策略模块

解决新物品冷启动问题：当新商品/新资讯/新视频刚上线时，缺乏交互数据，
协同过滤等算法无法有效推荐，需要专门的策略让新内容获得曝光机会并收集反馈。

本模块实现四种新内容冷启动策略：

策略1：基于内容属性的相似内容匹配（Content-based Matching）
- 原理：提取新内容的属性（类目/主题、价格区间、标签、作者等级等）
- 实现：基于属性匹配找到相似的老内容，把新内容投放给喜欢相似内容的用户群体
- 优势：利用已有内容的用户偏好，精准度较高

策略2：基于文本语义的向量相似（Semantic Vector Similarity）
- 原理：如果新内容有标题/描述，通过DSSM物品塔生成物品向量
- 实现：使用向量相似度找到语义相似的内容，通过相似内容找到目标用户
- 优势：能捕捉语义层面的相似性，不受属性标签限制

策略3：Bandit探索流量分配（EE问题解决）
- 原理：使用UCB/Thompson Sampling算法平衡探索与利用
- 实现：
  * UCB: score = mean_reward + c * sqrt(ln(t) / n_i)
  * Thompson Sampling: 基于Beta(alpha, beta)分布采样
- 优势：根据实时反馈动态调整流量分配，好内容获得更多曝光
- 随时间根据真实交互数据更新（点击更新alpha，未点击更新beta）

策略4：分阶段流量扶持（Phased Traffic Boost）
- 冷启动期(0-100曝光)：随机小流量曝光，收集初始数据
- 观察期(100-1000曝光)：根据初期CTR调整流量，好内容加大曝光
- 成长期(1000+曝光)：交给正常推荐模型排序

支持电商/资讯/视频三个场景的差异化配置。
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from ..utils import get_logger
from .bandit import BaseBandit, ThompsonSampling, UCB1, create_bandit
from .base_coldstart import BaseColdStartStrategy, RecommendationResult

logger = get_logger(__name__)


class NewItemColdStart(BaseColdStartStrategy):
    """新内容冷启动策略实现

    针对新商品/新资讯/新视频的冷启动推荐策略，融合内容属性匹配、
    向量相似、Bandit探索、分阶段流量扶持四种策略，让新内容获得合理曝光。

    Attributes:
        item_attributes (Dict[Any, Dict[str, Any]]): 物品属性字典
        category_to_items (Dict[str, List[Any]]): 类目到物品的映射
        tag_to_items (Dict[str, List[Any]]): 标签到物品的映射
        item_to_category (Dict[Any, str]): 物品到类目的映射
        similar_items_cache (Dict[Any, List[Tuple[Any, float]]]): 相似物品缓存
        item_bandits (Dict[Any, BaseBandit]): 物品Bandit实例
        new_item_stats (Dict[Any, Dict[str, Any]]): 新物品统计信息
        item_vectors (Optional[Dict[Any, np.ndarray]]): 物品向量字典（可选）
        bandit_algorithm (str): Bandit算法类型
        phase_thresholds (Dict[str, int]): 各阶段曝光阈值
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化新内容冷启动策略

        Args:
            config: 配置参数字典，支持以下配置项：
                - scenario: 业务场景，'ecommerce'/'news'/'video'
                - new_item_hours: 新物品判定时间阈值（小时），默认24
                - min_item_exposures: 新物品最小曝光数阈值，默认100
                - bandit_algorithm: Bandit算法，'ucb1'/'thompson'，默认'thompson'
                - cold_start_exposure_threshold: 冷启动期曝光阈值，默认100
                - observation_exposure_threshold: 观察期曝光阈值，默认1000
                - content_match_ratio: 内容属性匹配比例，默认0.3
                - vector_match_ratio: 向量相似匹配比例，默认0.2
                - bandit_ratio: Bandit探索比例，默认0.3
                - random_explore_ratio: 随机探索比例，默认0.2
                - category_col: 类目列名，默认'category'
                - tags_col: 标签列名，默认'tags'
                - enable_vector_search: 是否启用向量相似，默认False
        """
        default_config = {
            'scenario': 'ecommerce',
            'new_item_hours': 24,
            'min_item_exposures': 100,
            'bandit_algorithm': 'thompson',
            'cold_start_exposure_threshold': 100,
            'observation_exposure_threshold': 1000,
            'content_match_ratio': 0.3,
            'vector_match_ratio': 0.2,
            'bandit_ratio': 0.3,
            'random_explore_ratio': 0.2,
            'category_col': 'category',
            'tags_col': 'tags',
            'enable_vector_search': False,
            'price_bins': [0, 50, 100, 200, 500, 1000, float('inf')]
        }

        if config is not None:
            merged_config = default_config.copy()
            merged_config.update(config)
            config = merged_config
        else:
            config = default_config

        super().__init__(config)

        self.item_attributes: Dict[Any, Dict[str, Any]] = {}
        self.category_to_items: Dict[str, List[Any]] = defaultdict(list)
        self.tag_to_items: Dict[str, List[Any]] = defaultdict(list)
        self.item_to_category: Dict[Any, str] = {}
        self.similar_items_cache: Dict[Any, List[Tuple[Any, float]]] = {}
        self.item_bandits: Dict[Any, BaseBandit] = {}
        self.new_item_stats: Dict[Any, Dict[str, Any]] = {}
        self.item_vectors: Optional[Dict[Any, np.ndarray]] = None

        self.bandit_algorithm: str = self.config['bandit_algorithm']
        self.phase_thresholds: Dict[str, int] = {
            'cold_start': self.config['cold_start_exposure_threshold'],
            'observation': self.config['observation_exposure_threshold']
        }

        self.category_col: str = self.config['category_col']
        self.tags_col: str = self.config['tags_col']

        logger.info(f"新内容冷启动策略初始化完成，Bandit算法: {self.bandit_algorithm}")

    def is_cold_start(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """判断是否为新内容冷启动场景

        判定规则（满足任一即可）：
        1. 物品ID不在历史物品集合中
        2. 物品曝光次数低于阈值（默认<100次）
        3. 发布时间在阈值内（默认24小时内）

        Args:
            user_id: 用户ID（不使用）
            item_id: 物品ID
            context: 上下文信息

        Returns:
            bool: True表示需要新内容冷启动
        """
        if item_id is None:
            return False
        return self._is_new_item(item_id, context)

    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        recall_models: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> 'NewItemColdStart':
        """训练/拟合新内容冷启动策略

        准备以下数据：
        1. 基础统计信息
        2. 物品属性索引（类目、标签等）
        3. 初始化Bandit算法（如需要）
        4. 尝试从DSSM模型获取物品向量（如可用）

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 用户行为数据
            recall_models: 召回模型字典，可包含dssm模型用于获取向量
            config: 额外配置

        Returns:
            self: 返回自身，支持链式调用
        """
        if config is not None:
            self.config.update(config)

        logger.info("开始拟合新内容冷启动策略...")

        self._build_basic_stats(users_df, items_df, behaviors_df)
        self.recall_models = recall_models

        self._build_item_indices(items_df)

        if recall_models is not None and 'dssm' in recall_models:
            self._load_item_vectors(recall_models['dssm'])

        self.is_fitted = True
        logger.info("新内容冷启动策略拟合完成")
        return self

    def _build_item_indices(self, items_df: pd.DataFrame) -> None:
        """构建物品索引

        建立类目、标签等属性到物品的倒排索引，用于快速查找相似物品。

        Args:
            items_df: 物品数据
        """
        if items_df is None:
            return

        self.item_attributes = {}
        self.category_to_items = defaultdict(list)
        self.tag_to_items = defaultdict(list)
        self.item_to_category = {}

        for _, item in items_df.iterrows():
            item_id = item['item_id']
            attrs = {}

            if self.category_col in item and pd.notna(item[self.category_col]):
                category = str(item[self.category_col])
                attrs['category'] = category
                self.category_to_items[category].append(item_id)
                self.item_to_category[item_id] = category

            if 'price' in item and pd.notna(item.get('price')):
                try:
                    price = float(item['price'])
                    attrs['price'] = price
                    attrs['price_bin'] = self._get_price_bin(price)
                except (TypeError, ValueError):
                    pass

            if self.tags_col in item and pd.notna(item.get(self.tags_col)):
                tags = item[self.tags_col]
                if isinstance(tags, str):
                    tags = [t.strip() for t in tags.split(',') if t.strip()]
                elif isinstance(tags, list):
                    tags = [str(t) for t in tags]
                else:
                    tags = []
                attrs['tags'] = tags
                for tag in tags:
                    self.tag_to_items[tag].append(item_id)

            if 'author_level' in item and pd.notna(item.get('author_level')):
                attrs['author_level'] = item['author_level']

            self.item_attributes[item_id] = attrs

        logger.info(f"物品索引构建完成: {len(self.category_to_items)}个类目, "
                    f"{len(self.tag_to_items)}个标签")

    def _get_price_bin(self, price: float) -> str:
        """获取价格区间标签

        Args:
            price: 价格

        Returns:
            价格区间标签，如"0-50"、"50-100"等
        """
        bins = self.config.get('price_bins', [0, 50, 100, 200, 500, 1000, float('inf')])
        for i in range(len(bins) - 1):
            if bins[i] <= price < bins[i + 1]:
                return f"{bins[i]}-{bins[i + 1]}"
        return f"{bins[-2]}+"

    def _load_item_vectors(self, dssm_model: Any) -> None:
        """从DSSM模型加载物品向量

        尝试从DSSM模型中提取物品塔的向量表示，用于语义相似匹配。

        Args:
            dssm_model: DSSM模型实例
        """
        try:
            if hasattr(dssm_model, 'get_item_embeddings'):
                self.item_vectors = dssm_model.get_item_embeddings()
                logger.info(f"从DSSM模型加载物品向量成功，共{len(self.item_vectors)}个向量")
            else:
                logger.warning("DSSM模型不支持get_item_embeddings方法，跳过向量加载")
        except Exception as e:
            logger.warning(f"加载物品向量失败: {e}")
            self.item_vectors = None

    def get_recommendations(
        self,
        user_id: Optional[Any] = None,
        item_id: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        top_n: int = 20
    ) -> List[RecommendationResult]:
        """获取新内容冷启动推荐

        新内容冷启动主要用于：
        1. 当需要给新物品找到目标用户时（推荐新物品）
        2. 作为探索流量，混入正常推荐结果中

        推荐策略融合：
        1. 基于内容属性匹配相似用户喜欢的物品
        2. 向量语义相似推荐
        3. Bandit选择有潜力的新物品
        4. 分阶段流量调整

        Args:
            user_id: 用户ID（可选，用于给特定用户推荐新物品）
            item_id: 物品ID（可选，用于推广特定新物品）
            context: 上下文信息
            top_n: 返回推荐数量

        Returns:
            推荐结果列表
        """
        if not self.is_fitted:
            logger.warning("策略未拟合，返回空列表")
            return []

        context = context or {}

        if item_id is not None and self.is_cold_start(item_id=item_id, context=context):
            return self._get_recommendations_for_new_item(item_id, user_id, context, top_n)

        return self._get_exploration_recommendations(user_id, context, top_n)

    def _get_recommendations_for_new_item(
        self,
        new_item_id: Any,
        target_user_id: Optional[Any],
        context: Dict[str, Any],
        top_n: int
    ) -> List[RecommendationResult]:
        """为特定新物品生成推荐（找到可能喜欢它的用户/搭配物品）

        主要用于：
        - 新物品推广时的lookalike受众扩展
        - 新物品的相似物品搭配推荐

        Args:
            new_item_id: 新物品ID
            target_user_id: 目标用户ID（可选）
            context: 上下文
            top_n: 返回数量

        Returns:
            推荐结果列表
        """
        results: List[RecommendationResult] = []

        similar_old_items = self._find_similar_items_by_attributes(new_item_id, top_n * 2)

        for similar_id, sim_score in similar_old_items:
            score = 0.8 * sim_score
            results.append((similar_id, score, "新物品相似内容"))

        if self.item_vectors is not None:
            vector_similar = self._find_similar_items_by_vector(new_item_id, top_n)
            for similar_id, sim_score in vector_similar:
                if similar_id not in [r[0] for r in results]:
                    results.append((similar_id, 0.7 * sim_score, "新物品语义相似"))

        results = sorted(results, key=lambda x: x[1], reverse=True)[:top_n]
        return results

    def _get_exploration_recommendations(
        self,
        user_id: Optional[Any],
        context: Dict[str, Any],
        top_n: int
    ) -> List[RecommendationResult]:
        """获取新物品探索推荐（用于EE流量）

        从新物品池中选择有潜力的物品进行曝光探索。

        Args:
            user_id: 用户ID
            context: 上下文
            top_n: 返回数量

        Returns:
            推荐结果列表
        """
        results: List[RecommendationResult] = []
        used_items: set = set()

        new_items = self._get_cold_start_items()
        if not new_items:
            return results

        bandit = self._get_or_create_bandit(new_items)

        n_content = int(top_n * self.config.get('content_match_ratio', 0.3))
        n_bandit = int(top_n * self.config.get('bandit_ratio', 0.3))
        n_vector = int(top_n * self.config.get('vector_match_ratio', 0.2))
        n_random = top_n - n_content - n_bandit - n_vector

        if user_id is not None and self.behaviors_df is not None:
            user_history = self.behaviors_df[self.behaviors_df['user_id'] == user_id]
            if not user_history.empty:
                user_categories = set()
                for _, hist in user_history.iterrows():
                    cat = self.item_to_category.get(hist['item_id'])
                    if cat:
                        user_categories.add(cat)

                content_matches = self._content_based_explore(user_categories, new_items, n_content * 2)
                for item_id, score in content_matches:
                    if len([r for r in results if r[2] == "内容匹配探索"]) >= n_content:
                        break
                    if item_id not in used_items:
                        results.append((item_id, score, "内容匹配探索"))
                        used_items.add(item_id)

        for _ in range(n_bandit * 2):
            if len([r for r in results if r[2] == "Bandit探索"]) >= n_bandit:
                break
            try:
                selected_arm = bandit.select_arm()
                if selected_arm not in used_items and selected_arm in new_items:
                    phase = self._get_item_phase(selected_arm)
                    base_score = 0.6
                    if phase == 'observation':
                        base_score = 0.7
                    results.append((selected_arm, base_score, "Bandit探索"))
                    used_items.add(selected_arm)
            except Exception as e:
                logger.debug(f"Bandit选择失败: {e}")
                break

        random_new_items = list(new_items - used_items)
        np.random.shuffle(random_new_items)
        for item_id in random_new_items[:n_random * 2]:
            if len([r for r in results if r[2] == "随机探索"]) >= n_random:
                break
            if item_id not in used_items:
                results.append((item_id, 0.4, "随机探索"))
                used_items.add(item_id)

        results = results[:top_n]
        return results

    def _get_cold_start_items(self) -> Set[Any]:
        """获取当前处于冷启动期的物品集合

        Returns:
            冷启动物品ID集合
        """
        cold_items: Set[Any] = set()
        now = datetime.now()

        for item_id in self.historical_item_ids:
            stats = self._get_or_init_item_stats(item_id)
            exposures = stats.get('exposures', 0)
            threshold = self.phase_thresholds['observation']

            if exposures < threshold:
                cold_items.add(item_id)

        return cold_items

    def _get_or_init_item_stats(self, item_id: Any) -> Dict[str, Any]:
        """获取或初始化物品统计信息

        Args:
            item_id: 物品ID

        Returns:
            物品统计信息字典
        """
        if item_id not in self.new_item_stats:
            exposures = self.item_exposure_count.get(item_id, 0)
            clicks = 0
            self.new_item_stats[item_id] = {
                'exposures': exposures,
                'clicks': clicks,
                'ctr': clicks / exposures if exposures > 0 else 0.0,
                'create_time': datetime.now()
            }
        return self.new_item_stats[item_id]

    def _get_item_phase(self, item_id: Any) -> str:
        """获取物品当前所处的冷启动阶段

        阶段划分：
        - cold_start: 0-100曝光，冷启动期，随机小流量
        - observation: 100-1000曝光，观察期，根据CTR调整流量
        - growth: 1000+曝光，成长期，交给正常模型

        Args:
            item_id: 物品ID

        Returns:
            阶段标签
        """
        stats = self._get_or_init_item_stats(item_id)
        exposures = stats.get('exposures', 0)

        if exposures < self.phase_thresholds['cold_start']:
            return 'cold_start'
        elif exposures < self.phase_thresholds['observation']:
            return 'observation'
        else:
            return 'growth'

    def _get_or_create_bandit(self, item_ids: Set[Any]) -> BaseBandit:
        """获取或创建Bandit实例

        使用物品ID作为arm，管理新物品的探索流量分配。

        Args:
            item_ids: 物品ID集合

        Returns:
            Bandit算法实例
        """
        if not hasattr(self, '_bandit_instance') or self._bandit_instance is None:
            self._bandit_instance = create_bandit(self.bandit_algorithm, arm_ids=list(item_ids))
        else:
            for item_id in item_ids:
                if item_id not in self._bandit_instance.arm_stats:
                    self._bandit_instance.add_arm(item_id)
        return self._bandit_instance

    def _find_similar_items_by_attributes(
        self,
        item_id: Any,
        top_n: int = 20
    ) -> List[Tuple[Any, float]]:
        """基于内容属性查找相似物品

        相似度计算：
        - 同类目：+0.5分
        - 相同标签：每个+0.1分
        - 同价格区间：+0.2分
        - 同作者等级：+0.2分

        Args:
            item_id: 物品ID
            top_n: 返回数量

        Returns:
            相似物品列表，(item_id, similarity_score)元组
        """
        if item_id in self.similar_items_cache:
            return self.similar_items_cache[item_id][:top_n]

        if item_id not in self.item_attributes:
            new_attrs = self._extract_new_item_attributes(item_id)
            if new_attrs is None:
                return []
        else:
            new_attrs = self.item_attributes[item_id]

        candidate_scores: Dict[Any, float] = defaultdict(float)

        new_category = new_attrs.get('category')
        if new_category and new_category in self.category_to_items:
            for cid in self.category_to_items[new_category]:
                if cid != item_id:
                    candidate_scores[cid] += 0.5

        new_tags = new_attrs.get('tags', [])
        for tag in new_tags:
            if tag in self.tag_to_items:
                for tid in self.tag_to_items[tag]:
                    if tid != item_id:
                        candidate_scores[tid] += 0.1

        new_price_bin = new_attrs.get('price_bin')
        if new_price_bin:
            for aid, attrs in self.item_attributes.items():
                if aid != item_id and attrs.get('price_bin') == new_price_bin:
                    candidate_scores[aid] += 0.2

        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        max_score = max([s for _, s in sorted_candidates]) if sorted_candidates else 1.0
        if max_score > 0:
            normalized = [(iid, s / max_score) for iid, s in sorted_candidates]
        else:
            normalized = sorted_candidates

        self.similar_items_cache[item_id] = normalized
        return normalized[:top_n]

    def _extract_new_item_attributes(self, item_id: Any) -> Optional[Dict[str, Any]]:
        """提取新物品的属性（如果物品不在索引中）

        当item_id是一个全新的物品（不在历史数据中）时，尝试从context或items_df中提取属性。

        Args:
            item_id: 物品ID

        Returns:
            属性字典或None
        """
        if self.items_df is not None and 'item_id' in self.items_df.columns:
            item_row = self.items_df[self.items_df['item_id'] == item_id]
            if not item_row.empty:
                row = item_row.iloc[0]
                attrs = {}
                if self.category_col in row and pd.notna(row[self.category_col]):
                    attrs['category'] = str(row[self.category_col])
                if 'price' in row and pd.notna(row.get('price')):
                    try:
                        price = float(row['price'])
                        attrs['price'] = price
                        attrs['price_bin'] = self._get_price_bin(price)
                    except (TypeError, ValueError):
                        pass
                return attrs
        return None

    def _find_similar_items_by_vector(
        self,
        item_id: Any,
        top_n: int = 20
    ) -> List[Tuple[Any, float]]:
        """基于向量相似度查找相似物品

        使用余弦相似度计算物品向量之间的相似性。

        Args:
            item_id: 物品ID
            top_n: 返回数量

        Returns:
            相似物品列表
        """
        if self.item_vectors is None:
            return []

        if item_id not in self.item_vectors:
            return []

        query_vec = self.item_vectors[item_id]
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return []

        similarities = []
        for other_id, other_vec in self.item_vectors.items():
            if other_id == item_id:
                continue
            other_norm = np.linalg.norm(other_vec)
            if other_norm == 0:
                continue
            cos_sim = np.dot(query_vec, other_vec) / (query_norm * other_norm)
            similarities.append((other_id, float(cos_sim)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

    def _content_based_explore(
        self,
        user_categories: Set[str],
        new_items: Set[Any],
        n: int
    ) -> List[Tuple[Any, float]]:
        """基于内容的探索推荐

        从用户喜欢的类目中选择新物品进行探索。

        Args:
            user_categories: 用户偏好的类目集合
            new_items: 新物品集合
            n: 返回数量

        Returns:
            推荐列表
        """
        candidates = []
        for item_id in new_items:
            cat = self.item_to_category.get(item_id)
            if cat in user_categories:
                score = 0.7
                stats = self._get_or_init_item_stats(item_id)
                if stats['exposures'] > 0:
                    score = min(0.9, 0.5 + stats['ctr'] * 2)
                candidates.append((item_id, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:n]

    def record_feedback(self, item_id: Any, reward: float) -> None:
        """记录物品反馈，更新Bandit统计

        当物品获得曝光和点击/转化时调用此方法，更新Bandit参数，
        让算法动态调整流量分配。

        Args:
            item_id: 物品ID
            reward: 回报值，1为正反馈（点击/转化），0为负反馈
        """
        stats = self._get_or_init_item_stats(item_id)
        stats['exposures'] += 1
        if reward >= 0.5:
            stats['clicks'] += 1
        stats['ctr'] = stats['clicks'] / stats['exposures']

        if hasattr(self, '_bandit_instance') and self._bandit_instance is not None:
            if item_id not in self._bandit_instance.arm_stats:
                self._bandit_instance.add_arm(item_id)
            self._bandit_instance.update(item_id, reward)

        logger.debug(f"记录物品反馈: item={item_id}, reward={reward}, "
                     f"exposures={stats['exposures']}, ctr={stats['ctr']:.4f}")

    def _get_model_params(self) -> Dict[str, Any]:
        """获取需要保存的模型参数

        Returns:
            模型参数字典
        """
        bandit_params = None
        if hasattr(self, '_bandit_instance') and self._bandit_instance is not None:
            bandit_params = {
                'algorithm': self.bandit_algorithm,
                'n_arms': self._bandit_instance.n_arms,
                'arm_stats': self._bandit_instance.arm_stats,
                'total_pulls': self._bandit_instance.total_pulls
            }

        return {
            'item_attributes': self.item_attributes,
            'similar_items_cache': self.similar_items_cache,
            'new_item_stats': self.new_item_stats,
            'bandit_algorithm': self.bandit_algorithm,
            'phase_thresholds': self.phase_thresholds,
            'bandit_params': bandit_params
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        Args:
            params: 模型参数字典
        """
        self.item_attributes = params.get('item_attributes', {})
        self.similar_items_cache = params.get('similar_items_cache', {})
        self.new_item_stats = params.get('new_item_stats', {})
        self.bandit_algorithm = params.get('bandit_algorithm', self.bandit_algorithm)
        self.phase_thresholds = params.get('phase_thresholds', self.phase_thresholds)

        bandit_params = params.get('bandit_params')
        if bandit_params is not None:
            self._bandit_instance = create_bandit(bandit_params['algorithm'])
            self._bandit_instance.arm_stats = bandit_params['arm_stats']
            self._bandit_instance.n_arms = bandit_params['n_arms']
            self._bandit_instance.total_pulls = bandit_params['total_pulls']
            self._bandit_instance.is_initialized = True
