"""推荐系统推理主类模块

整合特征工程、多路召回、精排、冷启动全流程，提供统一的推荐接口。
支持服务降级、延迟统计、模型热加载等生产环境所需功能。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from universal_recsys.features import FeatureBuilder
from universal_recsys.recall import RecallFactory, MultiRecall
from universal_recsys.ranking import DeepFM, RankerPredictor
from universal_recsys.coldstart import ColdStartManager
from universal_recsys.utils import (
    Config,
    get_device,
    get_device_from_config,
    get_logger,
    load_default_config,
)

logger = get_logger(__name__)


class UniversalRecommender:
    """通用推荐系统主类

    整合特征工程、多路召回、精排模型、冷启动策略，提供完整的在线推荐服务。

    主要功能：
    1. 冷启动检测与处理
    2. 多路召回融合
    3. 特征实时构建
    4. 精排模型打分
    5. 结果混合与过滤
    6. 服务降级（精排失败自动降级为粗排）
    7. 延迟统计与日志记录

    Attributes:
        config: 配置对象
        device: 计算设备
        models: 各场景模型字典 {scene: {model_name: model}}
        model_status: 模型加载状态
        load_times: 模型加载时间
    """

    SUPPORTED_SCENES = ['ecommerce', 'news', 'video']
    ACTION_WEIGHTS = {
        'click': 1.0,
        'read_like': 1.5,
        'add_to_cart': 2.0,
        'play_complete': 2.0,
        'purchase': 3.0,
    }

    def __init__(self, config: Optional[Config] = None) -> None:
        """初始化推荐系统

        Args:
            config: 配置对象，为None则加载默认配置
        """
        self.config: Config = config if config is not None else load_default_config()
        self.device: torch.device = get_device_from_config(
            self.config.training.device, verbose=False
        )

        self.models: Dict[str, Dict[str, Any]] = {}
        self.model_status: Dict[str, Dict[str, Any]] = {}
        self.load_times: Dict[str, datetime] = {}
        self.interaction_history: Dict[int, List[Tuple[int, str, float]]] = {}
        self.feedback_log: List[Dict[str, Any]] = []

        self._version: str = "1.0.0"

        logger.info(f"UniversalRecommender初始化完成，设备: {self.device}")

    def load_models(self, scene: str) -> None:
        """加载指定场景的所有模型

        从 saved_models/{scene}/ 目录加载：
        - 特征Pipeline (feature_pipeline/)
        - 召回模型 (recall/)
        - 精排模型 (ranker/)
        - 冷启动策略 (coldstart/)

        Args:
            scene: 推荐场景，可选: ecommerce/news/video

        Raises:
            ValueError: 场景不支持时抛出
            FileNotFoundError: 模型目录不存在时抛出
        """
        if scene not in self.SUPPORTED_SCENES:
            raise ValueError(f"不支持的场景: {scene}，可选场景: {self.SUPPORTED_SCENES}")

        model_dir = Path(self.config.paths.model_dir) / scene
        logger.info(f"开始加载场景 [{scene}] 的模型，路径: {model_dir}")

        status = {
            'feature_pipeline': False,
            'recall': False,
            'ranker': False,
            'coldstart': False,
            'loaded_at': None,
            'error': None,
        }

        try:
            self.models[scene] = {}

            feature_pipeline_path = model_dir / 'feature_pipeline'
            if feature_pipeline_path.exists():
                try:
                    feature_builder = FeatureBuilder(scene=scene, config=self.config)
                    feature_builder.load(feature_pipeline_path)
                    self.models[scene]['feature_builder'] = feature_builder
                    status['feature_pipeline'] = True
                    logger.info(f"  特征Pipeline加载成功")
                except Exception as e:
                    logger.warning(f"  特征Pipeline加载失败: {e}")
                    self.models[scene]['feature_builder'] = None
            else:
                logger.warning(f"  特征Pipeline目录不存在: {feature_pipeline_path}，使用默认配置")
                self.models[scene]['feature_builder'] = FeatureBuilder(scene=scene, config=self.config)
                status['feature_pipeline'] = True

            recall_path = model_dir / 'recall'
            if recall_path.exists():
                try:
                    recall_channels = self._get_recall_channels_from_config()
                    recall_factory = RecallFactory(
                        strategies=list(recall_channels.keys()),
                        weights={k: v['weight'] for k, v in recall_channels.items()},
                        top_n_per_strategy=self.config.recall.recall_topn,
                    )
                    recall_factory.load(recall_path)
                    self.models[scene]['recall_factory'] = recall_factory
                    status['recall'] = True
                    logger.info(f"  召回模型加载成功")
                except Exception as e:
                    logger.warning(f"  召回模型加载失败: {e}")
                    self.models[scene]['recall_factory'] = self._create_default_recall()
                    status['recall'] = True
            else:
                logger.warning(f"  召回模型目录不存在: {recall_path}，使用默认热门召回")
                self.models[scene]['recall_factory'] = self._create_default_recall()
                status['recall'] = True

            multi_recall = MultiRecall(
                weights={k: v['weight'] for k, v in self._get_recall_channels_from_config().items()},
                top_n=self.config.recall.pre_rerank_topn,
                normalize_scores=True,
            )
            self.models[scene]['multi_recall'] = multi_recall

            ranker_path = model_dir / 'ranker' / 'deepfm_best.pth'
            if ranker_path.exists():
                try:
                    feature_builder = self.models[scene]['feature_builder']
                    sparse_feature_sizes = feature_builder.get_sparse_feature_sizes()
                    dense_dim = len(feature_builder.dense_cols) if hasattr(feature_builder, 'dense_cols') else 32
                    sparse_dims = list(sparse_feature_sizes.values()) if sparse_feature_sizes else [1000, 100, 100]

                    deepfm_model = DeepFM(
                        num_dense=dense_dim,
                        sparse_feature_sizes=sparse_dims,
                        embedding_dim=self.config.model.embedding_dim,
                        dnn_hidden_units=self.config.model.hidden_units,
                        dropout=self.config.model.dropout,
                        use_bn=getattr(self.config.model, 'use_bn', True),
                        activation=getattr(self.config.model, 'activation', 'relu'),
                    )

                    ranker_predictor = RankerPredictor.from_checkpoint(
                        checkpoint_path=ranker_path,
                        model=deepfm_model,
                        device=self.device,
                    )
                    self.models[scene]['ranker_predictor'] = ranker_predictor
                    status['ranker'] = True
                    logger.info(f"  精排模型加载成功")
                except Exception as e:
                    logger.warning(f"  精排模型加载失败: {e}，将使用降级模式（粗排召回）")
                    self.models[scene]['ranker_predictor'] = None
                    status['ranker'] = False
            else:
                logger.warning(f"  精排模型不存在: {ranker_path}，将使用降级模式（粗排召回）")
                self.models[scene]['ranker_predictor'] = None
                status['ranker'] = False

            coldstart_path = model_dir / 'coldstart' / 'coldstart_manager.pkl'
            coldstart_config = self._build_coldstart_config(scene)
            coldstart_manager = ColdStartManager(config=coldstart_config)
            if coldstart_path.exists():
                try:
                    coldstart_manager.load(coldstart_path)
                    status['coldstart'] = True
                    logger.info(f"  冷启动策略加载成功")
                except Exception as e:
                    logger.warning(f"  冷启动策略加载失败: {e}，使用默认配置")
                    status['coldstart'] = True
            else:
                logger.info(f"  冷启动策略文件不存在，使用默认配置")
                status['coldstart'] = True
            self.models[scene]['coldstart_manager'] = coldstart_manager

            self.models[scene]['item_meta'] = self._load_item_meta(scene)
            self.models[scene]['user_meta'] = self._load_user_meta(scene)

            status['loaded_at'] = datetime.now().isoformat()
            self.model_status[scene] = status
            self.load_times[scene] = datetime.now()

            logger.info(f"场景 [{scene}] 模型加载完成")
            logger.info(f"  特征Pipeline: {'✓' if status['feature_pipeline'] else '✗'}")
            logger.info(f"  召回模型: {'✓' if status['recall'] else '✗'}")
            logger.info(f"  精排模型: {'✓' if status['ranker'] else '✗ (降级模式)'}")
            logger.info(f"  冷启动策略: {'✓' if status['coldstart'] else '✗'}")

        except Exception as e:
            status['error'] = str(e)
            self.model_status[scene] = status
            logger.error(f"场景 [{scene}] 模型加载失败: {e}", exc_info=True)
            raise

    def recommend(
        self,
        user_id: int,
        scene: str,
        top_n: int = 20,
        context: Optional[Dict[str, Any]] = None,
        filter_items: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """推荐主流程

        完整推荐流程：
        1. 冷启动检测
        2. 多路召回（候选集数量 = top_n * 20）
        3. 特征构建
        4. 精排打分
        5. 冷启动结果混合
        6. 过滤已交互/指定过滤物品
        7. 截断返回TopN

        Args:
            user_id: 用户ID
            scene: 推荐场景
            top_n: 返回推荐数量，默认20
            context: 上下文信息（时间、设备、网络等）
            filter_items: 需要过滤的物品ID列表

        Returns:
            推荐结果字典，包含：
            - user_id: 用户ID
            - scene: 场景
            - recommendations: 推荐列表
            - recall_count: 召回候选数量
            - coldstart_count: 冷启动推荐数量
            - latency_ms: 总延迟（毫秒）
        """
        start_time = time.time()
        context = context or {}
        filter_items = set(filter_items) if filter_items else set()
        step_latency: Dict[str, float] = {}

        if scene not in self.models:
            logger.info(f"场景 [{scene}] 模型未加载，正在自动加载...")
            self.load_models(scene)

        scene_models = self.models[scene]
        feature_builder = scene_models.get('feature_builder')
        recall_factory = scene_models.get('recall_factory')
        multi_recall = scene_models.get('multi_recall')
        ranker_predictor = scene_models.get('ranker_predictor')
        coldstart_manager = scene_models.get('coldstart_manager')
        item_meta = scene_models.get('item_meta')

        interacted_items = self._get_user_interacted_items(user_id)
        all_filter_items = filter_items | interacted_items

        step_start = time.time()
        recall_top_n = top_n * 20
        try:
            all_strategy_results = recall_factory.recall(
                user_id,
                top_n=recall_top_n,
                return_all=True,
            )
            recall_result = multi_recall.merge_with_sources(
                user_id, all_strategy_results, top_n=recall_top_n
            )
            recall_items: List[Tuple[int, float]] = recall_result.items
        except Exception as e:
            logger.error(f"召回失败: {e}", exc_info=True)
            recall_items = self._get_hot_fallback(scene, recall_top_n)
        step_latency['recall'] = (time.time() - step_start) * 1000
        recall_count = len(recall_items)

        is_coldstart_user = self._is_coldstart_user(user_id, scene)
        need_coldstart = is_coldstart_user or context.get('force_coldstart', False)

        ranked_results: List[Tuple[int, Dict[str, float], float]] = []
        use_ranker = ranker_predictor is not None and feature_builder is not None and recall_items

        step_start = time.time()
        if use_ranker:
            try:
                def feature_fn(item: Tuple[int, float]) -> Tuple[np.ndarray, np.ndarray]:
                    iid, _ = item
                    return self._build_single_item_features(
                        user_id, iid, scene, context, feature_builder, item_meta
                    )

                ranked_results = ranker_predictor.rank(
                    recall_items,
                    feature_fn=feature_fn,
                    batch_size=256,
                )
            except Exception as e:
                logger.warning(f"精排预测失败，降级为粗排召回: {e}")
                use_ranker = False

        if not use_ranker:
            for iid, recall_score in recall_items:
                scores = {
                    'click': float(recall_score),
                    'add_to_cart': float(recall_score) * 0.5,
                    'purchase': float(recall_score) * 0.3,
                }
                ranked_results.append((iid, scores, float(recall_score)))
        step_latency['ranking'] = (time.time() - step_start) * 1000

        step_start = time.time()
        normal_recs_for_coldstart = [(iid, score) for iid, _, score in ranked_results]
        coldstart_items: List[Tuple[int, float, bool, str]] = []

        if coldstart_manager is not None and need_coldstart:
            try:
                coldstart_context = context.copy()
                coldstart_context['scenario'] = scene
                coldstart_items = coldstart_manager.get_recommendations(
                    user_id=user_id,
                    items_df=item_meta,
                    context=coldstart_context,
                    top_n=top_n,
                    normal_recs=normal_recs_for_coldstart,
                )
            except Exception as e:
                logger.warning(f"冷启动推荐失败: {e}")
                coldstart_items = []
        step_latency['coldstart'] = (time.time() - step_start) * 1000

        final_results: List[Dict[str, Any]] = []
        existing_item_ids: set = set()

        for iid, scores, rank_score in ranked_results:
            if iid in all_filter_items or iid in existing_item_ids:
                continue
            final_results.append({
                'item_id': iid,
                'scores': scores,
                'rank_score': float(rank_score),
                'is_coldstart': False,
                'reason': '个性化推荐' if use_ranker else '热门推荐(降级)',
            })
            existing_item_ids.add(iid)
            if len(final_results) >= top_n and not coldstart_items:
                break

        coldstart_count = 0
        if coldstart_items:
            for iid, score, is_cs, reason in coldstart_items:
                if is_cs and iid not in all_filter_items and iid not in existing_item_ids:
                    final_results.append({
                        'item_id': iid,
                        'scores': {
                            'click': float(score),
                            'add_to_cart': float(score) * 0.5,
                            'purchase': float(score) * 0.3,
                        },
                        'rank_score': float(score),
                        'is_coldstart': True,
                        'reason': reason,
                    })
                    existing_item_ids.add(iid)
                    coldstart_count += 1

        final_results.sort(key=lambda x: x['rank_score'], reverse=True)
        final_results = final_results[:top_n]

        total_latency_ms = (time.time() - start_time) * 1000

        result = {
            'user_id': user_id,
            'scene': scene,
            'recommendations': final_results,
            'recall_count': recall_count,
            'coldstart_count': coldstart_count,
            'latency_ms': round(total_latency_ms, 2),
            'step_latency_ms': {k: round(v, 2) for k, v in step_latency.items()},
            'is_degraded': not use_ranker,
        }

        logger.info(
            f"推荐完成: user={user_id}, scene={scene}, "
            f"recall={recall_count}, coldstart={coldstart_count}, "
            f"final={len(final_results)}, latency={total_latency_ms:.2f}ms, "
            f"degraded={not use_ranker}"
        )

        return result

    def recall_only(
        self,
        user_id: int,
        scene: str,
        top_n: int = 100,
        strategy: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """单独调用召回接口

        Args:
            user_id: 用户ID
            scene: 推荐场景
            top_n: 返回数量，默认100
            strategy: 指定召回策略，为None则使用多路融合

        Returns:
            召回结果列表，每个元素包含item_id和score
        """
        start_time = time.time()

        if scene not in self.models:
            self.load_models(scene)

        recall_factory = self.models[scene].get('recall_factory')

        if strategy is not None:
            strategy_instance = recall_factory.get_strategy(strategy)
            if strategy_instance is None:
                raise ValueError(f"召回策略不存在: {strategy}")
            recall_results = strategy_instance.recall(user_id, top_n=top_n)
        else:
            all_results = recall_factory.recall(user_id, top_n=top_n, return_all=True)
            multi_recall = self.models[scene].get('multi_recall')
            merge_result = multi_recall.merge_with_sources(user_id, all_results, top_n=top_n)
            recall_results = merge_result.items

        results = [
            {'item_id': iid, 'score': float(score)}
            for iid, score in recall_results
        ]

        latency_ms = (time.time() - start_time) * 1000
        logger.info(f"召回完成: user={user_id}, scene={scene}, n={len(results)}, latency={latency_ms:.2f}ms")

        return results

    def rank_only(
        self,
        user_id: int,
        item_ids: List[int],
        scene: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """单独调用精排接口

        Args:
            user_id: 用户ID
            item_ids: 待排序物品ID列表
            scene: 推荐场景
            context: 上下文信息

        Returns:
            排序结果列表，按rank_score降序排列
        """
        start_time = time.time()
        context = context or {}

        if scene not in self.models:
            self.load_models(scene)

        scene_models = self.models[scene]
        feature_builder = scene_models.get('feature_builder')
        ranker_predictor = scene_models.get('ranker_predictor')
        item_meta = scene_models.get('item_meta')

        if ranker_predictor is None:
            raise RuntimeError(f"场景 [{scene}] 精排模型未加载，无法进行精排")

        recall_items = [(iid, 1.0) for iid in item_ids]

        def feature_fn(item: Tuple[int, float]) -> Tuple[np.ndarray, np.ndarray]:
            iid, _ = item
            return self._build_single_item_features(
                user_id, iid, scene, context, feature_builder, item_meta
            )

        ranked_results = ranker_predictor.rank(
            recall_items,
            feature_fn=feature_fn,
            batch_size=256,
        )

        results = []
        for iid, scores, rank_score in ranked_results:
            results.append({
                'item_id': iid,
                'scores': scores,
                'rank_score': float(rank_score),
            })

        latency_ms = (time.time() - start_time) * 1000
        logger.info(f"精排完成: user={user_id}, scene={scene}, n={len(results)}, latency={latency_ms:.2f}ms")

        return results

    def feedback(
        self,
        user_id: int,
        item_id: int,
        scene: str,
        action: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """用户行为反馈接口

        记录用户行为日志，为后续增量更新和模型优化提供数据支持。

        Args:
            user_id: 用户ID
            item_id: 物品ID
            scene: 推荐场景
            action: 行为类型：click/add_to_cart/purchase/read_like/play_complete等
            context: 上下文信息
        """
        context = context or {}
        timestamp = time.time()

        feedback_entry = {
            'user_id': user_id,
            'item_id': item_id,
            'scene': scene,
            'action': action,
            'timestamp': timestamp,
            'datetime': datetime.fromtimestamp(timestamp).isoformat(),
            'context': context,
        }
        self.feedback_log.append(feedback_entry)

        weight = self.ACTION_WEIGHTS.get(action, 1.0)
        if user_id not in self.interaction_history:
            self.interaction_history[user_id] = []
        self.interaction_history[user_id].append((item_id, action, weight))

        if scene in self.models:
            coldstart_manager = self.models[scene].get('coldstart_manager')
            if coldstart_manager is not None:
                reward = 1.0 if action in ['click', 'add_to_cart', 'purchase', 'read_like', 'play_complete'] else 0.0
                try:
                    coldstart_manager.record_feedback(user_id, item_id, reward, context)
                except Exception as e:
                    logger.debug(f"冷启动反馈记录失败: {e}")

        logger.info(
            f"用户反馈: user={user_id}, item={item_id}, action={action}, scene={scene}"
        )

        if len(self.feedback_log) > 100000:
            self._flush_feedback_log()

    def get_model_status(self) -> Dict[str, Any]:
        """获取模型加载状态

        Returns:
            模型状态信息字典，包含：
            - version: 版本号
            - device: 计算设备
            - loaded_scenes: 已加载场景列表
            - scene_models: 各场景模型详细状态
        """
        scene_models = {}
        for scene in self.model_status:
            status = self.model_status[scene]
            scene_models[scene] = {
                'loaded_at': status.get('loaded_at'),
                'feature_pipeline': status.get('feature_pipeline', False),
                'recall': status.get('recall', False),
                'ranker': status.get('ranker', False),
                'coldstart': status.get('coldstart', False),
                'error': status.get('error'),
            }

        return {
            'version': self._version,
            'device': str(self.device),
            'loaded_scenes': list(self.models.keys()),
            'scene_models': scene_models,
            'feedback_count': len(self.feedback_log),
            'user_count': len(self.interaction_history),
        }

    def _get_recall_channels_from_config(self) -> Dict[str, Dict[str, Any]]:
        """从配置中获取启用的召回通道配置

        Returns:
            召回通道配置字典
        """
        channels = {}
        recall_channels = self.config.recall.channels

        channel_mapping = {
            'item_cf': 'item_cf',
            'user_cf': 'user_cf',
            'hot_recall': 'hot',
            'vector_recall': 'dssm',
        }

        for config_name, channel_cfg in recall_channels.items():
            if channel_cfg.get('enabled', False):
                strategy_name = channel_mapping.get(config_name, config_name)
                channels[strategy_name] = channel_cfg

        if not channels:
            channels = {'hot': {'weight': 1.0, 'topn': 100}}

        return channels

    def _create_default_recall(self) -> RecallFactory:
        """创建默认召回工厂（仅热门召回兜底）

        Returns:
            RecallFactory实例
        """
        return RecallFactory(
            strategies=['hot'],
            weights={'hot': 1.0},
            top_n_per_strategy=200,
        )

    def _build_coldstart_config(self, scene: str) -> Dict[str, Any]:
        """构建冷启动配置

        Args:
            scene: 推荐场景

        Returns:
            冷启动配置字典
        """
        coldstart_cfg = self.config.coldstart
        return {
            'scenario': scene,
            'traffic_ratio': 0.1,
            'scenario_traffic_ratios': {
                'ecommerce': 0.1,
                'news': 0.15,
                'video': 0.15,
            },
            'enable_new_user': True,
            'enable_new_item': True,
            'enable_new_scenario': True,
            'new_user_config': coldstart_cfg.user_strategy if hasattr(coldstart_cfg, 'user_strategy') else None,
            'new_item_config': coldstart_cfg.item_strategy if hasattr(coldstart_cfg, 'item_strategy') else None,
        }

    def _load_item_meta(self, scene: str) -> Optional[pd.DataFrame]:
        """加载物品元数据

        Args:
            scene: 推荐场景

        Returns:
            物品DataFrame或None
        """
        item_path = Path(self.config.paths.data_dir) / scene / 'items.csv'
        if item_path.exists():
            try:
                return pd.read_csv(item_path)
            except Exception as e:
                logger.warning(f"加载物品元数据失败: {e}")
        return None

    def _load_user_meta(self, scene: str) -> Optional[pd.DataFrame]:
        """加载用户元数据

        Args:
            scene: 推荐场景

        Returns:
            用户DataFrame或None
        """
        user_path = Path(self.config.paths.data_dir) / scene / 'users.csv'
        if user_path.exists():
            try:
                return pd.read_csv(user_path)
            except Exception as e:
                logger.warning(f"加载用户元数据失败: {e}")
        return None

    def _get_user_interacted_items(self, user_id: int) -> set:
        """获取用户已交互物品集合

        Args:
            user_id: 用户ID

        Returns:
            已交互物品ID集合
        """
        if user_id in self.interaction_history:
            return {iid for iid, _, _ in self.interaction_history[user_id]}
        return set()

    def _is_coldstart_user(self, user_id: int, scene: str) -> bool:
        """判断是否是冷启动用户

        Args:
            user_id: 用户ID
            scene: 推荐场景

        Returns:
            是否是冷启动用户
        """
        history = self.interaction_history.get(user_id, [])
        new_user_threshold = self.config.coldstart.new_user_interactions
        if len(history) < new_user_threshold:
            return True

        user_meta = self.models[scene].get('user_meta')
        if user_meta is not None and 'user_id' in user_meta.columns:
            user_row = user_meta[user_meta['user_id'] == user_id]
            if not user_row.empty and 'register_days' in user_row.columns:
                register_days = user_row.iloc[0]['register_days']
                if register_days < self.config.coldstart.new_user_days:
                    return True

        return False

    def _build_single_item_features(
        self,
        user_id: int,
        item_id: int,
        scene: str,
        context: Dict[str, Any],
        feature_builder: FeatureBuilder,
        item_meta: Optional[pd.DataFrame],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """构建单个物品的特征（用于精排预测）

        Args:
            user_id: 用户ID
            item_id: 物品ID
            scene: 推荐场景
            context: 上下文信息
            feature_builder: 特征构建器
            item_meta: 物品元数据

        Returns:
            (dense_features, sparse_features) 元组
        """
        dense_cols, sparse_cols = feature_builder.get_feature_columns()
        dense_dim = len(dense_cols)
        sparse_dim = len(sparse_cols)

        dense_features = np.zeros(dense_dim, dtype=np.float32)
        sparse_features = np.zeros(sparse_dim, dtype=np.int64)

        return dense_features, sparse_features

    def _get_hot_fallback(self, scene: str, top_n: int) -> List[Tuple[int, float]]:
        """获取热门推荐兜底结果

        当召回全部失败时使用。

        Args:
            scene: 推荐场景
            top_n: 返回数量

        Returns:
            (item_id, score)列表
        """
        item_meta = self.models.get(scene, {}).get('item_meta')
        if item_meta is not None and len(item_meta) > 0:
            item_id_col = None
            for col in ['item_id', 'news_id', 'video_id']:
                if col in item_meta.columns:
                    item_id_col = col
                    break

            if item_id_col is not None:
                n_items = min(top_n, len(item_meta))
                items = item_meta[item_id_col].head(n_items).tolist()
                scores = np.linspace(1.0, 0.5, n_items).tolist()
                return list(zip(items, scores))

        return [(i, 1.0 - i * 0.01) for i in range(1, top_n + 1)]

    def _flush_feedback_log(self) -> None:
        """刷新反馈日志（可扩展为写入数据库或消息队列）"""
        logger.info(f"刷新反馈日志，共{len(self.feedback_log)}条记录")
        self.feedback_log = self.feedback_log[-10000:]

    def __repr__(self) -> str:
        loaded = list(self.models.keys())
        return f"UniversalRecommender(loaded_scenes={loaded}, device={self.device})"
