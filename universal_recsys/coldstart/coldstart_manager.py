"""冷启动管理器模块（核心入口）

统一管理所有冷启动策略，提供统一的对外接口。负责：
1. 冷启动类型判断：新用户/新物品/新场景/混合冷启动
2. 策略路由：根据冷启动类型选择对应的策略
3. 流量控制：配置冷启动流量比例，按场景差异化配置
4. 结果混合：混合正常推荐结果和冷启动探索结果
5. 效果监控：记录冷启动推荐的后续交互数据，统计CTR/转化率

流量控制说明：
冷启动推荐不会替换所有正常推荐结果，而是按比例混合（如10%流量用于冷启动探索），
这样既能保证推荐的稳定性，又能给新内容/新用户探索机会。

混合策略：
- 90%使用正常召回+排序结果（保证主体验）
- 10%插入冷启动探索结果（解决EE问题和冷启动问题）
- 冷启动内部再按各策略配比分配
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..utils import get_logger
from .base_coldstart import BaseColdStartStrategy, RecommendationResult
from .bandit import create_bandit
from .new_item_coldstart import NewItemColdStart
from .new_scenario_coldstart import NewScenarioColdStart
from .new_user_coldstart import NewUserColdStart

logger = get_logger(__name__)

ManagerRecommendationResult = Tuple[Any, float, bool, str]


class ColdStartManager:
    """冷启动管理器（核心入口类）

    统一管理新用户、新物品、新场景三种冷启动策略，提供：
    - 自动冷启动判断
    - 策略选择和路由
    - 流量比例控制
    - 结果混合
    - 效果监控统计

    Attributes:
        config (Dict[str, Any]): 管理器配置
        new_user_strategy (Optional[NewUserColdStart]): 新用户冷启动策略
        new_item_strategy (Optional[NewItemColdStart]): 新物品冷启动策略
        new_scenario_strategy (Optional[NewScenarioColdStart]): 新场景冷启动策略
        traffic_ratio (Dict[str, float]): 各场景冷启动流量比例
        is_initialized (bool): 是否初始化完成
        monitoring_stats (Dict[str, Any]): 监控统计数据
        coldstart_log (List[Dict[str, Any]]): 冷启动推荐日志
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化冷启动管理器

        Args:
            config: 配置参数字典，支持以下配置项：
                - scenario: 默认业务场景，'ecommerce'/'news'/'video'
                - traffic_ratio: 冷启动流量比例，默认0.1（10%流量用于冷启动）
                - scenario_traffic_ratios: 按场景配置流量比例，如：
                    {'ecommerce': 0.1, 'news': 0.15, 'video': 0.15}
                - enable_new_user: 是否启用新用户冷启动，默认True
                - enable_new_item: 是否启用新物品冷启动，默认True
                - enable_new_scenario: 是否启用新场景冷启动，默认True
                - new_user_config: 新用户策略配置
                - new_item_config: 新物品策略配置
                - new_scenario_config: 新场景策略配置
                - monitoring_window: 监控统计窗口大小，默认10000条
        """
        default_config = {
            'scenario': 'ecommerce',
            'traffic_ratio': 0.1,
            'scenario_traffic_ratios': {
                'ecommerce': 0.1,
                'news': 0.15,
                'video': 0.15
            },
            'enable_new_user': True,
            'enable_new_item': True,
            'enable_new_scenario': True,
            'new_user_config': None,
            'new_item_config': None,
            'new_scenario_config': None,
            'monitoring_window': 10000
        }

        if config is not None:
            merged_config = default_config.copy()
            merged_config.update(config)
            config = merged_config
        else:
            config = default_config

        self.config: Dict[str, Any] = config

        self.new_user_strategy: Optional[NewUserColdStart] = None
        self.new_item_strategy: Optional[NewItemColdStart] = None
        self.new_scenario_strategy: Optional[NewScenarioColdStart] = None

        self.traffic_ratio: Dict[str, float] = self.config['scenario_traffic_ratios']
        self.default_traffic_ratio: float = self.config['traffic_ratio']

        self.is_initialized: bool = False

        self.monitoring_stats: Dict[str, Any] = {
            'total_requests': 0,
            'coldstart_requests': 0,
            'new_user_requests': 0,
            'new_item_requests': 0,
            'new_scenario_requests': 0,
            'mixed_requests': 0,
            'total_coldstart_exposures': 0,
            'total_coldstart_clicks': 0,
            'strategy_stats': defaultdict(lambda: {'exposures': 0, 'clicks': 0}),
            'daily_stats': defaultdict(lambda: defaultdict(int))
        }

        self.coldstart_log: List[Dict[str, Any]] = []
        self.max_log_size: int = self.config['monitoring_window']

        self._init_strategies()

        logger.info(f"冷启动管理器初始化完成，默认流量比例={self.default_traffic_ratio}")

    def _init_strategies(self) -> None:
        """初始化各冷启动策略实例"""
        if self.config.get('enable_new_user', True):
            user_config = self.config.get('new_user_config') or {}
            if 'scenario' not in user_config:
                user_config['scenario'] = self.config['scenario']
            self.new_user_strategy = NewUserColdStart(user_config)
            logger.info("新用户冷启动策略已创建")

        if self.config.get('enable_new_item', True):
            item_config = self.config.get('new_item_config') or {}
            if 'scenario' not in item_config:
                item_config['scenario'] = self.config['scenario']
            self.new_item_strategy = NewItemColdStart(item_config)
            logger.info("新物品冷启动策略已创建")

        if self.config.get('enable_new_scenario', True):
            scenario_config = self.config.get('new_scenario_config') or {}
            if 'scenario' not in scenario_config:
                scenario_config['scenario'] = self.config.get('scenario', 'new_scenario')
            self.new_scenario_strategy = NewScenarioColdStart(scenario_config)
            logger.info("新场景冷启动策略已创建")

    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        recall_models: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> 'ColdStartManager':
        """拟合/训练所有冷启动策略

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 用户行为数据
            recall_models: 召回模型字典
            config: 额外配置

        Returns:
            self: 返回自身，支持链式调用
        """
        logger.info("开始拟合冷启动管理器...")

        if self.new_user_strategy is not None:
            self.new_user_strategy.fit(users_df, items_df, behaviors_df, recall_models)

        if self.new_item_strategy is not None:
            self.new_item_strategy.fit(users_df, items_df, behaviors_df, recall_models)

        if self.new_scenario_strategy is not None:
            self.new_scenario_strategy.fit(users_df, items_df, behaviors_df, recall_models)

        self.is_initialized = True
        logger.info("冷启动管理器拟合完成")
        return self

    def get_recommendations(
        self,
        user_id: Optional[Any] = None,
        items_df: Optional[pd.DataFrame] = None,
        context: Optional[Dict[str, Any]] = None,
        top_n: int = 20,
        normal_recs: Optional[List[Tuple[Any, float]]] = None
    ) -> List[ManagerRecommendationResult]:
        """获取推荐结果（核心接口）

        判断是否需要冷启动，混合正常推荐和冷启动推荐结果。

        Args:
            user_id: 用户ID
            items_df: 候选物品DataFrame（可选）
            context: 上下文信息，可包含：
                - scenario: 当前场景
                - item_id: 待推广的新物品ID
                - user_attributes: 用户属性
                - timestamp: 当前时间戳
                - force_coldstart: 是否强制使用冷启动
            top_n: 返回推荐总数
            normal_recs: 正常推荐结果列表，(item_id, score)元组，
                        如果提供则按流量比例混合

        Returns:
            List[ManagerRecommendationResult]: 推荐结果列表，每个元素为四元组：
                (item_id: 物品ID, score: 推荐分数, is_coldstart: 是否冷启动推荐, reason: 原因)
        """
        context = context or {}
        scenario = context.get('scenario', self.config['scenario'])
        self.monitoring_stats['total_requests'] += 1

        coldstart_type = self._detect_coldstart_type(user_id, items_df, context)

        force_coldstart = context.get('force_coldstart', False)

        if coldstart_type is None and not force_coldstart:
            if normal_recs is not None:
                return [(iid, score, False, "正常推荐") for iid, score in normal_recs[:top_n]]
            return []

        coldstart_n = top_n
        if normal_recs is not None and not force_coldstart:
            traffic_ratio = self.traffic_ratio.get(scenario, self.default_traffic_ratio)
            if np.random.random() > traffic_ratio:
                return [(iid, score, False, "正常推荐") for iid, score in normal_recs[:top_n]]
            coldstart_n = max(1, int(top_n * traffic_ratio))
            normal_n = top_n - coldstart_n
        else:
            normal_n = 0
            if normal_recs is None:
                coldstart_n = top_n

        coldstart_recs = self._route_to_strategy(
            coldstart_type or 'mixed', user_id, items_df, context, coldstart_n
        )

        coldstart_recs_4tuple = [(iid, score, True, reason) for iid, score, reason in coldstart_recs]
        self._log_coldstart_request(user_id, coldstart_type, coldstart_recs_4tuple, context)

        results: List[ManagerRecommendationResult] = []

        if normal_recs is not None and normal_n > 0:
            normal_items = {iid for iid, _ in normal_recs}
            for iid, score in normal_recs[:normal_n * 2]:
                if len([r for r in results if not r[2]]) >= normal_n:
                    break
                already_in_cold = any(r[0] == iid for r in results)
                if not already_in_cold:
                    results.append((iid, score, False, "正常推荐"))

        cold_items_used = {r[0] for r in results}
        for iid, score, reason in coldstart_recs:
            if len([r for r in results if r[2]]) >= coldstart_n:
                break
            if iid not in cold_items_used:
                results.append((iid, score, True, reason))
                cold_items_used.add(iid)
                self.monitoring_stats['total_coldstart_exposures'] += 1
                self.monitoring_stats['strategy_stats'][reason]['exposures'] += 1

        if normal_recs is not None and len(results) < top_n:
            for iid, score in normal_recs:
                if len(results) >= top_n:
                    break
                if iid not in {r[0] for r in results}:
                    results.append((iid, score * 0.8, False, "正常推荐补充"))

        results = results[:top_n]

        logger.debug(f"推荐完成: user={user_id}, 冷启动类型={coldstart_type}, "
                     f"总结果={len(results)}, 冷启动={len([r for r in results if r[2]])}")

        return results

    def _detect_coldstart_type(
        self,
        user_id: Optional[Any],
        items_df: Optional[pd.DataFrame],
        context: Dict[str, Any]
    ) -> Optional[str]:
        """检测冷启动类型

        判断逻辑：
        1. 新用户？（不在历史用户或行为少）
        2. 新物品？（特定item_id或场景新物品）
        3. 新场景？
        4. 混合冷启动？（新用户+新物品）

        Args:
            user_id: 用户ID
            items_df: 物品DataFrame
            context: 上下文

        Returns:
            冷启动类型字符串：'new_user'/'new_item'/'new_scenario'/'mixed'/None
        """
        is_new_user = False
        is_new_item = False
        is_new_scenario = False

        if self.new_user_strategy is not None and self.new_user_strategy.is_fitted:
            if self.new_user_strategy.is_cold_start(user_id=user_id, context=context):
                is_new_user = True
                self.monitoring_stats['new_user_requests'] += 1

        target_item_id = context.get('item_id')
        if self.new_item_strategy is not None and self.new_item_strategy.is_fitted:
            if target_item_id is not None:
                if self.new_item_strategy.is_cold_start(
                    user_id=user_id, item_id=target_item_id, context=context
                ):
                    is_new_item = True
                    self.monitoring_stats['new_item_requests'] += 1

        if self.new_scenario_strategy is not None and self.new_scenario_strategy.is_fitted:
            if self.new_scenario_strategy.is_cold_start(context=context):
                is_new_scenario = True
                self.monitoring_stats['new_scenario_requests'] += 1

        if is_new_user and is_new_item:
            self.monitoring_stats['mixed_requests'] += 1
            self.monitoring_stats['coldstart_requests'] += 1
            return 'mixed'
        elif is_new_user:
            self.monitoring_stats['coldstart_requests'] += 1
            return 'new_user'
        elif is_new_item:
            self.monitoring_stats['coldstart_requests'] += 1
            return 'new_item'
        elif is_new_scenario:
            self.monitoring_stats['coldstart_requests'] += 1
            return 'new_scenario'

        return None

    def _route_to_strategy(
        self,
        coldstart_type: str,
        user_id: Optional[Any],
        items_df: Optional[pd.DataFrame],
        context: Dict[str, Any],
        top_n: int
    ) -> List[RecommendationResult]:
        """路由到对应的冷启动策略

        Args:
            coldstart_type: 冷启动类型
            user_id: 用户ID
            items_df: 物品DataFrame
            context: 上下文
            top_n: 返回数量

        Returns:
            冷启动推荐结果
        """
        results: List[RecommendationResult] = []

        if coldstart_type in ['new_user', 'mixed'] and self.new_user_strategy is not None:
            user_recs = self.new_user_strategy.get_recommendations(
                user_id=user_id, context=context, top_n=top_n
            )
            results.extend(user_recs)

        if coldstart_type in ['new_item', 'mixed'] and self.new_item_strategy is not None:
            target_item = context.get('item_id')
            item_recs = self.new_item_strategy.get_recommendations(
                user_id=user_id, item_id=target_item, context=context, top_n=top_n
            )
            for rec in item_recs:
                if rec[0] not in {r[0] for r in results}:
                    results.append(rec)

        if coldstart_type == 'new_scenario' and self.new_scenario_strategy is not None:
            scenario_recs = self.new_scenario_strategy.get_recommendations(
                user_id=user_id, context=context, top_n=top_n
            )
            results.extend(scenario_recs)

        if coldstart_type == 'mixed' and len(results) < top_n:
            if self.new_item_strategy is not None:
                extra_recs = self.new_item_strategy.get_recommendations(
                    user_id=user_id, context=context, top_n=top_n - len(results)
                )
                for rec in extra_recs:
                    if rec[0] not in {r[0] for r in results}:
                        results.append(rec)

        if not results and self.new_user_strategy is not None:
            results = self.new_user_strategy.get_recommendations(
                user_id=user_id, context=context, top_n=top_n
            )

        results = results[:top_n]
        return results

    def record_feedback(
        self,
        user_id: Any,
        item_id: Any,
        reward: float,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """记录用户反馈，用于效果监控和策略更新

        当用户点击/转化冷启动推荐的内容时调用此方法，
        用于统计CTR和更新Bandit参数。

        Args:
            user_id: 用户ID
            item_id: 物品ID
            reward: 回报值（1=点击/转化，0=未点击）
            context: 上下文信息
        """
        context = context or {}

        if reward >= 0.5:
            self.monitoring_stats['total_coldstart_clicks'] += 1

        for log_entry in reversed(self.coldstart_log):
            if log_entry['user_id'] == user_id and log_entry['timestamp']:
                time_diff = (datetime.now() - log_entry['timestamp']).total_seconds()
                if time_diff < 3600:
                    for rec_item in log_entry['recommendations']:
                        if rec_item[0] == item_id:
                            reason = rec_item[3]
                            if reward >= 0.5:
                                self.monitoring_stats['strategy_stats'][reason]['clicks'] += 1
                            break

        if self.new_item_strategy is not None and self.new_item_strategy.is_fitted:
            self.new_item_strategy.record_feedback(item_id, reward)

        if self.new_scenario_strategy is not None and self.new_scenario_strategy.is_fitted:
            self.new_scenario_strategy.record_interaction(user_id, item_id, reward)

        logger.debug(f"记录反馈: user={user_id}, item={item_id}, reward={reward}")

    def _log_coldstart_request(
        self,
        user_id: Optional[Any],
        coldstart_type: Optional[str],
        recommendations: List[RecommendationResult],
        context: Dict[str, Any]
    ) -> None:
        """记录冷启动请求日志

        Args:
            user_id: 用户ID
            coldstart_type: 冷启动类型
            recommendations: 推荐结果
            context: 上下文
        """
        log_entry = {
            'user_id': user_id,
            'coldstart_type': coldstart_type,
            'recommendations': recommendations,
            'context': context,
            'timestamp': datetime.now()
        }

        self.coldstart_log.append(log_entry)

        if len(self.coldstart_log) > self.max_log_size:
            self.coldstart_log = self.coldstart_log[-self.max_log_size:]

    def get_monitoring_stats(self) -> Dict[str, Any]:
        """获取监控统计数据

        Returns:
            统计数据字典，包含：
            - 请求量统计
            - CTR统计
            - 各策略效果统计
        """
        stats = dict(self.monitoring_stats)

        total_exp = stats['total_coldstart_exposures']
        total_click = stats['total_coldstart_clicks']
        stats['overall_ctr'] = total_click / total_exp if total_exp > 0 else 0.0
        stats['coldstart_request_ratio'] = (
            stats['coldstart_requests'] / stats['total_requests']
            if stats['total_requests'] > 0 else 0.0
        )

        for reason, s in stats['strategy_stats'].items():
            s['ctr'] = s['clicks'] / s['exposures'] if s['exposures'] > 0 else 0.0

        return stats

    def set_traffic_ratio(self, ratio: float, scenario: Optional[str] = None) -> None:
        """动态调整冷启动流量比例

        Args:
            ratio: 流量比例，0-1之间
            scenario: 场景名称，为None则设置默认比例
        """
        ratio = max(0.0, min(1.0, ratio))
        if scenario is None:
            self.default_traffic_ratio = ratio
        else:
            self.traffic_ratio[scenario] = ratio
        logger.info(f"调整冷启动流量比例: scenario={scenario}, ratio={ratio}")

    def get_strategy(self, strategy_type: str) -> Optional[BaseColdStartStrategy]:
        """获取指定类型的冷启动策略实例

        Args:
            strategy_type: 策略类型：'new_user'/'new_item'/'new_scenario'

        Returns:
            策略实例或None
        """
        if strategy_type == 'new_user':
            return self.new_user_strategy
        elif strategy_type == 'new_item':
            return self.new_item_strategy
        elif strategy_type == 'new_scenario':
            return self.new_scenario_strategy
        return None

    def save(self, path: Union[str, Path]) -> None:
        """保存冷启动管理器到磁盘

        Args:
            path: 保存路径
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'config': self.config,
            'traffic_ratio': self.traffic_ratio,
            'default_traffic_ratio': self.default_traffic_ratio,
            'monitoring_stats': self._make_stats_serializable(self.monitoring_stats),
            'is_initialized': self.is_initialized
        }

        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

        base_path = path.parent / path.stem
        if self.new_user_strategy is not None:
            self.new_user_strategy.save(str(base_path) + '_new_user.pkl')
        if self.new_item_strategy is not None:
            self.new_item_strategy.save(str(base_path) + '_new_item.pkl')
        if self.new_scenario_strategy is not None:
            self.new_scenario_strategy.save(str(base_path) + '_new_scenario.pkl')

        logger.info(f"冷启动管理器已保存到: {path}")

    def load(self, path: Union[str, Path]) -> 'ColdStartManager':
        """从磁盘加载冷启动管理器

        Args:
            path: 模型文件路径

        Returns:
            self: 返回自身，支持链式调用
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, 'rb') as f:
            save_dict = pickle.load(f)

        self.config = save_dict['config']
        self.traffic_ratio = save_dict['traffic_ratio']
        self.default_traffic_ratio = save_dict['default_traffic_ratio']
        self.monitoring_stats = save_dict['monitoring_stats']
        self.is_initialized = save_dict['is_initialized']

        if not isinstance(self.monitoring_stats['strategy_stats'], defaultdict):
            old_stats = self.monitoring_stats['strategy_stats']
            self.monitoring_stats['strategy_stats'] = defaultdict(lambda: {'exposures': 0, 'clicks': 0})
            for k, v in old_stats.items():
                self.monitoring_stats['strategy_stats'][k] = v
        if not isinstance(self.monitoring_stats['daily_stats'], defaultdict):
            old_daily = self.monitoring_stats['daily_stats']
            self.monitoring_stats['daily_stats'] = defaultdict(lambda: defaultdict(int))
            for date, stats in old_daily.items():
                for k, v in stats.items():
                    self.monitoring_stats['daily_stats'][date][k] = v

        base_path = path.parent / path.stem
        user_path = str(base_path) + '_new_user.pkl'
        item_path = str(base_path) + '_new_item.pkl'
        scenario_path = str(base_path) + '_new_scenario.pkl'

        if self.new_user_strategy is not None and Path(user_path).exists():
            self.new_user_strategy.load(user_path)
        if self.new_item_strategy is not None and Path(item_path).exists():
            self.new_item_strategy.load(item_path)
        if self.new_scenario_strategy is not None and Path(scenario_path).exists():
            self.new_scenario_strategy.load(scenario_path)

        logger.info(f"冷启动管理器已从{path}加载完成")
        return self

    def _make_stats_serializable(self, stats: Dict[str, Any]) -> Dict[str, Any]:
        """将统计数据转换为可序列化格式

        Args:
            stats: 统计数据

        Returns:
            可序列化的统计数据
        """
        result = {}
        for k, v in stats.items():
            if isinstance(v, defaultdict):
                result[k] = dict(v)
            elif isinstance(v, dict):
                result[k] = self._make_stats_serializable(v)
            else:
                result[k] = v
        return result

    def __repr__(self) -> str:
        """返回管理器的字符串表示"""
        status = "已初始化" if self.is_initialized else "未初始化"
        return (f"ColdStartManager(status={status}, "
                f"traffic_ratio={self.default_traffic_ratio}, "
                f"new_user={self.new_user_strategy is not None}, "
                f"new_item={self.new_item_strategy is not None}, "
                f"new_scenario={self.new_scenario_strategy is not None})")
