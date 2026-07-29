"""召回工厂模块

工厂模式实现，根据配置灵活创建和管理不同的召回策略实例。
支持从YAML配置文件读取召回配置，统一管理多路召回策略的训练和预测。

工厂模式的优势：
1. 解耦：将召回策略的创建和使用分离
2. 可配置：通过配置文件灵活启用/禁用召回通道、调整权重
3. 易扩展：新增召回策略只需在工厂中注册即可
4. 统一管理：集中管理所有召回策略的fit和recall调用

配置示例（default.yaml）：
recall_config:
  strategies: [user_cf, item_cf, hot, dssm]
  weights: {user_cf: 0.25, item_cf: 0.25, hot: 0.2, dssm: 0.3}
  top_n_per_strategy: 200
  strategy_configs:
    user_cf:
      n_neighbors: 50
    item_cf:
      n_similar_items: 50
    hot:
      time_decay_alpha: 0.05
    dssm:
      embedding_dim: 64
      epochs: 5
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from ..utils import get_logger, load_default_config
from .base_recall import BaseRecall
from .dssm import DSSM
from .hot_recall import HotRecall
from .item_cf import ItemCF
from .user_cf import UserCF

logger = get_logger(__name__)

RECALL_STRATEGY_REGISTRY = {
    'user_cf': UserCF,
    'item_cf': ItemCF,
    'hot': HotRecall,
    'hot_recall': HotRecall,
    'dssm': DSSM,
    'vector_recall': DSSM,
}


class RecallFactory:
    """召回策略工厂

    根据配置创建和管理多个召回策略实例，提供统一的fit和recall接口。

    Attributes:
        strategies (Dict[str, BaseRecall]): 召回策略实例字典
        weights (Dict[str, float]): 各策略权重
        top_n_per_strategy (int): 每路召回返回数量
        is_fitted (bool): 是否已训练
    """

    def __init__(
        self,
        strategies: Optional[List[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        top_n_per_strategy: int = 200,
        strategy_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """初始化召回工厂

        Args:
            strategies: 召回策略名称列表，如['user_cf', 'item_cf', 'hot', 'dssm']
            weights: 各策略权重字典，如{'user_cf': 0.25, 'item_cf': 0.25}
            top_n_per_strategy: 每路召回返回数量，默认200
            strategy_configs: 各策略的具体配置
            config: 完整配置字典（包含recall_config部分）
        """
        self.strategies: Dict[str, BaseRecall] = {}
        self.weights: Dict[str, float] = {}
        self.top_n_per_strategy: int = top_n_per_strategy
        self.is_fitted: bool = False

        if config is not None and 'recall_config' in config:
            recall_cfg = config['recall_config']
            strategies = recall_cfg.get('strategies', strategies)
            weights = recall_cfg.get('weights', weights)
            top_n_per_strategy = recall_cfg.get('top_n_per_strategy', top_n_per_strategy)
            strategy_configs = recall_cfg.get('strategy_configs', strategy_configs)

        if strategies is None:
            strategies = ['user_cf', 'item_cf', 'hot']

        if weights is None:
            n_strategies = len(strategies)
            weights = {name: 1.0 / n_strategies for name in strategies}

        if strategy_configs is None:
            strategy_configs = {}

        self.weights = {}
        for name in strategies:
            if name not in RECALL_STRATEGY_REGISTRY:
                logger.warning(f"未知召回策略: {name}，已跳过")
                continue
            weight = weights.get(name, 1.0 / len(strategies))
            self.weights[name] = weight
            strategy_cls = RECALL_STRATEGY_REGISTRY[name]
            strategy_cfg = strategy_configs.get(name, {})
            self.strategies[name] = strategy_cls(config=strategy_cfg)

        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}

        logger.info(f"召回工厂初始化完成，启用策略: {list(self.strategies.keys())}")
        logger.info(f"策略权重: {self.weights}")

    @classmethod
    def from_config(cls, config: Optional[Dict[str, Any]] = None) -> 'RecallFactory':
        """从配置创建召回工厂

        Args:
            config: 配置字典，如未提供则加载默认配置

        Returns:
            RecallFactory实例
        """
        if config is None:
            config = load_default_config()
        return cls(config=config)

    @classmethod
    def from_yaml(cls, config_path: Optional[str] = None) -> 'RecallFactory':
        """从YAML配置文件创建召回工厂

        Args:
            config_path: YAML配置文件路径，默认使用default.yaml

        Returns:
            RecallFactory实例
        """
        from ..utils import load_config, get_default_config_path
        if config_path is None:
            config_path = get_default_config_path()
        config = load_config(default_config_path=config_path)
        return cls(config=config)

    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        strategy_names: Optional[List[str]] = None
    ) -> 'RecallFactory':
        """训练所有启用的召回策略

        Args:
            user_item_df: 用户行为数据
            items_df: 物品元数据
            strategy_names: 指定要训练的策略，默认训练所有启用的策略

        Returns:
            self: 返回自身
        """
        strategies_to_fit = strategy_names if strategy_names else list(self.strategies.keys())

        logger.info(f"开始训练召回策略: {strategies_to_fit}")

        for name in strategies_to_fit:
            if name not in self.strategies:
                logger.warning(f"策略{name}未启用，跳过")
                continue
            try:
                logger.info(f"正在训练策略: {name}")
                self.strategies[name].fit(user_item_df, items_df)
                logger.info(f"策略{name}训练完成")
            except Exception as e:
                logger.error(f"策略{name}训练失败: {e}", exc_info=True)

        self.is_fitted = all(s.is_fitted for s in self.strategies.values())
        logger.info("召回策略训练完成")
        return self

    def recall(
        self,
        user_id: Any,
        top_n: Optional[int] = None,
        strategy_names: Optional[List[str]] = None,
        return_all: bool = False,
        **kwargs: Any
    ) -> Union[List[Tuple[Any, float]], Dict[str, List[Tuple[Any, float]]]]:
        """执行召回

        Args:
            user_id: 用户ID
            top_n: 返回总数量，如果指定则每路召回返回top_n_per_strategy后合并
            strategy_names: 指定使用的策略，默认使用所有启用策略
            return_all: 是否返回所有策略的原始结果，默认False
            **kwargs: 传递给各策略recall方法的参数

        Returns:
            如果return_all=True，返回Dict[策略名, 召回结果]
            否则返回合并后的召回结果List[(item_id, score)]
        """
        if not self.is_fitted:
            raise RuntimeError("召回策略尚未训练，请先调用fit方法")

        strategies_to_use = strategy_names if strategy_names else list(self.strategies.keys())
        per_strategy_topn = self.top_n_per_strategy if top_n else self.top_n_per_strategy

        all_results: Dict[str, List[Tuple[Any, float]]] = {}

        for name in strategies_to_use:
            if name not in self.strategies:
                continue
            try:
                results = self.strategies[name].recall(
                    user_id,
                    top_n=per_strategy_topn,
                    **kwargs
                )
                all_results[name] = results
                logger.debug(f"策略{name}召回{len(results)}个物品")
            except Exception as e:
                logger.error(f"策略{name}召回失败: {e}", exc_info=True)
                all_results[name] = []

        if return_all:
            return all_results
        else:
            return self._merge_results(all_results, top_n)

    def batch_recall(
        self,
        user_ids: List[Any],
        top_n: Optional[int] = None,
        strategy_names: Optional[List[str]] = None,
        return_all: bool = False,
        **kwargs: Any
    ) -> Union[Dict[Any, List[Tuple[Any, float]]], Dict[Any, Dict[str, List[Tuple[Any, float]]]]]:
        """批量召回

        Args:
            user_ids: 用户ID列表
            top_n: 每个用户返回总数量
            strategy_names: 指定使用的策略
            return_all: 是否返回所有策略原始结果
            **kwargs: 其他参数

        Returns:
            用户到召回结果的映射
        """
        if not self.is_fitted:
            raise RuntimeError("召回策略尚未训练，请先调用fit方法")

        strategies_to_use = strategy_names if strategy_names else list(self.strategies.keys())
        per_strategy_topn = self.top_n_per_strategy if top_n else self.top_n_per_strategy

        all_batch_results: Dict[str, Dict[Any, List[Tuple[Any, float]]]] = {}

        for name in strategies_to_use:
            if name not in self.strategies:
                continue
            try:
                results = self.strategies[name].batch_recall(
                    user_ids,
                    top_n=per_strategy_topn,
                    **kwargs
                )
                all_batch_results[name] = results
            except Exception as e:
                logger.error(f"策略{name}批量召回失败: {e}", exc_info=True)

        if return_all:
            final_results = {}
            for uid in user_ids:
                final_results[uid] = {
                    name: all_batch_results.get(name, {}).get(uid, [])
                    for name in strategies_to_use
                }
            return final_results
        else:
            final_results = {}
            for uid in user_ids:
                user_results = {
                    name: all_batch_results.get(name, {}).get(uid, [])
                    for name in strategies_to_use
                }
                final_results[uid] = self._merge_results(user_results, top_n)
            return final_results

    def _merge_results(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        top_n: Optional[int] = None
    ) -> List[Tuple[Any, float]]:
        """合并多路召回结果

        合并逻辑：
        1. 按item_id去重，同一物品在多路出现时保留最高得分
        2. 每路得分乘以对应权重后相加
        3. 按综合得分降序排列
        4. 截断返回TopN

        Args:
            strategy_results: 各策略召回结果，Dict[策略名, List[(item_id, score)]]
            top_n: 返回数量，默认None返回所有

        Returns:
            合并后的召回结果
        """
        merged_scores: Dict[Any, float] = {}
        item_sources: Dict[Any, List[str]] = {}

        for strategy_name, results in strategy_results.items():
            weight = self.weights.get(strategy_name, 0.0)
            for item_id, score in results:
                weighted_score = score * weight
                if item_id not in merged_scores:
                    merged_scores[item_id] = 0.0
                    item_sources[item_id] = []
                merged_scores[item_id] = max(merged_scores[item_id], weighted_score)
                if strategy_name not in item_sources[item_id]:
                    item_sources[item_id].append(strategy_name)

        sorted_items = sorted(merged_scores.items(), key=lambda x: -x[1])

        if top_n is not None:
            sorted_items = sorted_items[:top_n]

        return sorted_items

    def save(self, save_dir: Union[str, Path]) -> None:
        """保存所有召回策略模型

        Args:
            save_dir: 保存目录路径
        """
        from pathlib import Path
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for name, strategy in self.strategies.items():
            if strategy.is_fitted:
                model_path = save_dir / f"{name}.pkl"
                try:
                    strategy.save(model_path)
                except Exception as e:
                    logger.error(f"保存策略{name}失败: {e}")

        import json
        meta = {
            'weights': self.weights,
            'top_n_per_strategy': self.top_n_per_strategy,
            'strategies': list(self.strategies.keys())
        }
        with open(save_dir / 'factory_meta.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        logger.info(f"召回工厂已保存到: {save_dir}")

    def load(self, save_dir: Union[str, Path]) -> 'RecallFactory':
        """加载所有召回策略模型

        Args:
            save_dir: 模型目录路径

        Returns:
            self: 返回自身
        """
        from pathlib import Path
        import json
        save_dir = Path(save_dir)

        meta_path = save_dir / 'factory_meta.json'
        if meta_path.exists():
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            self.weights = meta.get('weights', self.weights)
            self.top_n_per_strategy = meta.get('top_n_per_strategy', self.top_n_per_strategy)

        for name, strategy in self.strategies.items():
            model_path = save_dir / f"{name}.pkl"
            if model_path.exists():
                try:
                    strategy.load(model_path)
                    logger.info(f"策略{name}加载成功")
                except Exception as e:
                    logger.error(f"加载策略{name}失败: {e}")

        self.is_fitted = all(s.is_fitted for s in self.strategies.values())
        logger.info(f"召回工厂加载完成")
        return self

    def get_strategy(self, name: str) -> Optional[BaseRecall]:
        """获取指定召回策略实例

        Args:
            name: 策略名称

        Returns:
            策略实例或None
        """
        return self.strategies.get(name)

    def add_strategy(self, name: str, strategy: BaseRecall, weight: float = 1.0) -> None:
        """动态添加召回策略

        Args:
            name: 策略名称
            strategy: 策略实例
            weight: 策略权重
        """
        self.strategies[name] = strategy
        self.weights[name] = weight
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}
        logger.info(f"已添加策略{name}，当前权重: {self.weights}")

    def __repr__(self) -> str:
        strategy_names = list(self.strategies.keys())
        status = "已训练" if self.is_fitted else "未训练"
        return f"RecallFactory(strategies={strategy_names}, status={status})"
