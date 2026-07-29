"""多路召回整合器模块

将多路召回结果进行融合，输出最终的候选物品列表给后续排序阶段。

多路召回融合的核心问题：
1. 分数归一化：不同召回策略的得分尺度不同，需要归一化到同一区间
2. 去重：同一物品可能被多路召回同时命中，需要去重
3. 加权融合：根据各路召回的质量和特性，设置不同权重
4. 多样性：保证召回结果的多样性，避免某一路召回结果主导
5. 来源追溯：记录每个物品来自哪路召回，便于分析和调优

融合策略：
1. 加权排序融合（Weighted Rank Fusion）：按权重直接加权得分
2. 倒数排序融合（Reciprocal Rank Fusion, RRF）：基于排序位置融合
3. 分位数归一化：将各路得分归一化后加权

本模块实现常用的加权排序融合策略，并支持：
- 按item_id去重，保留最高得分
- 各路召回结果得分归一化
- 权重可配置
- 记录召回来源便于分析
- 支持批量用户召回
- 统计各路召回的覆盖度和贡献度
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger

logger = get_logger(__name__)


class MultiRecallResult:
    """多路召回结果容器

    存储融合后的召回结果，以及来源信息和统计指标。

    Attributes:
        user_id (Any): 用户ID
        items (List[Tuple[Any, float]]): 最终融合后的物品列表，(item_id, score)
        item_sources (Dict[Any, List[str]]): 每个物品的召回来源列表
        item_strategy_scores (Dict[Any, Dict[str, float]]): 每个物品在各策略中的原始得分
        strategy_stats (Dict[str, Dict]): 各策略的统计信息
    """

    def __init__(self, user_id: Any) -> None:
        self.user_id: Any = user_id
        self.items: List[Tuple[Any, float]] = []
        self.item_sources: Dict[Any, List[str]] = defaultdict(list)
        self.item_strategy_scores: Dict[Any, Dict[str, float]] = defaultdict(dict)
        self.strategy_stats: Dict[str, Dict[str, Any]] = {}

    def get_items_with_sources(self) -> List[Tuple[Any, float, List[str]]]:
        """获取带来源信息的物品列表

        Returns:
            List[Tuple[item_id, score, sources]]
        """
        return [(iid, score, self.item_sources[iid]) for iid, score in self.items]

    def get_strategy_coverage(self) -> Dict[str, int]:
        """获取各策略召回的不重复物品数量

        Returns:
            策略名到召回物品数的映射
        """
        coverage = defaultdict(int)
        for iid, sources in self.item_sources.items():
            for source in sources:
                coverage[source] += 1
        return dict(coverage)

    def __repr__(self) -> str:
        return f"MultiRecallResult(user={self.user_id}, n_items={len(self.items)})"


class MultiRecall:
    """多路召回整合器

    负责合并多路召回结果，执行去重、加权、排序、截断等操作。

    Attributes:
        weights (Dict[str, float]): 各策略权重
        top_n (int): 最终返回的TopN物品数量
        normalize_scores (bool): 是否归一化各策略得分
        use_rrf (bool): 是否使用RRF融合
        rrf_k (int): RRF的k参数，默认60
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        top_n: int = 200,
        normalize_scores: bool = True,
        use_rrf: bool = False,
        rrf_k: int = 60,
        deduplicate_strategy: str = 'max'
    ) -> None:
        """初始化多路召回整合器

        Args:
            weights: 各召回策略的权重，如{'user_cf': 0.25, 'item_cf': 0.25, 'hot': 0.2, 'dssm': 0.3}
            top_n: 最终返回TopN数量，默认200
            normalize_scores: 是否对各策略得分做min-max归一化，默认True
            use_rrf: 是否使用倒数排序融合(RRF)，默认False使用加权得分融合
            rrf_k: RRF公式中的k常数，默认60（经验值）
            deduplicate_strategy: 去重策略，'max'保留最高得分，'sum'累加得分
        """
        self.weights: Dict[str, float] = weights or {}
        self.top_n: int = top_n
        self.normalize_scores: bool = normalize_scores
        self.use_rrf: bool = use_rrf
        self.rrf_k: int = rrf_k
        self.deduplicate_strategy: str = deduplicate_strategy

        if self.weights:
            total = sum(self.weights.values())
            if total > 0:
                self.weights = {k: v / total for k, v in self.weights.items()}

        logger.info(f"MultiRecall初始化完成: top_n={top_n}, use_rrf={use_rrf}, weights={self.weights}")

    def merge(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        top_n: Optional[int] = None
    ) -> List[Tuple[Any, float]]:
        """合并多路召回结果（简化版，仅返回物品列表）

        Args:
            strategy_results: 各策略召回结果，Dict[策略名, List[(item_id, score)]]
            top_n: 返回数量，默认使用初始化时的top_n

        Returns:
            融合排序后的物品列表
        """
        result = self.merge_with_sources(None, strategy_results, top_n)
        return result.items

    def merge_with_sources(
        self,
        user_id: Any,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        top_n: Optional[int] = None
    ) -> MultiRecallResult:
        """合并多路召回结果并保留来源信息

        融合流程：
        1. 对每个策略的得分进行归一化（可选）
        2. 收集所有物品，记录来源和各策略得分
        3. 根据融合策略计算综合得分
        4. 去重（保留最高得分或累加）
        5. 按综合得分降序排序
        6. 截断返回TopN

        Args:
            user_id: 用户ID
            strategy_results: 各策略召回结果，Dict[策略名, List[(item_id, score)]]
            top_n: 返回数量，默认使用初始化时的top_n

        Returns:
            MultiRecallResult结果对象
        """
        if top_n is None:
            top_n = self.top_n

        result = MultiRecallResult(user_id)

        normalized_results = self._normalize_scores(strategy_results) if self.normalize_scores else strategy_results

        if self.use_rrf:
            merged_scores = self._rrf_fusion(normalized_results, result)
        else:
            merged_scores = self._weighted_fusion(normalized_results, result)

        sorted_items = sorted(merged_scores.items(), key=lambda x: -x[1])
        result.items = sorted_items[:top_n]

        result.strategy_stats = self._compute_strategy_stats(strategy_results, result)

        return result

    def batch_merge(
        self,
        batch_strategy_results: Dict[Any, Dict[str, List[Tuple[Any, float]]]],
        top_n: Optional[int] = None
    ) -> Dict[Any, List[Tuple[Any, float]]]:
        """批量合并多个用户的召回结果

        Args:
            batch_strategy_results: 批量召回结果
                Dict[user_id, Dict[策略名, List[(item_id, score)]]]
            top_n: 每个用户返回数量

        Returns:
            Dict[user_id, List[(item_id, score)]]
        """
        results = {}
        for user_id, strategy_results in batch_strategy_results.items():
            result = self.merge_with_sources(user_id, strategy_results, top_n)
            results[user_id] = result.items
        return results

    def batch_merge_with_sources(
        self,
        batch_strategy_results: Dict[Any, Dict[str, List[Tuple[Any, float]]]],
        top_n: Optional[int] = None
    ) -> Dict[Any, MultiRecallResult]:
        """批量合并并保留来源信息

        Args:
            batch_strategy_results: 批量召回结果
            top_n: 每个用户返回数量

        Returns:
            Dict[user_id, MultiRecallResult]
        """
        results = {}
        for user_id, strategy_results in batch_strategy_results.items():
            results[user_id] = self.merge_with_sources(user_id, strategy_results, top_n)
        return results

    def _normalize_scores(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]]
    ) -> Dict[str, List[Tuple[Any, float]]]:
        """对各策略得分进行min-max归一化

        将不同策略的得分映射到[0,1]区间，避免得分尺度差异影响融合。

        Args:
            strategy_results: 原始各策略召回结果

        Returns:
            归一化后的各策略召回结果
        """
        normalized = {}
        for strategy_name, items in strategy_results.items():
            if not items:
                normalized[strategy_name] = items
                continue

            scores = [s for _, s in items]
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score

            if score_range < 1e-8:
                normalized[strategy_name] = [(iid, 1.0) for iid, _ in items]
            else:
                normalized[strategy_name] = [
                    (iid, (s - min_score) / score_range) for iid, s in items
                ]

        return normalized

    def _weighted_fusion(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        result: MultiRecallResult
    ) -> Dict[Any, float]:
        """加权得分融合

        公式：
        final_score(i) = sum_{s} w_s * score_s(i)

        Args:
            strategy_results: 归一化后的各策略召回结果
            result: 结果容器（用于记录来源）

        Returns:
            物品到综合得分的映射
        """
        merged_scores: Dict[Any, float] = defaultdict(float)

        for strategy_name, items in strategy_results.items():
            weight = self.weights.get(strategy_name, 1.0 / len(strategy_results) if strategy_results else 0)
            for item_id, score in items:
                result.item_sources[item_id].append(strategy_name)
                result.item_strategy_scores[item_id][strategy_name] = score

                weighted_score = score * weight
                if self.deduplicate_strategy == 'sum':
                    merged_scores[item_id] += weighted_score
                else:
                    merged_scores[item_id] = max(merged_scores[item_id], weighted_score)

        return dict(merged_scores)

    def _rrf_fusion(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        result: MultiRecallResult
    ) -> Dict[Any, float]:
        """倒数排序融合（Reciprocal Rank Fusion）

        RRF是一种无参数的排序融合算法，不需要得分归一化，基于排序位置计算。

        公式：
        RRF_score(i) = sum_{s} 1 / (k + rank_s(i))
        其中rank_s(i)是物品i在策略s中的排名（从1开始），k是常数（通常取60）。

        RRF优点：
        1. 不需要得分归一化，对离群值鲁棒
        2. 不依赖得分的绝对值，只依赖相对顺序
        3. 经验证实在很多场景下效果稳定

        Args:
            strategy_results: 各策略召回结果
            result: 结果容器

        Returns:
            物品到RRF得分的映射
        """
        merged_scores: Dict[Any, float] = defaultdict(float)

        for strategy_name, items in strategy_results.items():
            weight = self.weights.get(strategy_name, 1.0)
            for rank, (item_id, score) in enumerate(items, start=1):
                result.item_sources[item_id].append(strategy_name)
                result.item_strategy_scores[item_id][strategy_name] = score
                rrf_contribution = weight / (self.rrf_k + rank)
                merged_scores[item_id] += rrf_contribution

        return dict(merged_scores)

    def _compute_strategy_stats(
        self,
        strategy_results: Dict[str, List[Tuple[Any, float]]],
        merged_result: MultiRecallResult
    ) -> Dict[str, Dict[str, Any]]:
        """计算各策略的统计指标

        Args:
            strategy_results: 原始各策略召回结果
            merged_result: 融合后的结果

        Returns:
            各策略统计信息字典
        """
        stats = {}
        final_item_set = {iid for iid, _ in merged_result.items}
        final_sources = merged_result.get_strategy_coverage()

        for strategy_name, items in strategy_results.items():
            n_recalled = len(items)
            recalled_set = {iid for iid, _ in items}
            n_in_final = len(recalled_set & final_item_set)
            coverage = final_sources.get(strategy_name, 0)
            hit_rate = n_in_final / n_recalled if n_recalled > 0 else 0

            stats[strategy_name] = {
                'n_recalled': n_recalled,
                'n_in_final': n_in_final,
                'final_coverage': coverage,
                'hit_rate': hit_rate,
                'weight': self.weights.get(strategy_name, 0)
            }

        return stats

    def analyze_results(self, results: Dict[Any, MultiRecallResult]) -> Dict[str, Any]:
        """分析批量召回结果的整体统计指标

        Args:
            results: 批量召回结果

        Returns:
            汇总统计信息
        """
        if not results:
            return {}

        total_users = len(results)
        strategy_total_counts: Dict[str, int] = defaultdict(int)
        strategy_final_counts: Dict[str, int] = defaultdict(int)
        overlap_counts: Counter = Counter()
        total_items_per_user = []

        for user_id, result in results.items():
            total_items_per_user.append(len(result.items))
            coverage = result.get_strategy_coverage()
            for strategy, count in coverage.items():
                strategy_final_counts[strategy] += count
            for strategy, items in result.item_strategy_scores.items():
                strategy_total_counts[strategy] += len(items)
            for iid, sources in result.item_sources.items():
                if len(sources) > 1:
                    overlap_counts[tuple(sorted(sources))] += 1

        summary = {
            'total_users': total_users,
            'avg_items_per_user': np.mean(total_items_per_user),
            'strategy_stats': {},
            'overlap_stats': dict(overlap_counts.most_common(10))
        }

        for strategy in strategy_total_counts:
            summary['strategy_stats'][strategy] = {
                'avg_recalled_per_user': strategy_total_counts[strategy] / total_users,
                'avg_in_final_per_user': strategy_final_counts.get(strategy, 0) / total_users
            }

        return summary
