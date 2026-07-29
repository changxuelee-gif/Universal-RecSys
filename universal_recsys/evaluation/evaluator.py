"""统一评估器模块

Evaluator是评估模块的核心入口类，负责：
1. 根据场景类型自动选择对应的指标集
2. 批量更新评估数据
3. 汇总计算所有指标结果
4. 提供统一的结果格式

支持的场景：
- ecommerce: 电商场景（CTR、CVR、GMV等）
- news: 资讯场景（完读率、停留时长、互动率等）
- video: 短视频场景（完播率、播放时长、互动率等）

典型用法：
    >>> evaluator = Evaluator(scene="ecommerce", k_list=[5, 10, 20])
    >>> for batch in dataloader:
    ...     evaluator.update_batch(
    ...         user_ids=batch.user_ids,
    ...         item_ids=batch.item_ids,
    ...         predictions=batch.preds,
    ...         labels=batch.labels,
    ...         items_df=items_df
    ...     )
    >>> results = evaluator.compute()
    >>> print(results)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_metrics import BaseMetric
from .ranking_metrics import (
    PrecisionAtK, RecallAtK, F1AtK, NDCGAtK, MAPAtK, MRR, AUC, LogLoss
)
from .ecommerce_metrics import (
    CTR as EcommerceCTR, AddToCartRate, CVR, GMV, AvgOrderValue
)
from .news_metrics import (
    ReadCompletionRate, AvgStayDuration, LikeRate as NewsLikeRate,
    CollectRate, ShareRate as NewsShareRate
)
from .video_metrics import (
    PlayRate, CompletePlayRate, AvgPlayDuration,
    VideoLikeRate, CommentRate, ShareRate as VideoShareRate
)
from ..utils.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """统一评估器

    整合通用排序指标和场景专属业务指标，提供一站式评估能力。

    Attributes:
        scene: 场景类型 ('ecommerce', 'news', 'video')
        k_list: TopK指标的K值列表
        metrics: 所有指标实例的字典 {metric_name: metric_instance}
        _user_data: 按用户累积的数据，用于TopK排序指标计算
    """

    SUPPORTED_SCENES = ["ecommerce", "news", "video"]

    def __init__(
        self,
        scene: str = "ecommerce",
        k_list: Optional[List[int]] = None
    ) -> None:
        """初始化评估器

        Args:
            scene: 场景类型，支持 'ecommerce'（电商）、'news'（资讯）、'video'（短视频）
            k_list: TopK指标的K值列表，默认为[5, 10, 20]

        Raises:
            ValueError: 如果scene不在支持列表中
        """
        if scene not in self.SUPPORTED_SCENES:
            raise ValueError(
                f"不支持的场景类型: {scene}，请选择: {self.SUPPORTED_SCENES}"
            )

        self.scene = scene
        self.k_list = k_list if k_list is not None else [5, 10, 20]
        self.metrics: Dict[str, BaseMetric] = {}
        self._user_data: Dict[Any, Dict[str, Any]] = defaultdict(
            lambda: {
                "predictions": [],
                "labels": defaultdict(list),
                "item_ids": [],
                "durations": [],
                "prices": []
            }
        )

        self._init_metrics()
        logger.info(f"评估器初始化完成，场景: {scene}, K值: {self.k_list}")

    def _init_metrics(self) -> None:
        """初始化所有指标计算器

        根据场景类型初始化通用排序指标 + 场景专属指标。
        """
        self.metrics = {}

        # ========== 通用排序指标（所有场景都有） ==========
        self.metrics["precision"] = PrecisionAtK(k_list=self.k_list)
        self.metrics["recall"] = RecallAtK(k_list=self.k_list)
        self.metrics["f1"] = F1AtK(k_list=self.k_list)
        self.metrics["ndcg"] = NDCGAtK(k_list=self.k_list)
        self.metrics["map"] = MAPAtK(k_list=self.k_list)
        self.metrics["mrr"] = MRR()
        self.metrics["auc"] = AUC()
        self.metrics["logloss"] = LogLoss()

        # ========== 场景专属指标 ==========
        if self.scene == "ecommerce":
            self._init_ecommerce_metrics()
        elif self.scene == "news":
            self._init_news_metrics()
        elif self.scene == "video":
            self._init_video_metrics()

        logger.debug(f"已初始化 {len(self.metrics)} 个指标计算器")

    def _init_ecommerce_metrics(self) -> None:
        """初始化电商场景专属指标"""
        self.metrics["ctr"] = EcommerceCTR()
        self.metrics["add_to_cart_rate"] = AddToCartRate()
        self.metrics["cvr"] = CVR(mode="click")
        self.metrics["ctcvr"] = CVR(mode="impression")
        self.metrics["gmv"] = GMV()
        self.metrics["avg_order_value"] = AvgOrderValue()

    def _init_news_metrics(self) -> None:
        """初始化资讯场景专属指标"""
        self.metrics["ctr"] = EcommerceCTR()
        self.metrics["read_completion_rate"] = ReadCompletionRate()
        self.metrics["avg_stay_duration"] = AvgStayDuration()
        self.metrics["like_rate"] = NewsLikeRate()
        self.metrics["collect_rate"] = CollectRate()
        self.metrics["share_rate"] = NewsShareRate()

    def _init_video_metrics(self) -> None:
        """初始化短视频场景专属指标"""
        self.metrics["ctr"] = EcommerceCTR()
        self.metrics["play_rate"] = PlayRate()
        self.metrics["complete_play_rate"] = CompletePlayRate()
        self.metrics["avg_play_duration"] = AvgPlayDuration()
        self.metrics["like_rate"] = VideoLikeRate()
        self.metrics["comment_rate"] = CommentRate()
        self.metrics["share_rate"] = VideoShareRate()

    def reset(self) -> None:
        """重置所有指标状态和累积数据

        在新一轮评估前调用，清空所有历史数据。
        """
        for metric in self.metrics.values():
            metric.reset()
        self._user_data.clear()
        logger.debug("评估器状态已重置")

    def update_batch(
        self,
        user_ids: Union[List, np.ndarray],
        item_ids: Union[List, np.ndarray],
        predictions: Union[List, np.ndarray],
        labels: Dict[str, Union[List, np.ndarray]],
        items_df: Optional[pd.DataFrame] = None,
        **kwargs: Any
    ) -> None:
        """批量更新评估数据

        将一个批次的预测结果和真实标签加入评估。
        支持两种更新方式：
        1. 全局批量更新（如AUC、LogLoss、CTR等）：直接传入批量数据更新
        2. 按用户分组更新（如TopK排序指标）：内部按user_id分组后更新

        Args:
            user_ids: 用户ID数组，形状(n_samples,)
            item_ids: 物品ID数组，形状(n_samples,)
            predictions: 模型预测得分/概率数组，形状(n_samples,)
            labels: 真实标签字典，key为标签类型（如'click', 'buy', 'like'等），
                    value为对应的标签数组
            items_df: 物品特征DataFrame，可选，用于获取价格等物品信息
            **kwargs: 其他额外参数，如durations（停留/播放时长）、prices（价格）等

        labels字典支持的key：
            - 通用: 'click'（点击）
            - 电商: 'add_cart'（加购）, 'buy'（购买）
            - 资讯: 'read_complete'（阅读完成）, 'like'（点赞）,
                    'collect'（收藏）, 'share'（转发）
            - 视频: 'play'（有效播放）, 'complete_play'（完播）,
                    'like'（点赞）, 'comment'（评论）, 'share'（分享）
        """
        user_ids = np.asarray(user_ids)
        item_ids = np.asarray(item_ids)
        predictions = np.asarray(predictions, dtype=np.float64)

        for key in labels:
            labels[key] = np.asarray(labels[key])

        durations = kwargs.get("durations", None)
        prices = kwargs.get("prices", None)
        if durations is not None:
            durations = np.asarray(durations, dtype=np.float64)
        if prices is not None:
            prices = np.asarray(prices, dtype=np.float64)

        click_labels = labels.get("click", labels.get("play", None))
        if click_labels is None:
            logger.warning("未提供click或play标签，部分指标可能无法正确计算")
            click_labels = np.ones(len(predictions))

        logger.debug(f"更新批次数据，样本数: {len(predictions)}")

        self._update_global_metrics(
            predictions=predictions,
            labels=labels,
            click_labels=click_labels,
            durations=durations,
            prices=prices,
            user_ids=user_ids
        )

        self._update_user_data(
            user_ids=user_ids,
            item_ids=item_ids,
            predictions=predictions,
            labels=labels,
            durations=durations,
            prices=prices
        )

    def _update_global_metrics(
        self,
        predictions: np.ndarray,
        labels: Dict[str, np.ndarray],
        click_labels: np.ndarray,
        durations: Optional[np.ndarray],
        prices: Optional[np.ndarray],
        user_ids: np.ndarray
    ) -> None:
        """更新全局指标（不需要按用户分组的指标）

        Args:
            predictions: 预测得分
            labels: 标签字典
            click_labels: 点击标签
            durations: 时长数组
            prices: 价格数组
            user_ids: 用户ID
        """
        if "auc" in self.metrics and "click" in labels:
            self.metrics["auc"].update(labels["click"], predictions)

        if "logloss" in self.metrics and "click" in labels:
            self.metrics["logloss"].update(labels["click"], predictions)

        if self.scene == "ecommerce":
            self._update_ecommerce_global_metrics(
                predictions, labels, click_labels, prices, user_ids
            )
        elif self.scene == "news":
            self._update_news_global_metrics(
                predictions, labels, click_labels, durations
            )
        elif self.scene == "video":
            self._update_video_global_metrics(
                predictions, labels, click_labels, durations
            )

    def _update_ecommerce_global_metrics(
        self,
        predictions: np.ndarray,
        labels: Dict[str, np.ndarray],
        click_labels: np.ndarray,
        prices: Optional[np.ndarray],
        user_ids: np.ndarray
    ) -> None:
        """更新电商场景全局指标"""
        if "click" in labels:
            self.metrics["ctr"].update(labels["click"], predictions)

        if "add_cart" in labels:
            self.metrics["add_to_cart_rate"].update(
                labels["add_cart"], predictions, click_mask=click_labels.astype(bool)
            )

        if "buy" in labels:
            self.metrics["cvr"].update(
                labels["buy"], predictions, click_mask=click_labels.astype(bool)
            )
            self.metrics["ctcvr"].update(labels["buy"], predictions)

            if prices is not None:
                self.metrics["gmv"].update(
                    labels["buy"], predictions, prices=prices
                )
                self.metrics["avg_order_value"].update(
                    labels["buy"], predictions,
                    prices=prices, user_ids=user_ids
                )

    def _update_news_global_metrics(
        self,
        predictions: np.ndarray,
        labels: Dict[str, np.ndarray],
        click_labels: np.ndarray,
        durations: Optional[np.ndarray]
    ) -> None:
        """更新资讯场景全局指标"""
        if "click" in labels:
            self.metrics["ctr"].update(labels["click"], predictions)

        click_mask = click_labels.astype(bool)

        if "read_complete" in labels:
            self.metrics["read_completion_rate"].update(
                labels["read_complete"], predictions, click_mask=click_mask
            )

        if durations is not None:
            self.metrics["avg_stay_duration"].update(
                np.zeros(len(predictions)), predictions,
                durations=durations, click_mask=click_mask
            )

        read_labels = labels.get("read_complete", click_labels)
        read_mask = read_labels.astype(bool)

        if "like" in labels:
            self.metrics["like_rate"].update(
                labels["like"], predictions, read_mask=read_mask
            )
        if "collect" in labels:
            self.metrics["collect_rate"].update(
                labels["collect"], predictions, read_mask=read_mask
            )
        if "share" in labels:
            self.metrics["share_rate"].update(
                labels["share"], predictions, read_mask=read_mask
            )

    def _update_video_global_metrics(
        self,
        predictions: np.ndarray,
        labels: Dict[str, np.ndarray],
        click_labels: np.ndarray,
        durations: Optional[np.ndarray]
    ) -> None:
        """更新短视频场景全局指标"""
        if "click" in labels:
            self.metrics["ctr"].update(labels["click"], predictions)

        click_mask = click_labels.astype(bool)

        if "play" in labels:
            self.metrics["play_rate"].update(
                labels["play"], predictions, click_mask=click_mask
            )
            play_mask = labels["play"].astype(bool)
        else:
            play_mask = click_mask

        if "complete_play" in labels:
            self.metrics["complete_play_rate"].update(
                labels["complete_play"], predictions, play_mask=play_mask
            )

        if durations is not None:
            self.metrics["avg_play_duration"].update(
                np.zeros(len(predictions)), predictions,
                durations=durations, play_mask=play_mask
            )

        if "like" in labels:
            self.metrics["like_rate"].update(
                labels["like"], predictions, play_mask=play_mask
            )
        if "comment" in labels:
            self.metrics["comment_rate"].update(
                labels["comment"], predictions, play_mask=play_mask
            )
        if "share" in labels:
            self.metrics["share_rate"].update(
                labels["share"], predictions, play_mask=play_mask
            )

    def _update_user_data(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        predictions: np.ndarray,
        labels: Dict[str, np.ndarray],
        durations: Optional[np.ndarray],
        prices: Optional[np.ndarray]
    ) -> None:
        """按用户累积数据，用于TopK排序指标计算

        将数据按user_id分组，每个用户维护一个候选物品列表，
        最终compute()时按预测得分排序计算TopK指标。
        """
        for i, uid in enumerate(user_ids):
            user_data = self._user_data[uid]
            user_data["predictions"].append(float(predictions[i]))
            user_data["item_ids"].append(item_ids[i])

            for label_name, label_arr in labels.items():
                user_data["labels"][label_name].append(float(label_arr[i]))

            if durations is not None:
                user_data["durations"].append(float(durations[i]))
            if prices is not None:
                user_data["prices"].append(float(prices[i]))

    def compute(self) -> Dict[str, Any]:
        """计算所有指标结果

        Returns:
            Dict[str, Any]: 包含所有指标结果的字典，格式如：
                {
                    "precision@5": 0.12,
                    "precision@10": 0.10,
                    "ndcg@10": 0.25,
                    "auc": 0.78,
                    "ctr": 0.08,
                    ...
                }
                对于返回多个值的指标（如GMV返回预估和实际），
                key格式为 "metric_name.sub_key"，如 "gmv.predicted_gmv"
        """
        logger.info("开始计算所有评估指标...")

        results = {}

        ranking_results = self._compute_ranking_metrics()
        results.update(ranking_results)

        global_results = self._compute_global_metrics()
        results.update(global_results)

        logger.info(f"指标计算完成，共 {len(results)} 个指标")
        return results

    def _compute_ranking_metrics(self) -> Dict[str, float]:
        """计算TopK排序指标

        对每个用户，按预测得分排序后计算排序指标，最后取平均。

        Returns:
            Dict[str, float]: 排序指标结果
        """
        logger.debug(f"计算TopK排序指标，用户数: {len(self._user_data)}")

        ranking_metrics = ["precision", "recall", "f1", "ndcg", "map"]
        first_metric = self.metrics["precision"]
        for k in self.k_list:
            for metric_name in ranking_metrics:
                self.metrics[metric_name]._states[k] = {"count": 0, "sum": 0.0}
        self.metrics["mrr"].reset()

        primary_label = self._get_primary_label()

        for uid, user_data in self._user_data.items():
            preds = np.asarray(user_data["predictions"])
            labels_dict = user_data["labels"]

            if primary_label not in labels_dict:
                continue

            y_true = np.asarray(labels_dict[primary_label])

            if len(preds) == 0 or np.sum(y_true > 0) == 0:
                continue

            for metric_name in ranking_metrics:
                metric = self.metrics[metric_name]
                for k in self.k_list:
                    val = metric.calculate_at_k(y_true, preds, k)
                    metric._states[k]["sum"] += val
                    metric._states[k]["count"] += 1

            mrr_val = self.metrics["mrr"].calculate(y_true, preds)
            self.metrics["mrr"]._states["sum"] += mrr_val
            self.metrics["mrr"]._states["count"] += 1

        results = {}
        for metric_name in ranking_metrics:
            metric = self.metrics[metric_name]
            for k in self.k_list:
                key = f"{metric_name}@{k}"
                count = metric._states[k]["count"]
                if count > 0:
                    results[key] = metric._states[k]["sum"] / count
                else:
                    results[key] = 0.0

        mrr_count = self.metrics["mrr"]._states["count"]
        if mrr_count > 0:
            results["mrr"] = self.metrics["mrr"]._states["sum"] / mrr_count
        else:
            results["mrr"] = 0.0

        return results

    def _get_primary_label(self) -> str:
        """获取当前场景的主标签（用于排序指标计算）

        Returns:
            str: 主标签名称
        """
        if self.scene == "ecommerce":
            return "click"
        elif self.scene == "news":
            return "click"
        elif self.scene == "video":
            return "click"
        return "click"

    def _compute_global_metrics(self) -> Dict[str, Any]:
        """计算全局指标（非TopK类指标）

        Returns:
            Dict[str, Any]: 全局指标结果
        """
        results = {}

        skip_metrics = {"precision", "recall", "f1", "ndcg", "map", "mrr"}

        for name, metric in self.metrics.items():
            if name in skip_metrics:
                continue

            try:
                value = metric.compute()
                if isinstance(value, dict):
                    for sub_key, sub_val in value.items():
                        results[f"{name}.{sub_key}"] = sub_val
                else:
                    results[name] = value
            except Exception as e:
                logger.warning(f"计算指标 {name} 失败: {e}")
                results[name] = None

        if "auc" in self.metrics:
            try:
                results["auc"] = self.metrics["auc"].compute()
            except Exception as e:
                logger.warning(f"计算AUC失败: {e}")

        if "logloss" in self.metrics:
            try:
                results["logloss"] = self.metrics["logloss"].compute()
            except Exception as e:
                logger.warning(f"计算LogLoss失败: {e}")

        return results

    def __repr__(self) -> str:
        """评估器字符串表示"""
        return f"Evaluator(scene={self.scene}, k_list={self.k_list}, metrics={list(self.metrics.keys())})"
