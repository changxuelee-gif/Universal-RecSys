"""通用排序评估指标模块

实现推荐系统和排序任务的常用评估指标，包括：
- TopK排序指标：Precision@K、Recall@K、F1@K、NDCG@K、MAP@K、MRR
- 二分类指标：AUC、LogLoss

所有指标支持单用户计算和批量平均，符合业界标准定义。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import roc_auc_score, log_loss

from .base_metrics import BaseMetric, BaseTopKMetric
from ..utils.logger import get_logger

logger = get_logger(__name__)


def _sort_items_by_score(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    """按预测得分降序排序，返回TopK位置的真实标签

    Args:
        y_true: 真实标签数组
        y_pred: 预测得分数组
        k: TopK值

    Returns:
        np.ndarray: 排序后的TopK真实标签
    """
    k = min(k, len(y_true))
    sorted_indices = np.argsort(-y_pred)[:k]
    return y_true[sorted_indices]


class PrecisionAtK(BaseTopKMetric):
    """Precision@K 准确率

    公式：
        Precision@K = |推荐的K个物品 ∩ 用户相关物品| / K

    业务含义：
        推荐列表前K个物品中，有多大比例是用户真正感兴趣的。
        衡量推荐结果的"精准度"，关注推荐内容的质量。
    """

    def __init__(self, k_list: Optional[List[int]] = None) -> None:
        """初始化Precision@K指标

        Args:
            k_list: K值列表，默认为[5, 10, 20]
        """
        super().__init__(name="precision", k_list=k_list)

    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个用户的Precision@K

        Args:
            y_true: 真实标签（1表示相关，0表示不相关）
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: Precision@K值
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(y_true) == 0 or k == 0:
            return 0.0

        top_k_labels = _sort_items_by_score(y_true, y_pred, k)
        hits = np.sum(top_k_labels > 0)
        return float(hits / k)


class RecallAtK(BaseTopKMetric):
    """Recall@K 召回率

    公式：
        Recall@K = |推荐的K个物品 ∩ 用户相关物品| / |用户所有相关物品|

    业务含义：
        用户所有感兴趣的物品中，有多大比例被包含在前K个推荐中。
        衡量推荐系统的"查全率"，关注是否漏掉了用户可能喜欢的物品。
    """

    def __init__(self, k_list: Optional[List[int]] = None) -> None:
        """初始化Recall@K指标

        Args:
            k_list: K值列表，默认为[5, 10, 20]
        """
        super().__init__(name="recall", k_list=k_list)

    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个用户的Recall@K

        Args:
            y_true: 真实标签（1表示相关，0表示不相关）
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: Recall@K值
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        total_relevant = np.sum(y_true > 0)
        if total_relevant == 0 or k == 0:
            return 0.0

        top_k_labels = _sort_items_by_score(y_true, y_pred, k)
        hits = np.sum(top_k_labels > 0)
        return float(hits / total_relevant)


class F1AtK(BaseTopKMetric):
    """F1@K F1分数

    公式：
        F1@K = 2 * Precision@K * Recall@K / (Precision@K + Recall@K)

    业务含义：
        Precision和Recall的调和平均值，综合衡量推荐的精准度和查全率。
        当需要同时关注精准度和召回率时使用。
    """

    def __init__(self, k_list: Optional[List[int]] = None) -> None:
        """初始化F1@K指标

        Args:
            k_list: K值列表，默认为[5, 10, 20]
        """
        self._precision = PrecisionAtK(k_list=k_list)
        self._recall = RecallAtK(k_list=k_list)
        super().__init__(name="f1", k_list=k_list)

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        if hasattr(self, '_precision'):
            self._precision.reset()
        if hasattr(self, '_recall'):
            self._recall.reset()

    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个用户的F1@K

        Args:
            y_true: 真实标签
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: F1@K值
        """
        p = self._precision.calculate_at_k(y_true, y_pred, k)
        r = self._recall.calculate_at_k(y_true, y_pred, k)

        if p + r == 0:
            return 0.0
        return float(2 * p * r / (p + r))

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新累积状态"""
        super().update(y_true, y_pred, **kwargs)
        self._precision.update(y_true, y_pred, **kwargs)
        self._recall.update(y_true, y_pred, **kwargs)

    def compute(self) -> Dict[str, float]:
        """计算累积F1@K结果

        注意：F1通过累积的Precision和Recall均值计算，而非简单平均各用户F1。
        """
        super().compute()
        p_results = self._precision.compute()
        r_results = self._recall.compute()

        results = {}
        for k in self.k_list:
            metric_name = self._get_metric_name(k)
            p = p_results.get(self._precision._get_metric_name(k), 0.0)
            r = r_results.get(self._recall._get_metric_name(k), 0.0)
            if p + r > 0:
                results[metric_name] = 2 * p * r / (p + r)
            else:
                results[metric_name] = 0.0
        return results


class NDCGAtK(BaseTopKMetric):
    """NDCG@K 归一化折损累计增益

    公式：
        DCG@K = Σ_{i=1}^K (2^rel_i - 1) / log2(i+1)
        IDCG@K = 理想排序（按rel降序）下的DCG@K
        NDCG@K = DCG@K / IDCG@K

    其中：
        - rel_i: 第i个位置物品的相关性等级
        - log2(i+1): 位置折损因子，位置越靠后权重越低
        - IDCG: 归一化因子，使得NDCG范围在[0,1]之间

    业务含义：
        考虑位置权重的排序质量指标。排在前面的相关物品贡献更大，
        符合用户浏览习惯（从上往下看）。比Precision/Recall更细粒度，
        能区分相关物品在列表中的位置好坏。
    """

    def __init__(self, k_list: Optional[List[int]] = None) -> None:
        """初始化NDCG@K指标

        Args:
            k_list: K值列表，默认为[5, 10, 20]
        """
        super().__init__(name="ndcg", k_list=k_list)

    @staticmethod
    def _dcg_at_k(labels: np.ndarray, k: int) -> float:
        """计算DCG@K

        Args:
            labels: 排序后的相关性标签
            k: TopK值

        Returns:
            float: DCG值
        """
        k = min(k, len(labels))
        labels = labels[:k]
        gains = np.power(2, labels) - 1
        discounts = np.log2(np.arange(2, k + 2))
        return float(np.sum(gains / discounts))

    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个用户的NDCG@K

        Args:
            y_true: 真实相关性标签（可以是0/1二值，也可以是多级相关性）
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: NDCG@K值，范围[0,1]
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(y_true) == 0 or k == 0:
            return 0.0

        top_k_labels = _sort_items_by_score(y_true, y_pred, k)
        dcg = self._dcg_at_k(top_k_labels, k)

        ideal_labels = np.sort(y_true)[::-1][:k]
        idcg = self._dcg_at_k(ideal_labels, k)

        if idcg == 0:
            return 0.0
        return float(dcg / idcg)


class MAPAtK(BaseTopKMetric):
    """MAP@K 平均准确率均值

    公式：
        AP@K = (1/相关物品数) * Σ_{i=1}^K P(i) * rel(i)
        其中：
            - P(i): 前i个位置的Precision
            - rel(i): 第i个位置是否相关（0或1）
        MAP@K = 所有用户AP@K的均值

    业务含义：
        衡量排序整体质量的经典指标。对每个相关物品的位置都给予奖励，
        位置越靠前权重越大。是信息检索和推荐系统中最常用的排序指标之一。
    """

    def __init__(self, k_list: Optional[List[int]] = None) -> None:
        """初始化MAP@K指标

        Args:
            k_list: K值列表，默认为[5, 10, 20]
        """
        super().__init__(name="map", k_list=k_list)

    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个用户的AP@K

        Args:
            y_true: 真实标签
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: AP@K值
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        total_relevant = np.sum(y_true > 0)
        if total_relevant == 0 or k == 0:
            return 0.0

        top_k_labels = _sort_items_by_score(y_true, y_pred, k)

        hits = 0
        sum_precisions = 0.0
        for i, rel in enumerate(top_k_labels, start=1):
            if rel > 0:
                hits += 1
                sum_precisions += hits / i

        return float(sum_precisions / min(total_relevant, k))


class MRR(BaseMetric):
    """MRR 平均倒数排名

    公式：
        RR = 1 / 第一个相关物品的位置
        MRR = 所有用户RR的均值

    业务含义：
        关注第一个相关结果出现的位置。适用于"用户只需要找到一个满意结果"
        的场景，如问答系统、导航搜索等。位置越靠前，MRR越高。
    """

    def __init__(self) -> None:
        """初始化MRR指标"""
        super().__init__(name="mrr")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"count": 0, "sum": 0.0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> float:
        """计算单个用户的RR

        Args:
            y_true: 真实标签
            y_pred: 预测得分
            **kwargs: 其他参数

        Returns:
            float: RR值
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(y_true) == 0:
            return 0.0

        sorted_indices = np.argsort(-y_pred)
        for rank, idx in enumerate(sorted_indices, start=1):
            if y_true[idx] > 0:
                return 1.0 / rank

        return 0.0

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新MRR累积状态

        Args:
            y_true: 真实标签（一维或二维数组）
            y_pred: 预测得分
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.ndim == 1:
            users = [(y_true, y_pred)]
        else:
            users = list(zip(y_true, y_pred))

        for user_y_true, user_y_pred in users:
            rr = self.calculate(user_y_true, user_y_pred)
            self._states["sum"] += rr
            self._states["count"] += 1

    def compute(self) -> float:
        """计算MRR

        Returns:
            float: MRR值
        """
        super().compute()
        count = self._states["count"]
        if count > 0:
            return self._states["sum"] / count
        return 0.0


class AUC(BaseMetric):
    """AUC ROC曲线下面积

    公式：
        AUC = P(正样本预测分数 > 负样本预测分数)
        等价于ROC曲线（FPR vs TPR）下的面积。

    业务含义：
        二分类模型最常用的整体排序性能指标。衡量模型区分正负样本的能力：
        - AUC = 1.0: 完美分类
        - AUC = 0.5: 随机猜测
        - AUC < 0.5: 比随机还差（可能标签反了）

        优点是不依赖阈值选择，对类别不平衡不敏感。
        广泛用于CTR预估等点击预测任务。
    """

    def __init__(self) -> None:
        """初始化AUC指标"""
        super().__init__(name="auc")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"y_true": [], "y_pred": []}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> float:
        """计算AUC

        Args:
            y_true: 真实标签（0/1）
            y_pred: 预测概率/得分
            **kwargs: 其他参数

        Returns:
            float: AUC值，范围[0.5, 1]为正常
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(np.unique(y_true)) < 2:
            logger.warning("AUC计算需要至少一个正样本和一个负样本，返回0.5")
            return 0.5

        return float(roc_auc_score(y_true, y_pred))

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新AUC累积状态（收集所有样本最后统一计算）

        Args:
            y_true: 真实标签
            y_pred: 预测概率
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        self._states["y_true"].extend(y_true.tolist())
        self._states["y_pred"].extend(y_pred.tolist())

    def compute(self) -> float:
        """计算全局AUC

        Returns:
            float: AUC值
        """
        super().compute()
        y_true = np.asarray(self._states["y_true"])
        y_pred = np.asarray(self._states["y_pred"])

        if len(np.unique(y_true)) < 2:
            return 0.5

        return float(roc_auc_score(y_true, y_pred))


class LogLoss(BaseMetric):
    """LogLoss 对数损失（交叉熵损失）

    公式：
        LogLoss = -(1/N) * Σ [y_i * log(p_i) + (1-y_i) * log(1-p_i)]

    业务含义：
        衡量预测概率与真实标签的偏差，是二分类任务最常用的概率校准指标。
        LogLoss越小说明预测越准：
        - 预测越接近真实标签，损失越小
        - 对置信度高但预测错误的样本给予很大惩罚
        - 需要良好的概率校准性

        广泛用于CTR、CVR预估模型训练和评估。
    """

    def __init__(self) -> None:
        """初始化LogLoss指标"""
        super().__init__(name="logloss")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"y_true": [], "y_pred": []}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> float:
        """计算LogLoss

        Args:
            y_true: 真实标签（0/1）
            y_pred: 预测概率（0~1之间）
            **kwargs: 其他参数，可包含eps防数值溢出

        Returns:
            float: LogLoss值，越小越好
        """
        eps = kwargs.get("eps", 1e-7)
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred, dtype=np.float64)

        y_pred = np.clip(y_pred, eps, 1 - eps)
        return float(log_loss(y_true, y_pred))

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新LogLoss累积状态

        Args:
            y_true: 真实标签
            y_pred: 预测概率
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        self._states["y_true"].extend(y_true.tolist())
        self._states["y_pred"].extend(y_pred.tolist())

    def compute(self) -> float:
        """计算全局LogLoss

        Returns:
            float: LogLoss值
        """
        super().compute()
        return self.calculate(
            self._states["y_true"],
            self._states["y_pred"]
        )
