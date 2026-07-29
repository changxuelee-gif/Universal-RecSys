"""评估指标基类模块

定义所有评估指标的抽象基类，统一指标计算接口。
支持两种计算模式：
1. 单次计算模式：直接调用calculate(y_true, y_pred)计算单个批次的指标
2. 累积计算模式：通过update()批量更新数据，最后调用compute()获取累积结果

典型用法：
    >>> metric = SomeMetric()
    >>> # 累积模式
    >>> for batch in dataloader:
    ...     metric.update(batch.y_true, batch.y_pred)
    >>> result = metric.compute()
    >>> # 单次模式
    >>> result = metric.calculate(y_true, y_pred)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..utils.logger import get_logger

logger = get_logger(__name__)


class BaseMetric(ABC):
    """评估指标抽象基类

    所有评估指标都必须继承此类并实现抽象方法。
    提供统一的计算接口和累积计算能力。

    Attributes:
        name: 指标名称，用于结果展示
        _accumulated: 是否已进入累积计算模式
        _states: 累积计算所需的状态变量字典
    """

    def __init__(self, name: str) -> None:
        """初始化指标基类

        Args:
            name: 指标名称
        """
        self.name = name
        self._accumulated = False
        self._states: Dict[str, Any] = {}
        self.reset()
        logger.debug(f"指标 {name} 初始化完成")

    @abstractmethod
    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> float:
        """单次计算指标值

        直接对输入数据计算指标，不影响累积状态。

        Args:
            y_true: 真实标签，形状为(n_samples,)或(n_samples, n_classes)
            y_pred: 预测值，形状与y_true对应
            **kwargs: 其他计算参数

        Returns:
            float: 指标计算结果
        """
        raise NotImplementedError("子类必须实现calculate方法")

    @abstractmethod
    def reset(self) -> None:
        """重置累积计算状态

        清空所有累积数据，准备新一轮计算。
        子类必须调用super().reset()确保基类状态正确重置。
        """
        self._accumulated = False
        self._states = {}

    @abstractmethod
    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新累积状态

        将一个批次的数据加入累积计算。首次调用时会自动重置状态。

        Args:
            y_true: 真实标签
            y_pred: 预测值
            **kwargs: 其他计算参数
        """
        if not self._accumulated:
            self.reset()
            self._accumulated = True

    @abstractmethod
    def compute(self) -> float:
        """计算累积指标结果

        基于所有通过update()累积的数据计算最终指标值。

        Returns:
            float: 累积计算的指标结果

        Raises:
            RuntimeError: 如果没有调用update()累积任何数据
        """
        if not self._accumulated:
            raise RuntimeError(f"指标{self.name}尚未累积任何数据，请先调用update()")

    def __repr__(self) -> str:
        """返回指标的字符串表示"""
        return f"{self.__class__.__name__}(name={self.name})"


class BaseTopKMetric(BaseMetric):
    """TopK排序指标基类

    用于需要计算多个K值（如@5, @10, @20）的排序指标。
    自动为每个K值管理独立的累积状态。

    Attributes:
        k_list: K值列表，如[5, 10, 20]
    """

    def __init__(self, name: str, k_list: Optional[List[int]] = None) -> None:
        """初始化TopK指标基类

        Args:
            name: 指标名称前缀，如"precision"
            k_list: K值列表，默认为[5, 10, 20]
        """
        if k_list is None:
            k_list = [5, 10, 20]
        self.k_list = sorted(k_list)
        self.max_k = max(self.k_list)
        super().__init__(name=name)

    def _get_metric_name(self, k: int) -> str:
        """获取带K值的指标名称

        Args:
            k: TopK的K值

        Returns:
            str: 如"precision@10"
        """
        return f"{self.name}@{k}"

    def reset(self) -> None:
        """重置所有K值的累积状态"""
        super().reset()
        self._states = {k: {"count": 0, "sum": 0.0} for k in self.k_list}

    @abstractmethod
    def calculate_at_k(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        k: int
    ) -> float:
        """计算单个K值的指标（单用户/单批次）

        Args:
            y_true: 真实标签
            y_pred: 预测得分
            k: TopK值

        Returns:
            float: 单个K值的指标结果
        """
        raise NotImplementedError("子类必须实现calculate_at_k方法")

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> Dict[str, float]:
        """计算所有K值的指标结果（单用户/单批次）

        Args:
            y_true: 真实标签
            y_pred: 预测得分
            **kwargs: 其他参数

        Returns:
            Dict[str, float]: {metric_name@k: value} 格式的结果字典
        """
        results = {}
        for k in self.k_list:
            metric_name = self._get_metric_name(k)
            results[metric_name] = self.calculate_at_k(y_true, y_pred, k)
        return results

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新所有K值的累积状态

        Args:
            y_true: 真实标签（可以是单用户或多用户）
            y_pred: 预测得分
            **kwargs: 其他参数

        注意：
            如果y_true是二维数组（多用户），会按行分别计算每个用户的指标，
            然后累积平均。
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.ndim == 1:
            users = [(y_true, y_pred)]
        else:
            users = list(zip(y_true, y_pred))

        for user_y_true, user_y_pred in users:
            for k in self.k_list:
                val = self.calculate_at_k(user_y_true, user_y_pred, k)
                self._states[k]["sum"] += val
                self._states[k]["count"] += 1

    def compute(self) -> Dict[str, float]:
        """计算所有K值的累积平均结果

        Returns:
            Dict[str, float]: {metric_name@k: avg_value} 格式的结果字典
        """
        super().compute()
        results = {}
        for k in self.k_list:
            metric_name = self._get_metric_name(k)
            count = self._states[k]["count"]
            if count > 0:
                results[metric_name] = self._states[k]["sum"] / count
            else:
                results[metric_name] = 0.0
        return results
