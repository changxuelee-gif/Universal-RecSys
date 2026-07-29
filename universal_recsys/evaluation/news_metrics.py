"""资讯场景专属评估指标模块

实现新闻资讯、内容推荐场景特有的业务指标，包括：
- 阅读完成率：衡量内容是否吸引用户读完
- 平均停留时长：衡量内容对用户的吸引力/内容长度适配
- 点赞率：衡量内容质量/用户认可度
- 收藏率：衡量内容价值/复用性
- 转发率：衡量内容传播力

这些指标反映用户对内容的满意度和 engagement（参与度），是资讯类产品的核心指标。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np

from .base_metrics import BaseMetric
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ReadCompletionRate(BaseMetric):
    """阅读完成率

    公式：
        阅读完成率 = 阅读完成数 / 点击数

    业务含义：
        衡量用户点击资讯后是否完整阅读，反映内容质量、标题与内容匹配度。
        - 完成率高：标题党少，内容质量好，符合用户预期
        - 完成率低：可能是标题党、内容质量差、或者内容过长不适合碎片化阅读
        - 是资讯类产品最重要的指标之一，直接反映内容消费体验

    典型值：
        - 短资讯（<500字）：40%~70%
        - 中等文章（500-2000字）：25%~45%
        - 长文/深度报道：15%~30%
    """

    def __init__(self) -> None:
        """初始化阅读完成率指标"""
        super().__init__(name="read_completion_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"clicks": 0, "completions": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算阅读完成率

        Args:
            y_true: 真实标签（1=阅读完成，0=未完成）
                     这里的y_true应该是点击后的样本（已过滤掉未点击的）
            y_pred: 预测值（不使用）
            **kwargs: click_mask可用于指定哪些是点击样本

        Returns:
            float: 阅读完成率，范围[0,1]
        """
        click_mask = kwargs.get("click_mask", None)

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool)
            y_true = np.asarray(y_true)[click_mask]
        else:
            y_true = np.asarray(y_true)

        clicks = len(y_true)
        completions = int(np.sum(y_true > 0))

        if clicks == 0:
            return 0.0
        return float(completions / clicks)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新阅读完成率累积状态

        Args:
            y_true: 真实阅读完成标签
            y_pred: 预测值
            **kwargs: click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        click_mask = kwargs.get("click_mask", None)
        y_true = np.asarray(y_true).flatten()

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool).flatten()
            y_true = y_true[click_mask]

        self._states["clicks"] += len(y_true)
        self._states["completions"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积阅读完成率

        Returns:
            float: 阅读完成率
        """
        super().compute()
        clicks = self._states["clicks"]
        completions = self._states["completions"]

        if clicks == 0:
            return 0.0
        return float(completions / clicks)


class AvgStayDuration(BaseMetric):
    """平均停留时长

    公式：
        平均停留时长 = Σ(停留时长) / 点击数（或阅读数）
        单位通常为秒

    业务含义：
        衡量用户在内容上花费的时间，是内容吸引力的重要指标。
        - 时长较长：内容有吸引力，用户愿意花时间阅读
        - 时长过短：内容不感兴趣、或者用户快速划走
        - 注意需要结合完读率一起看：如果时长很长但完读率低，可能是内容难理解
        - 需要考虑内容长度：长文章天然停留时间长

    典型值：
        - 短新闻：30秒~2分钟
        - 普通文章：1~5分钟
        - 深度/干货内容：5~15分钟
    """

    def __init__(self) -> None:
        """初始化平均停留时长指标"""
        super().__init__(name="avg_stay_duration")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"total_duration": 0.0, "count": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算平均停留时长

        Args:
            y_true: 不使用y_true，使用durations参数
            y_pred: 预测值（不使用）
            **kwargs: 必须包含durations（停留时长数组，单位秒），
                     可选click_mask指定点击样本

        Returns:
            float: 平均停留时长（秒）
        """
        durations = kwargs.get("durations", None)
        click_mask = kwargs.get("click_mask", None)

        if durations is None:
            raise ValueError("平均停留时长计算需要提供durations参数（停留时长，秒）")

        durations = np.asarray(durations, dtype=np.float64)

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool)
            durations = durations[click_mask]

        count = len(durations)
        total_duration = float(np.sum(durations))

        if count == 0:
            return 0.0
        return float(total_duration / count)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新平均停留时长累积状态

        Args:
            y_true: 不使用
            y_pred: 不使用
            **kwargs: durations，click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        durations = kwargs.get("durations", None)
        click_mask = kwargs.get("click_mask", None)

        if durations is None:
            return

        durations = np.asarray(durations, dtype=np.float64).flatten()

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool).flatten()
            durations = durations[click_mask]

        self._states["total_duration"] += float(np.sum(durations))
        self._states["count"] += len(durations)

    def compute(self) -> float:
        """计算累积平均停留时长

        Returns:
            float: 平均停留时长（秒）
        """
        super().compute()
        total_duration = self._states["total_duration"]
        count = self._states["count"]

        if count == 0:
            return 0.0
        return float(total_duration / count)


class LikeRate(BaseMetric):
    """点赞率

    公式：
        点赞率 = 点赞数 / 阅读数（或点击数）

    业务含义：
        衡量用户对内容的认可和喜爱程度，是内容质量的正向反馈指标。
        - 点赞是低成本的正反馈行为，代表用户"认同"或"欣赏"
        - 高点赞率内容通常适合做热门推荐、二次传播
        - 不同内容品类点赞率差异大（娱乐类高、严肃新闻低）

    典型值：
        - 普通资讯：1%~5%
        - 优质/情感类内容：5%~15%
        - 爆款内容：15%以上
    """

    def __init__(self, mode: str = "read") -> None:
        """初始化点赞率指标

        Args:
            mode: 分母口径
                - 'read': 点赞数/阅读数（默认，更准确）
                - 'click': 点赞数/点击数
        """
        assert mode in ["read", "click"], f"不支持的mode: {mode}"
        self.mode = mode
        super().__init__(name="like_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"denominator": 0, "likes": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算点赞率

        Args:
            y_true: 真实点赞标签（1=点赞，0=未点赞）
            y_pred: 预测值（不使用）
            **kwargs: read_mask或click_mask用于指定分母样本

        Returns:
            float: 点赞率，范围[0,1]
        """
        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        y_true = np.asarray(y_true)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            y_true = y_true[mask]

        denominator = len(y_true)
        likes = int(np.sum(y_true > 0))

        if denominator == 0:
            return 0.0
        return float(likes / denominator)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新点赞率累积状态

        Args:
            y_true: 真实点赞标签
            y_pred: 预测值
            **kwargs: read_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool).flatten()
            y_true = y_true[mask]

        self._states["denominator"] += len(y_true)
        self._states["likes"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积点赞率

        Returns:
            float: 点赞率
        """
        super().compute()
        denominator = self._states["denominator"]
        likes = self._states["likes"]

        if denominator == 0:
            return 0.0
        return float(likes / denominator)


class CollectRate(BaseMetric):
    """收藏率

    公式：
        收藏率 = 收藏数 / 阅读数

    业务含义：
        衡量内容对用户的"长期价值"，代表用户认为内容有用、之后可能需要回看。
        - 收藏是比点赞更强的正反馈，说明内容有实用价值或收藏价值
        - 高收藏率内容通常是：教程、攻略、干货、资料类
        - 收藏内容是用户的"私人金库"，复访率高
        - 收藏率高的内容适合做"猜你喜欢"、"再次阅读"等推荐

    典型值：
        - 普通资讯：0.5%~2%
        - 干货/实用内容：3%~10%
        - 资料/工具类内容：10%以上
    """

    def __init__(self, mode: str = "read") -> None:
        """初始化收藏率指标

        Args:
            mode: 分母口径，'read'或'click'
        """
        assert mode in ["read", "click"], f"不支持的mode: {mode}"
        self.mode = mode
        super().__init__(name="collect_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"denominator": 0, "collects": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算收藏率

        Args:
            y_true: 真实收藏标签（1=收藏，0=未收藏）
            y_pred: 预测值（不使用）
            **kwargs: read_mask或click_mask

        Returns:
            float: 收藏率，范围[0,1]
        """
        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        y_true = np.asarray(y_true)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            y_true = y_true[mask]

        denominator = len(y_true)
        collects = int(np.sum(y_true > 0))

        if denominator == 0:
            return 0.0
        return float(collects / denominator)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新收藏率累积状态

        Args:
            y_true: 真实收藏标签
            y_pred: 预测值
            **kwargs: read_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool).flatten()
            y_true = y_true[mask]

        self._states["denominator"] += len(y_true)
        self._states["collects"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积收藏率

        Returns:
            float: 收藏率
        """
        super().compute()
        denominator = self._states["denominator"]
        collects = self._states["collects"]

        if denominator == 0:
            return 0.0
        return float(collects / denominator)


class ShareRate(BaseMetric):
    """转发率（分享率）

    公式：
        转发率 = 转发数 / 阅读数

    业务含义：
        衡量内容的传播力和社交价值，是最高级别的用户认可之一。
        - 用户愿意分享到社交网络，说明内容让用户有"传播欲"
        - 高转发率是爆款内容的核心特征，能带来大量自然流量
        - 转发率高的内容类型：情感共鸣类、热点话题、实用干货、搞笑娱乐
        - 转发是内容平台增长的重要引擎（病毒式传播）

    典型值：
        - 普通内容：0.1%~1%
        - 优质内容：1%~5%
        - 爆款/刷屏内容：5%以上
    """

    def __init__(self, mode: str = "read") -> None:
        """初始化转发率指标

        Args:
            mode: 分母口径，'read'或'click'
        """
        assert mode in ["read", "click"], f"不支持的mode: {mode}"
        self.mode = mode
        super().__init__(name="share_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"denominator": 0, "shares": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算转发率

        Args:
            y_true: 真实转发标签（1=转发，0=未转发）
            y_pred: 预测值（不使用）
            **kwargs: read_mask或click_mask

        Returns:
            float: 转发率，范围[0,1]
        """
        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        y_true = np.asarray(y_true)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            y_true = y_true[mask]

        denominator = len(y_true)
        shares = int(np.sum(y_true > 0))

        if denominator == 0:
            return 0.0
        return float(shares / denominator)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新转发率累积状态

        Args:
            y_true: 真实转发标签
            y_pred: 预测值
            **kwargs: read_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "read":
            mask = kwargs.get("read_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool).flatten()
            y_true = y_true[mask]

        self._states["denominator"] += len(y_true)
        self._states["shares"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积转发率

        Returns:
            float: 转发率
        """
        super().compute()
        denominator = self._states["denominator"]
        shares = self._states["shares"]

        if denominator == 0:
            return 0.0
        return float(shares / denominator)
