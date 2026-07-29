"""短视频/多媒体场景专属评估指标模块

实现短视频、直播、长视频等多媒体推荐场景特有的业务指标，包括：
- 播放率：点击后是否真正开始播放
- 完播率：视频是否被完整看完（短视频核心指标）
- 平均播放时长：衡量内容消费时长
- 点赞率：用户认可度
- 评论率：用户参与度/讨论度
- 分享率：传播力

短视频场景核心指标链路：曝光 -> 点击 -> 播放 -> 完播 -> 互动（点赞/评论/分享）
完播率是短视频推荐最重要的质量指标，直接影响推荐权重。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np

from .base_metrics import BaseMetric
from ..utils.logger import get_logger

logger = get_logger(__name__)


class PlayRate(BaseMetric):
    """播放率

    公式：
        播放率 = 播放数 / 点击数

    业务含义：
        衡量用户点击后视频是否成功开始播放，反映：
        - 视频加载速度和播放体验（加载慢会导致用户退出）
        - 封面/标题与视频首帧的匹配度（首帧劝退）
        - 用户是否有观看意愿（误触、好奇点击后马上退出不算播放）

    注意：
        通常播放有一个阈值定义（如播放超过3秒才算有效播放），
        不同平台定义不同，这里假设y_true=1代表达到有效播放标准。

    典型值：70%~95%
    """

    def __init__(self) -> None:
        """初始化播放率指标"""
        super().__init__(name="play_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"clicks": 0, "plays": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算播放率

        Args:
            y_true: 真实播放标签（1=有效播放，0=未播放）
                     样本应为点击后的样本
            y_pred: 预测值（不使用）
            **kwargs: click_mask用于指定点击样本

        Returns:
            float: 播放率，范围[0,1]
        """
        click_mask = kwargs.get("click_mask", None)

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool)
            y_true = np.asarray(y_true)[click_mask]
        else:
            y_true = np.asarray(y_true)

        clicks = len(y_true)
        plays = int(np.sum(y_true > 0))

        if clicks == 0:
            return 0.0
        return float(plays / clicks)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新播放率累积状态

        Args:
            y_true: 真实播放标签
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
        self._states["plays"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积播放率

        Returns:
            float: 播放率
        """
        super().compute()
        clicks = self._states["clicks"]
        plays = self._states["plays"]

        if clicks == 0:
            return 0.0
        return float(plays / clicks)


class CompletePlayRate(BaseMetric):
    """完播率

    公式：
        完播率 = 完播数 / 播放数

    业务含义：
        短视频场景最核心的质量指标，衡量视频是否被用户完整看完。
        - 完播率是短视频推荐算法权重最高的指标之一
        - 完播率高说明视频内容紧凑、吸引人、节奏好
        - 前3秒钩子决定用户是否继续看，整体质量决定是否看完
        - 不同时长视频完播率差异大：15秒视频完播率远高于1分钟视频

    完播标准定义：
        - 播放进度 >= 90% 或 95%（最常用）
        - 播放到视频结尾
        这里假设y_true=1代表达到完播标准。

    典型值：
        - 15秒以内短视频：30%~60%
        - 30秒~1分钟视频：20%~40%
        - 1~3分钟视频：10%~25%
        - 3分钟以上：<15%
    """

    def __init__(self) -> None:
        """初始化完播率指标"""
        super().__init__(name="complete_play_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"plays": 0, "completes": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算完播率

        Args:
            y_true: 真实完播标签（1=完播，0=未看完）
                     样本应为有效播放后的样本
            y_pred: 预测值（不使用）
            **kwargs: play_mask用于指定播放样本

        Returns:
            float: 完播率，范围[0,1]
        """
        play_mask = kwargs.get("play_mask", kwargs.get("click_mask", None))

        if play_mask is not None:
            play_mask = np.asarray(play_mask, dtype=bool)
            y_true = np.asarray(y_true)[play_mask]
        else:
            y_true = np.asarray(y_true)

        plays = len(y_true)
        completes = int(np.sum(y_true > 0))

        if plays == 0:
            return 0.0
        return float(completes / plays)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新完播率累积状态

        Args:
            y_true: 真实完播标签
            y_pred: 预测值
            **kwargs: play_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        play_mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
        y_true = np.asarray(y_true).flatten()

        if play_mask is not None:
            play_mask = np.asarray(play_mask, dtype=bool).flatten()
            y_true = y_true[play_mask]

        self._states["plays"] += len(y_true)
        self._states["completes"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积完播率

        Returns:
            float: 完播率
        """
        super().compute()
        plays = self._states["plays"]
        completes = self._states["completes"]

        if plays == 0:
            return 0.0
        return float(completes / plays)


class AvgPlayDuration(BaseMetric):
    """平均播放时长

    公式：
        平均播放时长 = Σ(播放时长) / 播放数
        单位：秒

    业务含义：
        衡量用户在视频上实际观看的时间长度。
        - 时长越长，说明内容越吸引用户
        - 结合视频总时长，可计算平均播放进度（播放率）
        - 比完播率更细粒度：即使没看完，但看了大部分也算有效消费
        - 长视频场景（如影视、知识付费）尤其重要

    相关衍生指标：
        - 平均播放进度 = 平均播放时长 / 视频平均时长
        - 有效播放率：播放超过X秒的比例（如30秒）

    典型值：
        - 短视频场景：平均播放时长为视频时长的40%~70%
    """

    def __init__(self) -> None:
        """初始化平均播放时长指标"""
        super().__init__(name="avg_play_duration")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"total_duration": 0.0, "plays": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算平均播放时长

        Args:
            y_true: 不使用，使用durations参数
            y_pred: 预测值（不使用）
            **kwargs: 必须包含durations（播放时长数组，单位秒），
                     可选play_mask指定有效播放样本

        Returns:
            float: 平均播放时长（秒）
        """
        durations = kwargs.get("durations", None)
        play_mask = kwargs.get("play_mask", None)

        if durations is None:
            raise ValueError("平均播放时长计算需要提供durations参数（播放时长，秒）")

        durations = np.asarray(durations, dtype=np.float64)

        if play_mask is not None:
            play_mask = np.asarray(play_mask, dtype=bool)
            durations = durations[play_mask]

        plays = len(durations)
        total_duration = float(np.sum(durations))

        if plays == 0:
            return 0.0
        return float(total_duration / plays)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新平均播放时长累积状态

        Args:
            y_true: 不使用
            y_pred: 不使用
            **kwargs: durations，play_mask
        """
        super().update(y_true, y_pred, **kwargs)

        durations = kwargs.get("durations", None)
        play_mask = kwargs.get("play_mask", None)

        if durations is None:
            return

        durations = np.asarray(durations, dtype=np.float64).flatten()

        if play_mask is not None:
            play_mask = np.asarray(play_mask, dtype=bool).flatten()
            durations = durations[play_mask]

        self._states["total_duration"] += float(np.sum(durations))
        self._states["plays"] += len(durations)

    def compute(self) -> float:
        """计算累积平均播放时长

        Returns:
            float: 平均播放时长（秒）
        """
        super().compute()
        total_duration = self._states["total_duration"]
        plays = self._states["plays"]

        if plays == 0:
            return 0.0
        return float(total_duration / plays)


class VideoLikeRate(BaseMetric):
    """点赞率（视频）

    公式：
        点赞率 = 点赞数 / 播放数

    业务含义：
        衡量用户对视频内容的认可和喜爱。
        - 点赞是短视频最基础的互动行为
        - 高点赞视频更容易进入更大流量池
        - 点赞率是视频质量的重要信号，影响推荐权重
        - 不同内容类型点赞率差异大：颜值/才艺/治愈类点赞率高，知识类偏低

    典型值：
        - 普通视频：1%~5%
        - 优质视频：5%~10%
        - 爆款视频：10%以上
    """

    def __init__(self, mode: str = "play") -> None:
        """初始化视频点赞率指标

        Args:
            mode: 分母口径，'play'（默认）或'click'
        """
        assert mode in ["play", "click"], f"不支持的mode: {mode}"
        self.mode = mode
        super().__init__(name="video_like_rate")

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
            **kwargs: play_mask或click_mask

        Returns:
            float: 点赞率，范围[0,1]
        """
        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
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
            **kwargs: play_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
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


class CommentRate(BaseMetric):
    """评论率

    公式：
        评论率 = 评论数 / 播放数

    业务含义：
        衡量视频引发用户讨论和互动的能力。
        - 评论是比点赞更强的互动，说明用户有表达欲
        - 高评论率通常意味着视频有争议性、话题性、共鸣感
        - 评论区本身也是内容消费的一部分，能提升用户停留时长
        - 引导评论（如"你怎么看？"）可以提升评论率，但需注意评论质量
        - 争议性话题、情感类、社会类内容评论率高

    典型值：
        - 普通视频：0.1%~1%
        - 话题性/争议性视频：1%~5%
        - 爆款互动视频：5%以上
    """

    def __init__(self, mode: str = "play") -> None:
        """初始化评论率指标

        Args:
            mode: 分母口径，'play'或'click'
        """
        assert mode in ["play", "click"], f"不支持的mode: {mode}"
        self.mode = mode
        super().__init__(name="comment_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"denominator": 0, "comments": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算评论率

        Args:
            y_true: 真实评论标签（1=评论，0=未评论）
            y_pred: 预测值（不使用）
            **kwargs: play_mask或click_mask

        Returns:
            float: 评论率，范围[0,1]
        """
        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        y_true = np.asarray(y_true)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            y_true = y_true[mask]

        denominator = len(y_true)
        comments = int(np.sum(y_true > 0))

        if denominator == 0:
            return 0.0
        return float(comments / denominator)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新评论率累积状态

        Args:
            y_true: 真实评论标签
            y_pred: 预测值
            **kwargs: play_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool).flatten()
            y_true = y_true[mask]

        self._states["denominator"] += len(y_true)
        self._states["comments"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积评论率

        Returns:
            float: 评论率
        """
        super().compute()
        denominator = self._states["denominator"]
        comments = self._states["comments"]

        if denominator == 0:
            return 0.0
        return float(comments / denominator)


class ShareRate(BaseMetric):
    """分享率（转发率）

    公式：
        分享率 = 分享数 / 播放数

    业务含义：
        衡量视频的传播力和社交价值，是最高级别的用户认可之一。
        - 用户愿意分享给朋友/社交平台，说明视频让用户有强烈传播欲
        - 高分享率是爆款视频的核心特征，带来大量站外/社交裂变流量
        - 转发代表视频"值得分享"：搞笑、治愈、有用、共鸣、装逼
        - 分享带来的新用户留存通常更高（社交背书）

    典型值：
        - 普通视频：0.1%~0.5%
        - 优质视频：0.5%~2%
        - 刷屏爆款：2%以上
    """

    def __init__(self, mode: str = "play") -> None:
        """初始化分享率指标

        Args:
            mode: 分母口径，'play'或'click'
        """
        assert mode in ["play", "click"], f"不支持的mode: {mode}"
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
        """计算分享率

        Args:
            y_true: 真实分享标签（1=分享，0=未分享）
            y_pred: 预测值（不使用）
            **kwargs: play_mask或click_mask

        Returns:
            float: 分享率，范围[0,1]
        """
        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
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
        """批量更新分享率累积状态

        Args:
            y_true: 真实分享标签
            y_pred: 预测值
            **kwargs: play_mask/click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "play":
            mask = kwargs.get("play_mask", kwargs.get("click_mask", None))
        else:
            mask = kwargs.get("click_mask", None)

        if mask is not None:
            mask = np.asarray(mask, dtype=bool).flatten()
            y_true = y_true[mask]

        self._states["denominator"] += len(y_true)
        self._states["shares"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积分享率

        Returns:
            float: 分享率
        """
        super().compute()
        denominator = self._states["denominator"]
        shares = self._states["shares"]

        if denominator == 0:
            return 0.0
        return float(shares / denominator)
