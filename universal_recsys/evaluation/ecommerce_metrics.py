"""电商场景专属评估指标模块

实现电商推荐场景特有的业务指标，包括：
- CTR点击率：衡量曝光到点击的转化效率
- 加购率：衡量点击到加购的转化效率
- CVR转化率：衡量点击/曝光到购买的转化效率
- GMV预估：预估成交金额
- 客单价预估：预估人均消费金额

这些指标直接关联电商核心业务目标（GMV、转化率），是电商推荐系统优化的核心方向。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_metrics import BaseMetric
from ..utils.logger import get_logger

logger = get_logger(__name__)


class CTR(BaseMetric):
    """CTR 点击率 (Click-Through Rate)

    公式：
        CTR = 点击数 / 曝光数

    业务含义：
        衡量推荐结果对用户的吸引力，是推荐系统最基础的指标。
        - CTR越高，说明推荐的商品越能引起用户兴趣
        - 不同位置的CTR差异大，通常需要分位置统计
        - 是电商漏斗的第一环，直接影响后续所有转化

    典型值：
        - 首页推荐：5%~15%
        - 详情页推荐：3%~8%
        - 广告场景：1%~3%
    """

    def __init__(self) -> None:
        """初始化CTR指标"""
        super().__init__(name="ctr")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"impressions": 0, "clicks": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算CTR

        Args:
            y_true: 真实点击标签（1=点击，0=未点击）
            y_pred: 预测值（CTR计算不使用）
            **kwargs: 其他参数

        Returns:
            float: CTR值，范围[0,1]
        """
        y_true = np.asarray(y_true)
        impressions = len(y_true)
        clicks = int(np.sum(y_true > 0))

        if impressions == 0:
            return 0.0
        return float(clicks / impressions)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新CTR累积状态

        Args:
            y_true: 真实点击标签
            y_pred: 预测值（不使用）
        """
        super().update(y_true, y_pred, **kwargs)
        y_true = np.asarray(y_true).flatten()

        self._states["impressions"] += len(y_true)
        self._states["clicks"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积CTR

        Returns:
            float: CTR值
        """
        super().compute()
        impressions = self._states["impressions"]
        clicks = self._states["clicks"]

        if impressions == 0:
            return 0.0
        return float(clicks / impressions)


class AddToCartRate(BaseMetric):
    """加购率 (Add-to-Cart Rate)

    公式：
        加购率 = 加购数 / 点击数

    业务含义：
        衡量用户点击商品后加入购物车的比例，反映商品详情页对用户购买意愿的激发程度。
        - 加购率高说明商品符合用户预期，详情页有说服力
        - 是从"兴趣"到"购买意向"转化的关键中间指标
        - 受商品价格、评价、详情页质量等因素影响

    典型值：3%~15%
    """

    def __init__(self) -> None:
        """初始化加购率指标"""
        super().__init__(name="add_to_cart_rate")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"clicks": 0, "add_carts": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算加购率

        Args:
            y_true: 真实加购标签（1=加购，0=未加购）
                     注意：这里的y_true应该是点击后的样本（即已过滤掉未点击的）
            y_pred: 预测值（不使用）
            **kwargs: 其他参数，可包含click_mask指定哪些是点击样本

        Returns:
            float: 加购率值，范围[0,1]
        """
        click_mask = kwargs.get("click_mask", None)

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool)
            y_true = np.asarray(y_true)[click_mask]
        else:
            y_true = np.asarray(y_true)

        clicks = len(y_true)
        add_carts = int(np.sum(y_true > 0))

        if clicks == 0:
            return 0.0
        return float(add_carts / clicks)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新加购率累积状态

        Args:
            y_true: 真实加购标签
            y_pred: 预测值
            **kwargs: 可包含click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        click_mask = kwargs.get("click_mask", None)
        y_true = np.asarray(y_true).flatten()

        if click_mask is not None:
            click_mask = np.asarray(click_mask, dtype=bool).flatten()
            y_true = y_true[click_mask]

        self._states["clicks"] += len(y_true)
        self._states["add_carts"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积加购率

        Returns:
            float: 加购率值
        """
        super().compute()
        clicks = self._states["clicks"]
        add_carts = self._states["add_carts"]

        if clicks == 0:
            return 0.0
        return float(add_carts / clicks)


class CVR(BaseMetric):
    """CVR 转化率 (Conversion Rate)

    公式（两种口径）：
        CVR (点击转化率) = 购买数 / 点击数
        CVR (曝光转化率) = 购买数 / 曝光数

    业务含义：
        衡量最终转化为购买的效率，是电商最核心的业务指标之一。
        - 直接关联GMV，是推荐系统优化的终极目标之一
        - 点击转化率（CVR）反映商品从被看到到最终购买的转化
        - 曝光转化率（也叫CTCVR）反映整个漏斗的效率

    典型值：
        - 点击转化率：1%~5%
        - 曝光转化率：0.1%~1%

    Args:
        mode: 转化率计算模式
            - 'click': 点击转化率 = buy/click（默认）
            - 'impression': 曝光转化率 = buy/impression
    """

    def __init__(self, mode: str = "click") -> None:
        """初始化CVR指标

        Args:
            mode: 'click' 或 'impression'
        """
        assert mode in ["click", "impression"], f"不支持的mode: {mode}"
        self.mode = mode
        name = "cvr" if mode == "click" else "ctcvr"
        super().__init__(name=name)

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"denominator": 0, "buys": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> float:
        """计算CVR

        Args:
            y_true: 真实购买标签（1=购买，0=未购买）
            y_pred: 预测值（不使用）
            **kwargs: mode为'click'时可提供click_mask

        Returns:
            float: CVR值，范围[0,1]
        """
        if self.mode == "click":
            click_mask = kwargs.get("click_mask", None)
            if click_mask is not None:
                click_mask = np.asarray(click_mask, dtype=bool)
                y_true = np.asarray(y_true)[click_mask]
            else:
                y_true = np.asarray(y_true)
        else:
            y_true = np.asarray(y_true)

        denominator = len(y_true)
        buys = int(np.sum(y_true > 0))

        if denominator == 0:
            return 0.0
        return float(buys / denominator)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Optional[Union[List, np.ndarray]] = None,
        **kwargs: Any
    ) -> None:
        """批量更新CVR累积状态

        Args:
            y_true: 真实购买标签
            y_pred: 预测值
            **kwargs: mode为'click'时可提供click_mask
        """
        super().update(y_true, y_pred, **kwargs)

        y_true = np.asarray(y_true).flatten()

        if self.mode == "click":
            click_mask = kwargs.get("click_mask", None)
            if click_mask is not None:
                click_mask = np.asarray(click_mask, dtype=bool).flatten()
                y_true = y_true[click_mask]

        self._states["denominator"] += len(y_true)
        self._states["buys"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积CVR

        Returns:
            float: CVR值
        """
        super().compute()
        denominator = self._states["denominator"]
        buys = self._states["buys"]

        if denominator == 0:
            return 0.0
        return float(buys / denominator)


class GMV(BaseMetric):
    """GMV 商品交易总额预估 (Gross Merchandise Volume)

    公式：
        GMV = Σ (预测购买概率 * 商品价格)
        或实际GMV = Σ (实际购买 * 商品价格)

    业务含义：
        GMV是电商平台最重要的北极星指标，代表成交总金额。
        - 预估GMV用于评估推荐算法对平台成交额的贡献
        - 是电商推荐系统优化的核心目标（相比点击率，GMV更直接反映商业价值）
        - 结合价格因素，避免一味推荐便宜高转化商品而忽略高价值商品
    """

    def __init__(self) -> None:
        """初始化GMV指标"""
        super().__init__(name="gmv")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"predicted_gmv": 0.0, "actual_gmv": 0.0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> Dict[str, float]:
        """计算GMV

        Args:
            y_true: 真实购买标签（0/1）
            y_pred: 预测购买概率
            **kwargs: 必须包含prices参数（商品价格数组）

        Returns:
            Dict[str, float]: {'predicted_gmv': 预估值, 'actual_gmv': 实际值}
        """
        prices = kwargs.get("prices", None)
        if prices is None:
            raise ValueError("GMV计算需要提供prices参数（商品价格）")

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        prices = np.asarray(prices, dtype=np.float64)

        predicted_gmv = float(np.sum(y_pred * prices))
        actual_gmv = float(np.sum(y_true * prices))

        return {"predicted_gmv": predicted_gmv, "actual_gmv": actual_gmv}

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新GMV累积状态

        Args:
            y_true: 真实购买标签
            y_pred: 预测购买概率
            **kwargs: 必须包含prices参数
        """
        super().update(y_true, y_pred, **kwargs)

        result = self.calculate(y_true, y_pred, **kwargs)
        self._states["predicted_gmv"] += result["predicted_gmv"]
        self._states["actual_gmv"] += result["actual_gmv"]

    def compute(self) -> Dict[str, float]:
        """计算累积GMV

        Returns:
            Dict[str, float]: {'predicted_gmv': 预估GMV, 'actual_gmv': 实际GMV}
        """
        super().compute()
        return {
            "predicted_gmv": self._states["predicted_gmv"],
            "actual_gmv": self._states["actual_gmv"]
        }


class AvgOrderValue(BaseMetric):
    """客单价预估 (Average Order Value / AOV)

    公式：
        客单价 = GMV / 购买用户数（或购买订单数）

    业务含义：
        衡量平均每个购买用户贡献的金额，反映用户消费能力和商品结构。
        - 高客单价意味着用户购买高价商品或购买件数多
        - 提升客单价可以通过组合推荐、凑单推荐、满减活动等方式
        - 与转化率共同决定GMV：GMV = 流量 * 转化率 * 客单价
    """

    def __init__(self) -> None:
        """初始化客单价指标"""
        super().__init__(name="avg_order_value")

    def reset(self) -> None:
        """重置累积状态"""
        super().reset()
        self._states = {"gmv": 0.0, "buy_users": 0}

    def calculate(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> float:
        """计算客单价

        Args:
            y_true: 真实购买标签（0/1）
            y_pred: 预测购买概率（用于预估客单价时）
            **kwargs: prices（商品价格），user_ids（用户ID用于去重），
                     mode='predicted'或'actual'（默认actual）

        Returns:
            float: 客单价
        """
        prices = kwargs.get("prices", None)
        user_ids = kwargs.get("user_ids", None)
        mode = kwargs.get("mode", "actual")

        if prices is None:
            raise ValueError("客单价计算需要提供prices参数")

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        prices = np.asarray(prices, dtype=np.float64)

        if mode == "predicted":
            gmv = float(np.sum(y_pred * prices))
            if user_ids is not None:
                buy_probs = pd.DataFrame({
                    "user_id": np.asarray(user_ids),
                    "prob": y_pred
                }).groupby("user_id")["prob"].sum().values
                buy_users = int(np.sum(buy_probs > 0.5))
            else:
                buy_users = int(np.sum(y_pred > 0.5))
        else:
            gmv = float(np.sum(y_true * prices))
            if user_ids is not None:
                buy_users = len(set(np.asarray(user_ids)[y_true > 0]))
            else:
                buy_users = int(np.sum(y_true > 0))

        if buy_users == 0:
            return 0.0
        return float(gmv / buy_users)

    def update(
        self,
        y_true: Union[List, np.ndarray],
        y_pred: Union[List, np.ndarray],
        **kwargs: Any
    ) -> None:
        """批量更新客单价累积状态

        Args:
            y_true: 真实购买标签
            y_pred: 预测购买概率
            **kwargs: prices, user_ids等
        """
        super().update(y_true, y_pred, **kwargs)

        prices = kwargs.get("prices", None)
        user_ids = kwargs.get("user_ids", None)

        if prices is None:
            return

        y_true = np.asarray(y_true).flatten()
        prices = np.asarray(prices, dtype=np.float64).flatten()

        actual_gmv = float(np.sum(y_true * prices))
        self._states["gmv"] += actual_gmv

        if user_ids is not None:
            user_ids = np.asarray(user_ids).flatten()
            buy_users = set(np.asarray(user_ids)[y_true > 0])
            self._states["buy_users"] += len(buy_users)
        else:
            self._states["buy_users"] += int(np.sum(y_true > 0))

    def compute(self) -> float:
        """计算累积客单价

        Returns:
            float: 客单价
        """
        super().compute()
        gmv = self._states["gmv"]
        buy_users = self._states["buy_users"]

        if buy_users == 0:
            return 0.0
        return float(gmv / buy_users)
