"""特征归一化模块

提供推荐系统中数值特征的归一化/标准化方法，包括：
- MinMaxScaler：最小最大归一化，缩放到[0,1]区间
- StandardScaler：Z-score标准化，均值0方差1
- RobustScaler：基于分位数的鲁棒归一化，对异常值不敏感

归一化方法选择原则：
    - MinMaxScaler：适用于已知特征范围、无极端异常值的情况（如图像像素、比例特征）
    - StandardScaler：适用于近似正态分布、后续使用距离度量或梯度下降的模型（如神经网络、线性模型）
    - RobustScaler：适用于包含异常值的特征（如用户行为次数、价格等长尾分布数据）

为什么需要归一化？
    1. 梯度下降收敛更快：不同特征尺度一致时，损失函数等高线更接近圆形
    2. 距离度量公平：KNN、K-Means等基于距离的模型中，大尺度特征不会主导距离
    3. 正则化有效：L1/L2正则化对各特征权重的惩罚尺度一致
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


class MinMaxScaler:
    """最小最大归一化器

    将特征缩放到[0, 1]区间（可自定义feature_range）。
    公式：x_scaled = (x - min) / (max - min)

    注意：对异常值敏感，如果存在极端值，大部分数据会被压缩到很小的区间。

    Attributes:
        feature_range: 目标范围，默认(0, 1)
        clip: 是否裁剪超出范围的值，默认True
    """

    def __init__(self, feature_range: tuple = (0.0, 1.0), clip: bool = True) -> None:
        """初始化MinMax归一化器

        Args:
            feature_range: 归一化后的目标范围，默认(0, 1)
            clip: 变换时是否裁剪超出[0,1]的值，默认True
        """
        self.feature_range = feature_range
        self.clip = clip
        self._min: Dict[str, float] = {}
        self._max: Dict[str, float] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'MinMaxScaler':
        """拟合归一化器，计算每列的最小值和最大值

        Args:
            df: 输入DataFrame（仅使用训练集拟合）
            columns: 需要归一化的列，None则自动选择所有数值列

        Returns:
            self
        """
        logger.info(f"开始拟合MinMaxScaler...")
        self._min = {}
        self._max = {}

        cols = columns if columns else df.select_dtypes(include=[np.number]).columns.tolist()

        for col in cols:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue
            series = df[col].dropna()
            if len(series) == 0:
                continue
            self._min[col] = float(series.min())
            self._max[col] = float(series.max())
            logger.debug(f"列 {col}: min={self._min[col]:.4f}, max={self._max[col]:.4f}")

        self._is_fitted = True
        logger.info(f"MinMaxScaler拟合完成，共 {len(self._min)} 列")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用MinMax归一化

        Args:
            df: 输入DataFrame

        Returns:
            归一化后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()
        range_min, range_max = self.feature_range

        for col in self._min:
            if col not in df.columns:
                continue
            min_val = self._min[col]
            max_val = self._max[col]

            if max_val - min_val < 1e-10:
                df[col] = range_min
            else:
                scaled = (df[col] - min_val) / (max_val - min_val)
                scaled = scaled * (range_max - range_min) + range_min
                if self.clip:
                    scaled = scaled.clip(range_min, range_max)
                df[col] = scaled

        return df

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """拟合并应用归一化"""
        return self.fit(df, columns).transform(df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """反向转换，将归一化后的值还原为原始值

        Args:
            df: 归一化后的DataFrame

        Returns:
            原始尺度的DataFrame
        """
        df = df.copy()
        range_min, range_max = self.feature_range
        for col in self._min:
            if col not in df.columns:
                continue
            min_val = self._min[col]
            max_val = self._max[col]
            unscaled = (df[col] - range_min) / (range_max - range_min)
            df[col] = unscaled * (max_val - min_val) + min_val
        return df

    def save(self, path: Union[str, Path]) -> None:
        """保存归一化器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'min': self._min,
                'max': self._max,
                'feature_range': self.feature_range,
                'clip': self.clip
            }, f)

    def load(self, path: Union[str, Path]) -> 'MinMaxScaler':
        """加载归一化器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._min = data['min']
        self._max = data['max']
        self.feature_range = data['feature_range']
        self.clip = data['clip']
        self._is_fitted = True
        return self


class StandardScaler:
    """Z-score标准化器

    将特征标准化为均值0、标准差1的分布。
    公式：z = (x - mean) / std

    适用于：
    - 特征近似正态分布
    - 使用梯度下降优化的模型（神经网络、线性回归、逻辑回归）
    - SVM、KNN等基于距离的模型

    Attributes:
        with_mean: 是否减去均值，默认True
        with_std: 是否除以标准差，默认True
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        """初始化Standard标准化器

        Args:
            with_mean: 是否中心化（减去均值）
            with_std: 是否缩放（除以标准差）
        """
        self.with_mean = with_mean
        self.with_std = with_std
        self._mean: Dict[str, float] = {}
        self._std: Dict[str, float] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'StandardScaler':
        """拟合标准化器，计算均值和标准差

        Args:
            df: 输入DataFrame
            columns: 需要标准化的列，None则自动选择所有数值列

        Returns:
            self
        """
        logger.info(f"开始拟合StandardScaler...")
        self._mean = {}
        self._std = {}

        cols = columns if columns else df.select_dtypes(include=[np.number]).columns.tolist()

        for col in cols:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue
            series = df[col].dropna()
            if len(series) == 0:
                continue
            self._mean[col] = float(series.mean())
            std_val = float(series.std())
            self._std[col] = std_val if std_val > 1e-10 else 1.0
            logger.debug(f"列 {col}: mean={self._mean[col]:.4f}, std={self._std[col]:.4f}")

        self._is_fitted = True
        logger.info(f"StandardScaler拟合完成，共 {len(self._mean)} 列")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用Z-score标准化

        Args:
            df: 输入DataFrame

        Returns:
            标准化后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()

        for col in self._mean:
            if col not in df.columns:
                continue
            x = df[col]
            if self.with_mean:
                x = x - self._mean[col]
            if self.with_std:
                x = x / self._std[col]
            df[col] = x

        return df

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """拟合并应用标准化"""
        return self.fit(df, columns).transform(df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """反向转换，将标准化后的值还原

        Args:
            df: 标准化后的DataFrame

        Returns:
            原始尺度的DataFrame
        """
        df = df.copy()
        for col in self._mean:
            if col not in df.columns:
                continue
            x = df[col]
            if self.with_std:
                x = x * self._std[col]
            if self.with_mean:
                x = x + self._mean[col]
            df[col] = x
        return df

    def save(self, path: Union[str, Path]) -> None:
        """保存标准化器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'mean': self._mean,
                'std': self._std,
                'with_mean': self.with_mean,
                'with_std': self.with_std
            }, f)

    def load(self, path: Union[str, Path]) -> 'StandardScaler':
        """加载标准化器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._mean = data['mean']
        self._std = data['std']
        self.with_mean = data['with_mean']
        self.with_std = data['with_std']
        self._is_fitted = True
        return self


class RobustScaler:
    """鲁棒归一化器

    使用中位数和四分位距（IQR）进行缩放，对异常值不敏感。
    公式：x_scaled = (x - median) / IQR
    其中 IQR = Q3 - Q1（75%分位数 - 25%分位数）

    适用于包含异常值的特征，如：
    - 用户行为次数（点击、购买等，长尾分布）
    - 价格、收入等经济数据
    - 播放量、阅读量等统计数据

    Attributes:
        with_centering: 是否减去中位数，默认True
        with_scaling: 是否除以IQR，默认True
        quantile_range: 分位数范围，默认(25.0, 75.0)即IQR
    """

    def __init__(
        self,
        with_centering: bool = True,
        with_scaling: bool = True,
        quantile_range: tuple = (25.0, 75.0)
    ) -> None:
        """初始化鲁棒归一化器

        Args:
            with_centering: 是否减去中位数
            with_scaling: 是否除以IQR
            quantile_range: 用于计算尺度的分位数范围，默认(25, 75)
        """
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self._median: Dict[str, float] = {}
        self._scale: Dict[str, float] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'RobustScaler':
        """拟合鲁棒归一化器，计算中位数和IQR

        Args:
            df: 输入DataFrame
            columns: 需要归一化的列，None则自动选择所有数值列

        Returns:
            self
        """
        logger.info(f"开始拟合RobustScaler...")
        self._median = {}
        self._scale = {}

        cols = columns if columns else df.select_dtypes(include=[np.number]).columns.tolist()
        q_low, q_high = self.quantile_range

        for col in cols:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue
            series = df[col].dropna()
            if len(series) == 0:
                continue

            median = float(series.median())
            q1 = float(series.quantile(q_low / 100.0))
            q3 = float(series.quantile(q_high / 100.0))
            iqr = q3 - q1

            self._median[col] = median
            self._scale[col] = iqr if iqr > 1e-10 else 1.0
            logger.debug(f"列 {col}: median={median:.4f}, IQR={self._scale[col]:.4f}")

        self._is_fitted = True
        logger.info(f"RobustScaler拟合完成，共 {len(self._median)} 列")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用鲁棒归一化

        Args:
            df: 输入DataFrame

        Returns:
            归一化后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()

        for col in self._median:
            if col not in df.columns:
                continue
            x = df[col]
            if self.with_centering:
                x = x - self._median[col]
            if self.with_scaling:
                x = x / self._scale[col]
            df[col] = x

        return df

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """拟合并应用归一化"""
        return self.fit(df, columns).transform(df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """反向转换，还原为原始尺度

        Args:
            df: 归一化后的DataFrame

        Returns:
            原始尺度的DataFrame
        """
        df = df.copy()
        for col in self._median:
            if col not in df.columns:
                continue
            x = df[col]
            if self.with_scaling:
                x = x * self._scale[col]
            if self.with_centering:
                x = x + self._median[col]
            df[col] = x
        return df

    def save(self, path: Union[str, Path]) -> None:
        """保存归一化器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'median': self._median,
                'scale': self._scale,
                'with_centering': self.with_centering,
                'with_scaling': self.with_scaling,
                'quantile_range': self.quantile_range
            }, f)

    def load(self, path: Union[str, Path]) -> 'RobustScaler':
        """加载归一化器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._median = data['median']
        self._scale = data['scale']
        self.with_centering = data['with_centering']
        self.with_scaling = data['with_scaling']
        self.quantile_range = data['quantile_range']
        self._is_fitted = True
        return self


class LogTransformer:
    """对数变换器

    对长尾分布特征进行对数变换，使其更接近正态分布。
    公式：x_log = log(x + offset)
    常用于：价格、销量、播放量、用户行为次数等右偏分布。

    Attributes:
        offset: 偏移量，避免log(0)，默认1.0
        base: 对数底数，默认e（自然对数）
    """

    def __init__(self, offset: float = 1.0, base: float = np.e) -> None:
        """初始化对数变换器

        Args:
            offset: 偏移量，处理0值
            base: 对数底数，np.e为自然对数，10为常用对数，2为二进制对数
        """
        self.offset = offset
        self.base = base
        self._is_fitted = True
        self._columns: List[str] = []

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'LogTransformer':
        """拟合变换器（对数变换无需统计量，仅记录列名）

        Args:
            df: 输入DataFrame
            columns: 需要变换的列

        Returns:
            self
        """
        cols = columns if columns else df.select_dtypes(include=[np.number]).columns.tolist()
        self._columns = [c for c in cols if c in df.columns]
        logger.info(f"LogTransformer记录列: {self._columns}")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用对数变换

        Args:
            df: 输入DataFrame

        Returns:
            变换后的DataFrame
        """
        df = df.copy()
        cols = self._columns if self._columns else df.select_dtypes(include=[np.number]).columns.tolist()
        for col in cols:
            if col in df.columns:
                df[col] = np.log(df[col] + self.offset) / np.log(self.base)
        return df

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """拟合并应用变换"""
        return self.fit(df, columns).transform(df)

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """反向变换（指数变换）

        Args:
            df: 对数变换后的DataFrame

        Returns:
            原始尺度的DataFrame
        """
        df = df.copy()
        cols = self._columns if self._columns else df.select_dtypes(include=[np.number]).columns.tolist()
        for col in cols:
            if col in df.columns:
                df[col] = np.power(self.base, df[col]) - self.offset
        return df

    def save(self, path: Union[str, Path]) -> None:
        """保存变换器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'offset': self.offset,
                'base': self.base,
                'columns': self._columns
            }, f)

    def load(self, path: Union[str, Path]) -> 'LogTransformer':
        """加载变换器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.offset = data['offset']
        self.base = data['base']
        self._columns = data['columns']
        self._is_fitted = True
        return self
