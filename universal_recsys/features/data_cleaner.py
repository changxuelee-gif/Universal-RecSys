"""数据清洗模块

提供推荐系统数据预处理的基础清洗功能，包括：
- 异常值检测与处理：基于IQR方法的异常值检测，支持裁剪/删除/填充三种处理策略
- 重复数据去除：基于指定列组合去重，保留首次出现的记录
- 格式统一：日期格式标准化、数值类型转换、字符串清洗

IQR异常值检测原理：
    四分位距（IQR）= Q3 - Q1（75%分位数 - 25%分位数）
    异常值定义为：小于 Q1 - k*IQR 或大于 Q3 + k*IQR 的值
    通常k=1.5为中度异常，k=3为极端异常
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from datetime import datetime

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """数据清洗器

    提供一站式数据清洗功能，支持链式调用，遵循scikit-learn API风格。
    所有处理步骤可以通过配置灵活启用或禁用。

    Attributes:
        iqr_factor: IQR异常值检测的系数k，默认1.5
        outlier_strategy: 异常值处理策略，可选'clip'(裁剪)/'remove'(删除)/'fill'(填充)
        fill_value: 填充策略下的填充值，默认None（使用中位数填充）
        duplicate_subset: 去重依据的列名列表，默认None（所有列）
        date_columns: 需要解析为日期格式的列名列表
        numeric_columns: 需要转换为数值类型的列名列表
        string_columns: 需要清洗的字符串列名列表（去空格、统一大小写等）
    """

    def __init__(
        self,
        iqr_factor: float = 1.5,
        outlier_strategy: str = 'clip',
        fill_value: Optional[float] = None,
        duplicate_subset: Optional[List[str]] = None,
        date_columns: Optional[List[str]] = None,
        numeric_columns: Optional[List[str]] = None,
        string_columns: Optional[List[str]] = None,
        date_format: Optional[str] = None,
    ) -> None:
        """初始化数据清洗器

        Args:
            iqr_factor: IQR异常值检测系数，默认1.5（1.5倍IQR外为中度异常）
            outlier_strategy: 异常值处理策略：
                - 'clip': 将异常值裁剪到边界值（推荐，保留数据量）
                - 'remove': 删除包含异常值的行（可能丢失信息）
                - 'fill': 用指定值或中位数填充（适用于异常值为噪声的情况）
            fill_value: fill策略下的填充值，None时使用中位数填充
            duplicate_subset: 去重列名列表，None表示所有列完全相同才去重
            date_columns: 日期列名列表，这些列将被解析为datetime类型
            numeric_columns: 数值列名列表，这些列将被强制转换为数值类型
            string_columns: 字符串列名列表，将进行去空格、统一小写等清洗
            date_format: 日期格式字符串，None时自动推断
        """
        self.iqr_factor = iqr_factor
        self.outlier_strategy = outlier_strategy
        self.fill_value = fill_value
        self.duplicate_subset = duplicate_subset
        self.date_columns = date_columns or []
        self.numeric_columns = numeric_columns or []
        self.string_columns = string_columns or []
        self.date_format = date_format

        self._outlier_bounds: Dict[str, Dict[str, float]] = {}
        self._is_fitted = False

        valid_strategies = ['clip', 'remove', 'fill']
        if outlier_strategy not in valid_strategies:
            raise ValueError(f"outlier_strategy必须是{valid_strategies}之一，当前: {outlier_strategy}")

    def fit(self, df: pd.DataFrame) -> 'DataCleaner':
        """拟合数据清洗器，计算异常值边界等统计信息

        基于训练集计算统计量，避免数据泄露。

        Args:
            df: 输入DataFrame（仅使用训练集拟合）

        Returns:
            self: 返回自身，支持链式调用
        """
        logger.info("开始拟合数据清洗器...")

        self._outlier_bounds = {}

        numeric_cols = self.numeric_columns if self.numeric_columns else df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            if col not in df.columns:
                logger.warning(f"列 {col} 不在数据中，跳过")
                continue

            series = df[col].dropna()
            if len(series) == 0:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - self.iqr_factor * iqr
            upper_bound = q3 + self.iqr_factor * iqr

            self._outlier_bounds[col] = {
                'lower': lower_bound,
                'upper': upper_bound,
                'q1': q1,
                'q3': q3,
                'median': series.median()
            }

            logger.debug(f"列 {col}: 异常值范围 [{lower_bound:.2f}, {upper_bound:.2f}]")

        self._is_fitted = True
        logger.info(f"数据清洗器拟合完成，共处理 {len(self._outlier_bounds)} 个数值列")
        return self

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理异常值

        Args:
            df: 输入DataFrame

        Returns:
            处理后的DataFrame
        """
        if not self._outlier_bounds:
            return df

        df = df.copy()
        rows_to_remove = set()

        for col, bounds in self._outlier_bounds.items():
            if col not in df.columns:
                continue

            lower = bounds['lower']
            upper = bounds['upper']
            median = bounds['median']
            fill_val = self.fill_value if self.fill_value is not None else median

            if self.outlier_strategy == 'clip':
                df[col] = df[col].clip(lower=lower, upper=upper)
                n_clipped = ((df[col] == lower) | (df[col] == upper)).sum()
                logger.debug(f"列 {col}: 裁剪 {n_clipped} 个异常值")

            elif self.outlier_strategy == 'remove':
                mask = (df[col] < lower) | (df[col] > upper)
                rows_to_remove.update(df[mask].index.tolist())
                logger.debug(f"列 {col}: 标记 {mask.sum()} 行待删除")

            elif self.outlier_strategy == 'fill':
                mask = (df[col] < lower) | (df[col] > upper)
                df.loc[mask, col] = fill_val
                logger.debug(f"列 {col}: 填充 {mask.sum()} 个异常值为 {fill_val:.2f}")

        if self.outlier_strategy == 'remove' and rows_to_remove:
            df = df.drop(index=list(rows_to_remove))
            logger.info(f"删除 {len(rows_to_remove)} 行包含异常值的数据")

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """去除重复数据

        Args:
            df: 输入DataFrame

        Returns:
            去重后的DataFrame
        """
        before_count = len(df)
        df = df.drop_duplicates(subset=self.duplicate_subset, keep='first').reset_index(drop=True)
        after_count = len(df)
        removed = before_count - after_count
        if removed > 0:
            logger.info(f"去除 {removed} 条重复数据（共 {before_count} 条）")
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """解析日期格式

        Args:
            df: 输入DataFrame

        Returns:
            日期列解析后的DataFrame
        """
        df = df.copy()
        for col in self.date_columns:
            if col not in df.columns:
                logger.warning(f"日期列 {col} 不在数据中，跳过")
                continue
            try:
                df[col] = pd.to_datetime(df[col], format=self.date_format, errors='coerce')
                na_count = df[col].isna().sum()
                if na_count > 0:
                    logger.warning(f"日期列 {col} 有 {na_count} 个值解析失败")
            except Exception as e:
                logger.error(f"解析日期列 {col} 失败: {e}")
        return df

    def _convert_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """转换数值类型

        Args:
            df: 输入DataFrame

        Returns:
            数值类型转换后的DataFrame
        """
        df = df.copy()
        for col in self.numeric_columns:
            if col not in df.columns:
                logger.warning(f"数值列 {col} 不在数据中，跳过")
                continue
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _clean_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗字符串列

        处理内容：
        - 去除首尾空格
        - 统一为小写（可选，这里保留原大小写但去除多余空格）
        - 替换连续空白字符为单个空格

        Args:
            df: 输入DataFrame

        Returns:
            字符串清洗后的DataFrame
        """
        df = df.copy()
        for col in self.string_columns:
            if col not in df.columns:
                logger.warning(f"字符串列 {col} 不在数据中，跳过")
                continue
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.strip()
                df[col] = df[col].str.replace(r'\s+', ' ', regex=True)
                df[col] = df[col].replace('nan', np.nan)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用数据清洗

        Args:
            df: 输入DataFrame

        Returns:
            清洗后的DataFrame
        """
        logger.info("开始应用数据清洗...")
        start_len = len(df)

        df = self._convert_numeric(df)
        df = self._parse_dates(df)
        df = self._clean_strings(df)
        df = self._handle_outliers(df)
        df = self._remove_duplicates(df)

        end_len = len(df)
        logger.info(f"数据清洗完成，原始数据 {start_len} 条，清洗后 {end_len} 条")
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """拟合并应用数据清洗

        Args:
            df: 输入DataFrame

        Returns:
            清洗后的DataFrame
        """
        return self.fit(df).transform(df)

    def get_outlier_stats(self) -> Dict[str, Any]:
        """获取异常值统计信息

        Returns:
            各列的异常值边界统计
        """
        return self._outlier_bounds.copy()

    def save(self, path: Union[str, Path]) -> None:
        """保存数据清洗器到文件

        Args:
            path: 保存路径
        """
        path = Path(path)
        state = {
            'iqr_factor': self.iqr_factor,
            'outlier_strategy': self.outlier_strategy,
            'fill_value': self.fill_value,
            'duplicate_subset': self.duplicate_subset,
            'date_columns': self.date_columns,
            'numeric_columns': self.numeric_columns,
            'string_columns': self.string_columns,
            'date_format': self.date_format,
            'outlier_bounds': self._outlier_bounds,
            'is_fitted': self._is_fitted,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        logger.info(f"DataCleaner已保存到 {path}")

    def load(self, path: Union[str, Path]) -> 'DataCleaner':
        """从文件加载数据清洗器

        Args:
            path: 加载路径

        Returns:
            self
        """
        path = Path(path)
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.iqr_factor = state['iqr_factor']
        self.outlier_strategy = state['outlier_strategy']
        self.fill_value = state['fill_value']
        self.duplicate_subset = state['duplicate_subset']
        self.date_columns = state['date_columns']
        self.numeric_columns = state['numeric_columns']
        self.string_columns = state['string_columns']
        self.date_format = state['date_format']
        self._outlier_bounds = state['outlier_bounds']
        self._is_fitted = state['is_fitted']
        logger.info(f"DataCleaner已从 {path} 加载")
        return self
