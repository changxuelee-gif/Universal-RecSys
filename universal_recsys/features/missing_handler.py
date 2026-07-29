"""缺失值处理模块

提供推荐系统特征工程中的缺失值填充功能，支持：
- 数值特征：均值填充、中位数填充、常数填充、前向/后向填充
- 类别特征：众数填充、默认值填充、新增"未知"类别
- 按列配置不同填充策略：通过字典为每列指定独立的填充方法
- 训练/推理一致性：fit在训练集计算统计量，transform应用于所有数据集

缺失值处理策略选择原则：
    - 均值填充：适用于近似正态分布、无明显异常值的数值特征
    - 中位数填充：适用于有异常值的数值特征（对异常值鲁棒）
    - 众数填充：适用于类别特征、离散数值特征
    - 常数填充：适用于业务含义明确的特征（如用0填充缺失的行为次数）
    - 新增类别：适用于类别特征中缺失本身有业务含义的情况
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


class MissingHandler:
    """缺失值处理器

    支持按列配置不同的填充策略，遵循scikit-learn API风格。
    fit阶段计算各列的填充值统计量（均值、中位数、众数等），
    transform阶段使用计算好的统计量填充缺失值，避免数据泄露。

    Attributes:
        numeric_strategy: 数值列默认填充策略，可选'mean'/'median'/'constant'
        categorical_strategy: 类别列默认填充策略，可选'mode'/'constant'/'unknown'
        numeric_fill_value: 数值列constant策略下的填充值，默认0
        categorical_fill_value: 类别列constant策略下的填充值，默认'unknown'
        column_strategies: 按列定制的填充策略字典，优先级高于默认策略
    """

    def __init__(
        self,
        numeric_strategy: str = 'median',
        categorical_strategy: str = 'mode',
        numeric_fill_value: float = 0.0,
        categorical_fill_value: str = 'unknown',
        column_strategies: Optional[Dict[str, Dict[str, Any]]] = None,
        numeric_columns: Optional[List[str]] = None,
        categorical_columns: Optional[List[str]] = None,
    ) -> None:
        """初始化缺失值处理器

        Args:
            numeric_strategy: 数值特征默认填充策略：
                - 'mean': 均值填充
                - 'median': 中位数填充（推荐，对异常值鲁棒）
                - 'constant': 常数填充，使用numeric_fill_value
            categorical_strategy: 类别特征默认填充策略：
                - 'mode': 众数填充（出现频率最高的值）
                - 'constant': 常数填充，使用categorical_fill_value
                - 'unknown': 新增"unknown"类别（将缺失视为独立类别）
            numeric_fill_value: 数值列常数填充时的填充值，默认0
            categorical_fill_value: 类别列常数填充时的填充值，默认'unknown'
            column_strategies: 按列定制的填充策略，格式示例：
                {
                    'age': {'strategy': 'mean'},
                    'gender': {'strategy': 'constant', 'fill_value': '未知'},
                    'price': {'strategy': 'median'}
                }
            numeric_columns: 指定数值列列表，None时自动识别
            categorical_columns: 指定类别列列表，None时自动识别
        """
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.numeric_fill_value = numeric_fill_value
        self.categorical_fill_value = categorical_fill_value
        self.column_strategies = column_strategies or {}
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns

        self._fill_values: Dict[str, Any] = {}
        self._is_fitted = False

        valid_numeric = ['mean', 'median', 'constant']
        valid_categorical = ['mode', 'constant', 'unknown']
        if numeric_strategy not in valid_numeric:
            raise ValueError(f"numeric_strategy必须是{valid_numeric}之一，当前: {numeric_strategy}")
        if categorical_strategy not in valid_categorical:
            raise ValueError(f"categorical_strategy必须是{valid_categorical}之一，当前: {categorical_strategy}")

    def _detect_column_types(self, df: pd.DataFrame) -> tuple[List[str], List[str]]:
        """自动识别数值列和类别列

        Args:
            df: 输入DataFrame

        Returns:
            (数值列列表, 类别列列表)
        """
        if self.numeric_columns is not None and self.categorical_columns is not None:
            return self.numeric_columns, self.categorical_columns

        numeric_cols = []
        categorical_cols = []

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)

        if self.numeric_columns is not None:
            numeric_cols = [c for c in self.numeric_columns if c in df.columns]
        if self.categorical_columns is not None:
            categorical_cols = [c for c in self.categorical_columns if c in df.columns]

        return numeric_cols, categorical_cols

    def fit(self, df: pd.DataFrame) -> 'MissingHandler':
        """拟合缺失值处理器，计算各列填充值

        仅使用训练集计算统计量（均值、中位数、众数），防止数据泄露。

        Args:
            df: 输入DataFrame（仅使用训练集拟合）

        Returns:
            self: 返回自身，支持链式调用
        """
        logger.info("开始拟合缺失值处理器...")

        self._fill_values = {}
        numeric_cols, categorical_cols = self._detect_column_types(df)

        for col in numeric_cols:
            if col not in df.columns:
                continue

            col_config = self.column_strategies.get(col, {})
            strategy = col_config.get('strategy', self.numeric_strategy)
            fill_value = col_config.get('fill_value', self.numeric_fill_value)

            series = df[col].dropna()
            if len(series) == 0:
                self._fill_values[col] = fill_value
                logger.warning(f"列 {col} 全为缺失值，使用填充值 {fill_value}")
                continue

            if strategy == 'mean':
                self._fill_values[col] = series.mean()
            elif strategy == 'median':
                self._fill_values[col] = series.median()
            elif strategy == 'constant':
                self._fill_values[col] = fill_value
            else:
                self._fill_values[col] = series.median()

            logger.debug(f"数值列 {col}: 策略={strategy}, 填充值={self._fill_values[col]:.4f}")

        for col in categorical_cols:
            if col not in df.columns:
                continue

            col_config = self.column_strategies.get(col, {})
            strategy = col_config.get('strategy', self.categorical_strategy)
            fill_value = col_config.get('fill_value', self.categorical_fill_value)

            series = df[col].dropna()
            if len(series) == 0:
                self._fill_values[col] = fill_value
                logger.warning(f"列 {col} 全为缺失值，使用填充值 {fill_value}")
                continue

            if strategy == 'mode':
                mode_vals = series.mode()
                self._fill_values[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else fill_value
            elif strategy in ['constant', 'unknown']:
                self._fill_values[col] = fill_value
            else:
                mode_vals = series.mode()
                self._fill_values[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else fill_value

            logger.debug(f"类别列 {col}: 策略={strategy}, 填充值={self._fill_values[col]}")

        self._is_fitted = True
        logger.info(f"缺失值处理器拟合完成，共处理 {len(self._fill_values)} 列")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用缺失值填充

        Args:
            df: 输入DataFrame

        Returns:
            填充后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()方法拟合处理器")

        logger.info("开始应用缺失值填充...")

        df = df.copy()
        missing_stats = {}

        for col, fill_val in self._fill_values.items():
            if col not in df.columns:
                continue

            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_stats[col] = missing_count
                df[col] = df[col].fillna(fill_val)

                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].astype(float)

        if missing_stats:
            logger.info(f"填充缺失值统计:")
            for col, count in missing_stats.items():
                logger.info(f"  {col}: {count} 个缺失值填充为 {self._fill_values[col]}")
        else:
            logger.info("未发现缺失值")

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """拟合并应用缺失值填充

        Args:
            df: 输入DataFrame

        Returns:
            填充后的DataFrame
        """
        return self.fit(df).transform(df)

    def get_fill_values(self) -> Dict[str, Any]:
        """获取各列填充值

        Returns:
            列名到填充值的映射字典
        """
        return self._fill_values.copy()

    def add_missing_indicator(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """添加缺失值指示特征

        对于重要特征，缺失本身可能包含信息（如用户未填写年龄可能暗示特定行为模式），
        此时可以添加一个二值特征表示该值是否缺失。

        Args:
            df: 输入DataFrame
            columns: 需要添加指示符的列名列表，None表示所有有缺失的列

        Returns:
            添加了缺失指示特征的DataFrame
        """
        df = df.copy()
        cols_to_process = columns if columns else [c for c in df.columns if df[c].isna().any()]

        for col in cols_to_process:
            if col in df.columns:
                indicator_col = f"{col}_is_missing"
                df[indicator_col] = df[col].isna().astype(int)
                logger.debug(f"添加缺失指示特征: {indicator_col}")

        return df

    def save(self, path: Union[str, Path]) -> None:
        """保存缺失值处理器到文件

        Args:
            path: 保存路径
        """
        path = Path(path)
        state = {
            'numeric_strategy': self.numeric_strategy,
            'categorical_strategy': self.categorical_strategy,
            'numeric_fill_value': self.numeric_fill_value,
            'categorical_fill_value': self.categorical_fill_value,
            'column_strategies': self.column_strategies,
            'numeric_columns': self.numeric_columns,
            'categorical_columns': self.categorical_columns,
            'fill_values': self._fill_values,
            'is_fitted': self._is_fitted,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        logger.info(f"MissingHandler已保存到 {path}")

    def load(self, path: Union[str, Path]) -> 'MissingHandler':
        """从文件加载缺失值处理器

        Args:
            path: 加载路径

        Returns:
            self
        """
        path = Path(path)
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.numeric_strategy = state['numeric_strategy']
        self.categorical_strategy = state['categorical_strategy']
        self.numeric_fill_value = state['numeric_fill_value']
        self.categorical_fill_value = state['categorical_fill_value']
        self.column_strategies = state['column_strategies']
        self.numeric_columns = state['numeric_columns']
        self.categorical_columns = state['categorical_columns']
        self._fill_values = state['fill_values']
        self._is_fitted = state['is_fitted']
        logger.info(f"MissingHandler已从 {path} 加载")
        return self
