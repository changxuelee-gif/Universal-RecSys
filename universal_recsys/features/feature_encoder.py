"""特征编码模块

提供推荐系统中常用的类别特征编码方法，包括：
- LabelEncoder：标签编码，将类别映射为整数ID
- OneHotEncoder：独热编码，将类别转换为0/1向量
- TargetEncoder：目标编码，用目标变量的统计量编码类别，带平滑防过拟合

编码方法选择原则：
    - LabelEncoder：适用于树模型（LightGBM/XGBoost）、嵌入层输入的ID类特征
    - OneHotEncoder：适用于线性模型、类别数较少的特征（<10），缺点是维度爆炸
    - TargetEncoder：适用于高基数类别特征，通过目标统计量编码，需注意平滑防泄露

TargetEncoder平滑原理：
    对于类别c，编码值 = (count(c) * mean(y|c) + smoothing * global_mean) / (count(c) + smoothing)
    其中：
    - count(c)是类别c的样本数
    - mean(y|c)是类别c的目标均值
    - global_mean是全局目标均值
    - smoothing是平滑系数，样本数少时收缩到全局均值
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from collections import defaultdict

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


class LabelEncoder:
    """标签编码器

    将类别型特征映射为连续整数ID（从0开始）。
    支持未知类别处理，推理时遇到未见过的类别可以映射为特殊ID。

    Attributes:
        unknown_value: 未知类别的编码值，默认-1
        min_frequency: 最小出现频率，低于此频率的类别映射为rare类别
    """

    def __init__(self, unknown_value: int = -1, min_frequency: int = 1) -> None:
        """初始化标签编码器

        Args:
            unknown_value: 未知类别编码值，默认-1
            min_frequency: 最小出现频次，低于此值的类别合并为__rare__类别
        """
        self.unknown_value = unknown_value
        self.min_frequency = min_frequency
        self._mapping: Dict[str, Dict[Any, int]] = {}
        self._reverse_mapping: Dict[str, Dict[int, Any]] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'LabelEncoder':
        """拟合标签编码器

        Args:
            df: 输入DataFrame
            columns: 需要编码的列名列表

        Returns:
            self
        """
        logger.info(f"开始拟合LabelEncoder，列: {columns}")
        self._mapping = {}
        self._reverse_mapping = {}

        for col in columns:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue

            value_counts = df[col].astype(str).value_counts()
            valid_categories = value_counts[value_counts >= self.min_frequency].index.tolist()

            mapping = {}
            reverse_mapping = {}
            for idx, cat in enumerate(valid_categories):
                mapping[cat] = idx
                reverse_mapping[idx] = cat

            if self.min_frequency > 1:
                mapping['__rare__'] = len(valid_categories)
                reverse_mapping[len(valid_categories)] = '__rare__'

            self._mapping[col] = mapping
            self._reverse_mapping[col] = reverse_mapping
            logger.debug(f"列 {col}: {len(mapping)} 个类别")

        self._is_fitted = True
        logger.info(f"LabelEncoder拟合完成")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用标签编码

        Args:
            df: 输入DataFrame

        Returns:
            编码后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()
        for col, mapping in self._mapping.items():
            if col not in df.columns:
                continue
            encoded = df[col].astype(str).map(mapping).fillna(self.unknown_value).astype(int)
            df[col] = encoded
        return df

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """拟合并应用标签编码"""
        return self.fit(df, columns).transform(df)

    def inverse_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """反向转换，将整数ID映射回原始类别

        Args:
            df: 编码后的DataFrame
            columns: 需要反向转换的列，None表示所有已编码列

        Returns:
            原始类别DataFrame
        """
        df = df.copy()
        cols = columns if columns else list(self._reverse_mapping.keys())
        for col in cols:
            if col in self._reverse_mapping and col in df.columns:
                reverse_map = self._reverse_mapping[col]
                unknown_val = len(reverse_map)
                df[col] = df[col].map(lambda x: reverse_map.get(x, '__unknown__'))
        return df

    def get_vocab_size(self, col: str) -> int:
        """获取指定列的词汇表大小（类别数）"""
        return len(self._mapping.get(col, {}))

    def save(self, path: Union[str, Path]) -> None:
        """保存编码器到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'mapping': self._mapping,
                'reverse_mapping': self._reverse_mapping,
                'unknown_value': self.unknown_value,
                'min_frequency': self.min_frequency
            }, f)
        logger.info(f"LabelEncoder已保存到 {path}")

    def load(self, path: Union[str, Path]) -> 'LabelEncoder':
        """从文件加载编码器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._mapping = data['mapping']
        self._reverse_mapping = data['reverse_mapping']
        self.unknown_value = data['unknown_value']
        self.min_frequency = data['min_frequency']
        self._is_fitted = True
        logger.info(f"LabelEncoder已从 {path} 加载")
        return self


class OneHotEncoder:
    """独热编码器

    将类别特征转换为0/1向量，每个类别对应一列。
    支持稀疏输出（CSR矩阵）和稠密输出（DataFrame）。
    注意：类别数过多时（如>100）不建议使用，会导致维度爆炸。

    Attributes:
        sparse: 是否返回稀疏矩阵，默认False
        drop_first: 是否丢弃第一个类别（避免多重共线性），默认False
        max_categories: 最大类别数限制，超过此数的列不进行OneHot编码
    """

    def __init__(self, sparse: bool = False, drop_first: bool = False, max_categories: int = 20) -> None:
        """初始化独热编码器

        Args:
            sparse: 是否返回scipy稀疏矩阵
            drop_first: 是否丢弃第一个类别（用于线性模型避免虚拟变量陷阱）
            max_categories: 最大类别数，超过则跳过该列
        """
        self.sparse = sparse
        self.drop_first = drop_first
        self.max_categories = max_categories
        self._categories: Dict[str, List[Any]] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'OneHotEncoder':
        """拟合独热编码器

        Args:
            df: 输入DataFrame
            columns: 需要编码的列名列表

        Returns:
            self
        """
        logger.info(f"开始拟合OneHotEncoder，列: {columns}")
        self._categories = {}

        for col in columns:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue
            cats = df[col].astype(str).unique().tolist()
            if len(cats) > self.max_categories:
                logger.warning(f"列 {col} 类别数({len(cats)})超过{self.max_categories}，跳过OneHot编码")
                continue
            if self.drop_first and len(cats) > 1:
                cats = cats[1:]
            self._categories[col] = cats
            logger.debug(f"列 {col}: {len(cats)} 个类别")

        self._is_fitted = True
        logger.info(f"OneHotEncoder拟合完成")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用独热编码

        Args:
            df: 输入DataFrame

        Returns:
            编码后的DataFrame（新增OneHot列，删除原始列）
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()
        for col, categories in self._categories.items():
            if col not in df.columns:
                continue
            col_str = df[col].astype(str)
            for cat in categories:
                new_col = f"{col}_{cat}"
                df[new_col] = (col_str == cat).astype(int)
            df = df.drop(columns=[col])

        return df

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """拟合并应用独热编码"""
        return self.fit(df, columns).transform(df)

    def get_feature_names(self) -> List[str]:
        """获取编码后的特征名列表"""
        names = []
        for col, cats in self._categories.items():
            names.extend([f"{col}_{cat}" for cat in cats])
        return names

    def save(self, path: Union[str, Path]) -> None:
        """保存编码器到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'categories': self._categories,
                'sparse': self.sparse,
                'drop_first': self.drop_first,
                'max_categories': self.max_categories
            }, f)

    def load(self, path: Union[str, Path]) -> 'OneHotEncoder':
        """从文件加载编码器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._categories = data['categories']
        self.sparse = data['sparse']
        self.drop_first = data['drop_first']
        self.max_categories = data['max_categories']
        self._is_fitted = True
        return self


class TargetEncoder:
    """目标编码器

    使用目标变量y的统计量（均值）对类别特征进行编码。
    采用平滑处理防止过拟合和目标泄露。

    平滑公式（经验贝叶斯估计）：
        encoded(c) = (n_c * mean_c + smoothing * global_mean) / (n_c + smoothing)
    其中：
    - n_c: 类别c在训练集中的出现次数
    - mean_c: 类别c对应的目标均值
    - global_mean: 全局目标均值
    - smoothing: 平滑系数，控制向全局均值收缩的强度

    注意：必须使用交叉验证或OOF（Out-of-Fold）方式拟合，防止目标泄露！

    Attributes:
        smoothing: 平滑系数，越大越向全局均值收缩，默认10
        min_samples_leaf: 最小样本数，低于此值的类别直接使用全局均值
    """

    def __init__(self, smoothing: float = 10.0, min_samples_leaf: int = 1) -> None:
        """初始化目标编码器

        Args:
            smoothing: 平滑系数，推荐值5-20，越大越保守
            min_samples_leaf: 类别最小样本数，低于此值不单独编码
        """
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self._means: Dict[str, Dict[Any, float]] = {}
        self._global_means: Dict[str, float] = {}
        self._is_fitted = False

    def _calc_smoothing(self, n_c: float) -> float:
        """计算平滑权重

        使用sigmoid函数实现平滑：样本数少时权重小，样本数多时趋近于1。

        Args:
            n_c: 类别样本数

        Returns:
            平滑因子（0到1之间）
        """
        return 1.0 / (1.0 + np.exp(-(n_c - self.min_samples_leaf) / self.smoothing))

    def fit(self, df: pd.DataFrame, columns: List[str], y: pd.Series) -> 'TargetEncoder':
        """拟合目标编码器

        Args:
            df: 输入DataFrame
            columns: 需要编码的列名列表
            y: 目标变量Series

        Returns:
            self
        """
        logger.info(f"开始拟合TargetEncoder，列: {columns}, 平滑系数: {self.smoothing}")
        self._means = {}
        self._global_means = {}

        global_mean = y.mean()
        y = y.astype(float)

        for col in columns:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue

            self._global_means[col] = global_mean
            stats = pd.DataFrame({'x': df[col].astype(str), 'y': y})
            agg = stats.groupby('x')['y'].agg(['count', 'mean']).reset_index()

            col_means = {}
            for _, row in agg.iterrows():
                cat = row['x']
                n_c = row['count']
                mean_c = row['mean']

                if n_c < self.min_samples_leaf:
                    col_means[cat] = global_mean
                else:
                    alpha = self._calc_smoothing(n_c)
                    col_means[cat] = alpha * mean_c + (1 - alpha) * global_mean

            self._means[col] = col_means
            logger.debug(f"列 {col}: {len(col_means)} 个类别编码")

        self._is_fitted = True
        logger.info(f"TargetEncoder拟合完成，全局均值: {global_mean:.4f}")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用目标编码

        Args:
            df: 输入DataFrame

        Returns:
            编码后的DataFrame（列值替换为编码值）
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()
        for col, means in self._means.items():
            if col not in df.columns:
                continue
            global_mean = self._global_means[col]
            df[col] = df[col].astype(str).map(means).fillna(global_mean).astype(float)

        return df

    def fit_transform(self, df: pd.DataFrame, columns: List[str], y: pd.Series) -> pd.DataFrame:
        """拟合并应用目标编码"""
        return self.fit(df, columns, y).transform(df)

    def save(self, path: Union[str, Path]) -> None:
        """保存编码器到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'means': self._means,
                'global_means': self._global_means,
                'smoothing': self.smoothing,
                'min_samples_leaf': self.min_samples_leaf
            }, f)

    def load(self, path: Union[str, Path]) -> 'TargetEncoder':
        """从文件加载编码器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._means = data['means']
        self._global_means = data['global_means']
        self.smoothing = data['smoothing']
        self.min_samples_leaf = data['min_samples_leaf']
        self._is_fitted = True
        return self


class MultiHotEncoder:
    """多热编码器

    用于处理多值类别特征（如标签、偏好类目，用逗号分隔的字符串）。
    将"tag1,tag2,tag3"这样的字符串转换为多热向量。

    Attributes:
        sep: 分隔符，默认','
        max_tags: 最大标签数，用于统计截断
    """

    def __init__(self, sep: str = ',', max_tags: int = 100) -> None:
        """初始化多热编码器

        Args:
            sep: 多值分隔符
            max_tags: 保留的Top N标签数
        """
        self.sep = sep
        self.max_tags = max_tags
        self._tag_vocab: Dict[str, List[str]] = {}
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: List[str]) -> 'MultiHotEncoder':
        """拟合多热编码器

        Args:
            df: 输入DataFrame
            columns: 需要编码的列名列表

        Returns:
            self
        """
        logger.info(f"开始拟合MultiHotEncoder，列: {columns}")
        self._tag_vocab = {}

        for col in columns:
            if col not in df.columns:
                logger.warning(f"列 {col} 不存在，跳过")
                continue

            tag_counts = defaultdict(int)
            for val in df[col].dropna().astype(str):
                tags = [t.strip() for t in val.split(self.sep) if t.strip()]
                for tag in tags:
                    tag_counts[tag] += 1

            sorted_tags = sorted(tag_counts.items(), key=lambda x: -x[1])
            top_tags = [t for t, _ in sorted_tags[:self.max_tags]]
            self._tag_vocab[col] = top_tags
            logger.debug(f"列 {col}: {len(top_tags)} 个标签")

        self._is_fitted = True
        logger.info(f"MultiHotEncoder拟合完成")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用多热编码

        Args:
            df: 输入DataFrame

        Returns:
            编码后的DataFrame（新增多热列，删除原始列）
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        df = df.copy()
        for col, tags in self._tag_vocab.items():
            if col not in df.columns:
                continue

            tag_to_idx = {t: i for i, t in enumerate(tags)}

            def encode_one(val: Any) -> List[int]:
                if pd.isna(val):
                    return [0] * len(tags)
                vec = [0] * len(tags)
                for t in str(val).split(self.sep):
                    t = t.strip()
                    if t in tag_to_idx:
                        vec[tag_to_idx[t]] = 1
                return vec

            encoded_series = df[col].apply(encode_one)
            for i, tag in enumerate(tags):
                df[f"{col}_{tag}"] = encoded_series.apply(lambda x: x[i])
            df = df.drop(columns=[col])

        return df

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """拟合并应用多热编码"""
        return self.fit(df, columns).transform(df)

    def get_vocab_sizes(self) -> Dict[str, int]:
        """获取各列词汇表大小"""
        return {col: len(tags) for col, tags in self._tag_vocab.items()}

    def save(self, path: Union[str, Path]) -> None:
        """保存编码器到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'tag_vocab': self._tag_vocab,
                'sep': self.sep,
                'max_tags': self.max_tags
            }, f)

    def load(self, path: Union[str, Path]) -> 'MultiHotEncoder':
        """从文件加载编码器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._tag_vocab = data['tag_vocab']
        self.sep = data['sep']
        self.max_tags = data['max_tags']
        self._is_fitted = True
        return self
