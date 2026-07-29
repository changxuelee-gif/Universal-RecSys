"""特征选择模块

提供推荐系统特征工程中的特征选择功能，包括：
- 方差过滤：移除方差过低的特征（近似常量特征无信息量）
- 相关性过滤：移除高度相关的冗余特征
- 重要性选择：基于树模型特征重要性选择Top K特征

特征选择的目的：
    1. 降低维度：减少特征数量，加速模型训练和推理
    2. 去除噪声：移除无关特征，降低过拟合风险
    3. 提高可解释性：保留重要特征，便于分析
    4. 减少计算：降低内存占用和计算开销
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


class VarianceThreshold:
    """方差阈值过滤器

    移除方差低于阈值的特征。方差接近0的特征几乎是常量，对预测没有贡献。

    原理：
        对于二值特征（0/1），方差为p*(1-p)，其中p是取值为1的比例。
        threshold=0.01表示保留p在[0.05, 0.95]之间的特征。
        对于连续特征，需要先归一化到相似尺度再使用方差过滤。

    Attributes:
        threshold: 方差阈值，低于此值的特征将被移除，默认0.0
    """

    def __init__(self, threshold: float = 0.0) -> None:
        """初始化方差阈值过滤器

        Args:
            threshold: 方差阈值，默认0.0（移除常量特征）
        """
        self.threshold = threshold
        self._variances: Dict[str, float] = {}
        self._selected_columns: List[str] = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> 'VarianceThreshold':
        """拟合过滤器，计算各列方差

        Args:
            df: 输入DataFrame

        Returns:
            self
        """
        logger.info(f"开始拟合VarianceThreshold，阈值={self.threshold}")
        self._variances = {}
        self._selected_columns = []

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            var = float(df[col].var())
            self._variances[col] = var
            if var > self.threshold:
                self._selected_columns.append(col)

        removed = [c for c in numeric_cols if c not in self._selected_columns]
        logger.info(f"方差过滤：原始{numeric_cols.__len__()}个数值特征，"
                    f"保留{len(self._selected_columns)}个，移除{len(removed)}个低方差特征")
        if removed:
            logger.debug(f"被移除的低方差特征: {removed}")

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用方差过滤

        Args:
            df: 输入DataFrame

        Returns:
            过滤后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        cols_to_keep = [c for c in df.columns if c not in self._variances or c in self._selected_columns]
        return df[cols_to_keep].copy()

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """拟合并应用过滤"""
        return self.fit(df).transform(df)

    def get_variances(self) -> Dict[str, float]:
        """获取各列方差"""
        return self._variances.copy()

    def get_support(self) -> List[str]:
        """获取被选中的特征名列表"""
        return self._selected_columns.copy()

    def save(self, path: Union[str, Path]) -> None:
        """保存过滤器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'variances': self._variances,
                'selected_columns': self._selected_columns,
                'threshold': self.threshold
            }, f)

    def load(self, path: Union[str, Path]) -> 'VarianceThreshold':
        """加载过滤器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._variances = data['variances']
        self._selected_columns = data['selected_columns']
        self.threshold = data['threshold']
        self._is_fitted = True
        return self


class CorrelationSelector:
    """相关性特征选择器

    移除高度相关的冗余特征。两个特征高度相关时，保留其中一个即可，
    另一个可以移除而不损失信息。

    原理：
        计算特征之间的皮尔逊相关系数，当|corr| > threshold时，
        移除其中一个（通常保留与目标变量相关性更高的那个，或按顺序保留第一个）。

    注意：相关性高不代表因果关系，有时保留两个相关特征可能有细微差别。

    Attributes:
        threshold: 相关系数阈值，默认0.95
        method: 相关系数计算方法，默认'pearson'
    """

    def __init__(self, threshold: float = 0.95, method: str = 'pearson') -> None:
        """初始化相关性选择器

        Args:
            threshold: 相关系数绝对值阈值，超过此值认为是冗余特征
            method: 相关系数方法：'pearson'(线性), 'kendall', 'spearman'(秩相关)
        """
        self.threshold = threshold
        self.method = method
        self._corr_matrix: Optional[pd.DataFrame] = None
        self._selected_columns: List[str] = []
        self._removed_columns: List[str] = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> 'CorrelationSelector':
        """拟合选择器，计算相关矩阵并选择特征

        Args:
            df: 输入DataFrame
            columns: 需要考虑的列，None则自动选择数值列

        Returns:
            self
        """
        logger.info(f"开始拟合CorrelationSelector，阈值={self.threshold}")

        if columns is not None:
            numeric_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) <= 1:
            self._selected_columns = numeric_cols
            self._removed_columns = []
            self._is_fitted = True
            return self

        self._corr_matrix = df[numeric_cols].corr(method=self.method).abs()

        upper = self._corr_matrix.where(np.triu(np.ones(self._corr_matrix.shape), k=1).astype(bool))

        to_drop = set()
        for col in upper.columns:
            if col in to_drop:
                continue
            high_corr = upper.index[upper[col] > self.threshold].tolist()
            to_drop.update(high_corr)

        self._removed_columns = list(to_drop)
        self._selected_columns = [c for c in numeric_cols if c not in to_drop]

        logger.info(f"相关性过滤：原始{len(numeric_cols)}个特征，"
                    f"保留{len(self._selected_columns)}个，移除{len(self._removed_columns)}个冗余特征")
        if self._removed_columns:
            logger.debug(f"被移除的冗余特征: {self._removed_columns}")

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用相关性过滤

        Args:
            df: 输入DataFrame

        Returns:
            过滤后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        cols_to_keep = [c for c in df.columns if c not in self._removed_columns]
        return df[cols_to_keep].copy()

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """拟合并应用过滤"""
        return self.fit(df, columns).transform(df)

    def get_correlation_matrix(self) -> Optional[pd.DataFrame]:
        """获取相关矩阵"""
        return self._corr_matrix.copy() if self._corr_matrix is not None else None

    def get_support(self) -> List[str]:
        """获取被选中的特征名列表"""
        return self._selected_columns.copy()

    def save(self, path: Union[str, Path]) -> None:
        """保存选择器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'corr_matrix': self._corr_matrix,
                'selected_columns': self._selected_columns,
                'removed_columns': self._removed_columns,
                'threshold': self.threshold,
                'method': self.method
            }, f)

    def load(self, path: Union[str, Path]) -> 'CorrelationSelector':
        """加载选择器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._corr_matrix = data['corr_matrix']
        self._selected_columns = data['selected_columns']
        self._removed_columns = data['removed_columns']
        self.threshold = data['threshold']
        self.method = data['method']
        self._is_fitted = True
        return self


class FeatureImportanceSelector:
    """基于特征重要性的选择器

    使用树模型（随机森林、梯度提升树）计算特征重要性，保留Top K特征。

    原理：
        树模型通过分裂准则（基尼系数、信息增益、均方误差等）计算
        每个特征对模型的贡献度。重要性高的特征被用来分裂的次数更多，
        带来的纯度提升更大。

    注意：
        - 高基数类别特征可能会被高估重要性（因为容易找到切分点）
        - 相关特征的重要性会被分散
        - 需要在训练集上拟合，避免数据泄露

    Attributes:
        n_features: 保留的特征数量，如果是float（0-1）则表示保留比例
        model_type: 使用的模型类型，默认'lightgbm'（如未安装则退化为sklearn）
        importance_type: 重要性类型，默认'gain'（分裂增益）
    """

    def __init__(
        self,
        n_features: Union[int, float] = 50,
        model_type: str = 'sklearn',
        importance_type: str = 'gain',
        random_state: int = 42
    ) -> None:
        """初始化特征重要性选择器

        Args:
            n_features: 保留特征数，int表示Top K，float(0-1)表示保留比例
            model_type: 模型类型，可选'sklearn'或'lightgbm'
            importance_type: 重要性计算方式（lightgbm使用）：
                - 'gain': 分裂带来的总增益（推荐）
                - 'split': 被用作分裂节点的次数
            random_state: 随机种子
        """
        self.n_features = n_features
        self.model_type = model_type
        self.importance_type = importance_type
        self.random_state = random_state
        self._feature_importances: Dict[str, float] = {}
        self._selected_columns: List[str] = []
        self._is_fitted = False

    def _get_model(self, n_samples: int):
        """获取特征重要性计算模型

        Args:
            n_samples: 样本数量

        Returns:
            树模型实例
        """
        n_estimators = min(100, max(10, n_samples // 1000))
        n_estimators = max(10, min(n_estimators, 100))

        if self.model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                return lgb.LGBMClassifier(
                    n_estimators=n_estimators,
                    importance_type=self.importance_type,
                    random_state=self.random_state,
                    verbose=-1,
                    n_jobs=-1
                )
            except ImportError:
                logger.warning("LightGBM未安装，退使用sklearn RandomForest")
                self.model_type = 'sklearn'

        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
            max_depth=10
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'FeatureImportanceSelector':
        """拟合选择器，训练模型并计算特征重要性

        Args:
            X: 特征DataFrame
            y: 目标变量Series

        Returns:
            self
        """
        logger.info(f"开始拟合FeatureImportanceSelector，目标特征数={self.n_features}")

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X_numeric = X[numeric_cols].fillna(0)

        model = self._get_model(len(X_numeric))
        model.fit(X_numeric, y)

        if self.model_type == 'lightgbm':
            importances = model.booster_.feature_importance(importance_type=self.importance_type)
        else:
            importances = model.feature_importances_

        self._feature_importances = dict(zip(numeric_cols, importances))
        sorted_features = sorted(self._feature_importances.items(), key=lambda x: -x[1])

        if isinstance(self.n_features, float):
            k = max(1, int(len(numeric_cols) * self.n_features))
        else:
            k = min(self.n_features, len(numeric_cols))

        self._selected_columns = [f[0] for f in sorted_features[:k]]

        logger.info(f"特征重要性选择：原始{len(numeric_cols)}个数值特征，保留Top {k}个")
        for feat, imp in sorted_features[:min(10, k)]:
            logger.debug(f"  {feat}: {imp:.4f}")

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用特征选择

        Args:
            df: 输入DataFrame

        Returns:
            选择后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        non_numeric_cols = [c for c in df.columns if c not in self._feature_importances]
        cols_to_keep = non_numeric_cols + self._selected_columns
        cols_to_keep = [c for c in cols_to_keep if c in df.columns]

        return df[cols_to_keep].copy()

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """拟合并应用选择"""
        return self.fit(X, y).transform(X)

    def get_feature_importances(self) -> Dict[str, float]:
        """获取特征重要性字典"""
        return self._feature_importances.copy()

    def get_support(self) -> List[str]:
        """获取被选中的特征名列表"""
        return self._selected_columns.copy()

    def save(self, path: Union[str, Path]) -> None:
        """保存选择器"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'feature_importances': self._feature_importances,
                'selected_columns': self._selected_columns,
                'n_features': self.n_features,
                'model_type': self.model_type,
                'importance_type': self.importance_type
            }, f)

    def load(self, path: Union[str, Path]) -> 'FeatureImportanceSelector':
        """加载选择器"""
        path = Path(path)
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._feature_importances = data['feature_importances']
        self._selected_columns = data['selected_columns']
        self.n_features = data['n_features']
        self.model_type = data['model_type']
        self.importance_type = data['importance_type']
        self._is_fitted = True
        return self


class FeatureSelectorPipeline:
    """特征选择流水线

    按顺序应用多个特征选择方法：方差过滤 -> 相关性过滤 -> 重要性选择。

    Attributes:
        variance_threshold: 方差阈值，None则跳过方差过滤
        corr_threshold: 相关性阈值，None则跳过相关性过滤
        n_top_features: 保留Top K特征数，None则跳过重要性选择
    """

    def __init__(
        self,
        variance_threshold: Optional[float] = 0.01,
        corr_threshold: Optional[float] = 0.95,
        n_top_features: Optional[Union[int, float]] = None
    ) -> None:
        """初始化特征选择流水线

        Args:
            variance_threshold: 方差过滤阈值，None禁用
            corr_threshold: 相关性过滤阈值，None禁用
            n_top_features: 重要性选择保留数，None禁用
        """
        self.variance_selector = VarianceThreshold(variance_threshold) if variance_threshold is not None else None
        self.corr_selector = CorrelationSelector(corr_threshold) if corr_threshold is not None else None
        self.importance_selector = FeatureImportanceSelector(n_top_features) if n_top_features is not None else None
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureSelectorPipeline':
        """拟合流水线

        Args:
            X: 特征DataFrame
            y: 目标变量（重要性选择需要）

        Returns:
            self
        """
        logger.info("开始拟合特征选择流水线...")

        if self.variance_selector is not None:
            X = self.variance_selector.fit_transform(X)

        if self.corr_selector is not None:
            X = self.corr_selector.fit_transform(X)

        if self.importance_selector is not None:
            if y is None:
                logger.warning("未提供目标变量y，跳特征重要性选择")
            else:
                X = self.importance_selector.fit_transform(X, y)

        self._is_fitted = True
        logger.info("特征选择流水线拟合完成")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """应用特征选择流水线

        Args:
            df: 输入DataFrame

        Returns:
            选择后的DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()")

        result = df.copy()
        if self.variance_selector is not None:
            result = self.variance_selector.transform(result)
        if self.corr_selector is not None:
            result = self.corr_selector.transform(result)
        if self.importance_selector is not None:
            result = self.importance_selector.transform(result)

        return result

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """拟合并应用流水线"""
        return self.fit(X, y).transform(X)

    def save(self, path: Union[str, Path]) -> None:
        """保存流水线"""
        import tempfile
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        pipeline_data = {
            'variance_path': str(path / 'variance.pkl'),
            'corr_path': str(path / 'corr.pkl'),
            'importance_path': str(path / 'importance.pkl'),
            'has_variance': self.variance_selector is not None,
            'has_corr': self.corr_selector is not None,
            'has_importance': self.importance_selector is not None
        }

        if self.variance_selector is not None:
            self.variance_selector.save(pipeline_data['variance_path'])
        if self.corr_selector is not None:
            self.corr_selector.save(pipeline_data['corr_path'])
        if self.importance_selector is not None:
            self.importance_selector.save(pipeline_data['importance_path'])

        with open(path / 'pipeline_meta.pkl', 'wb') as f:
            pickle.dump(pipeline_data, f)

    def load(self, path: Union[str, Path]) -> 'FeatureSelectorPipeline':
        """加载流水线"""
        path = Path(path)
        with open(path / 'pipeline_meta.pkl', 'rb') as f:
            pipeline_data = pickle.load(f)

        if pipeline_data['has_variance']:
            self.variance_selector = VarianceThreshold()
            self.variance_selector.load(pipeline_data['variance_path'])
        if pipeline_data['has_corr']:
            self.corr_selector = CorrelationSelector()
            self.corr_selector.load(pipeline_data['corr_path'])
        if pipeline_data['has_importance']:
            self.importance_selector = FeatureImportanceSelector()
            self.importance_selector.load(pipeline_data['importance_path'])

        self._is_fitted = True
        return self
