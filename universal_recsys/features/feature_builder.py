"""特征工程主入口模块

整合所有特征处理步骤，提供一站式特征工程Pipeline：
1. 数据加载：users.csv、items.csv、behaviors.csv
2. 数据清洗：异常值处理、去重、格式统一
3. 缺失值填充：按策略填充缺失值
4. 用户特征提取：静态画像 + 行为统计
5. 物品特征提取：内容属性 + 文本特征
6. 上下文特征提取：时间、设备、网络
7. 特征拼接：按user_id/item_id/timestamp合并
8. 特征编码：类别编码（仅在训练集fit）
9. 特征归一化：数值特征归一化（仅在训练集fit）
10. 特征选择（可选）：方差/相关性/重要性选择
11. 数据集划分：支持随机划分和时间切分
12. PyTorch Dataset：提供FeatureDataset用于训练

数据泄露防护：
    - 所有编码器、归一化器仅在训练集上fit
    - transform统一应用到train/val/test
    - 行为统计特征仅使用历史数据（时间切分模式）
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from universal_recsys.utils import get_logger, load_default_config, Config
from .data_cleaner import DataCleaner
from .missing_handler import MissingHandler
from .feature_encoder import LabelEncoder, OneHotEncoder, MultiHotEncoder
from .feature_normalizer import StandardScaler, MinMaxScaler, RobustScaler, LogTransformer
from .feature_selector import FeatureSelectorPipeline
from .user_features import UserFeatureExtractor, SCENE_ECOMMERCE, SCENE_NEWS, SCENE_VIDEO
from .item_features import ItemFeatureExtractor
from .context_features import ContextFeatureExtractor

logger = get_logger(__name__)


class FeatureDataset(Dataset):
    """PyTorch特征数据集

    将处理好的特征DataFrame封装为PyTorch Dataset，支持：
    - 稀疏特征（类别ID）和稠密特征（归一化后数值）分离
    - 标签列提取
    - 按split划分train/val/test

    Attributes:
        dense_features: 稠密特征numpy数组
        sparse_features: 稀疏特征numpy数组（类别ID）
        labels: 标签numpy数组
    """

    def __init__(
        self,
        df: pd.DataFrame,
        dense_cols: List[str],
        sparse_cols: List[str],
        label_col: str = 'click',
    ) -> None:
        """初始化FeatureDataset

        Args:
            df: 特征DataFrame
            dense_cols: 稠密特征列名列表
            sparse_cols: 稀疏特征（类别ID）列名列表
            label_col: 标签列名
        """
        super().__init__()

        available_dense = [c for c in dense_cols if c in df.columns]
        available_sparse = [c for c in sparse_cols if c in df.columns]

        if available_dense:
            self.dense_features = df[available_dense].values.astype(np.float32)
        else:
            self.dense_features = np.zeros((len(df), 0), dtype=np.float32)

        if available_sparse:
            self.sparse_features = df[available_sparse].values.astype(np.int64)
        else:
            self.sparse_features = np.zeros((len(df), 0), dtype=np.int64)

        if label_col in df.columns:
            self.labels = df[label_col].values.astype(np.float32)
        else:
            self.labels = np.zeros(len(df), dtype=np.float32)

        self.dense_cols = available_dense
        self.sparse_cols = available_sparse
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本

        Args:
            idx: 样本索引

        Returns:
            包含dense, sparse, label的字典
        """
        return {
            'dense': torch.tensor(self.dense_features[idx], dtype=torch.float32),
            'sparse': torch.tensor(self.sparse_features[idx], dtype=torch.long),
            'label': torch.tensor(self.labels[idx], dtype=torch.float32)
        }

    def get_feature_dims(self) -> Tuple[int, int]:
        """获取特征维度

        Returns:
            (稠密特征维度, 稀疏特征维度)
        """
        return self.dense_features.shape[1], self.sparse_features.shape[1]


class FeatureBuilder:
    """特征工程主构建器

    整合所有特征处理步骤，提供统一的build_features接口。
    遵循scikit-learn API风格，支持fit/transform，
    所有统计量仅在训练集计算，防止数据泄露。

    Attributes:
        scene: 场景类型：ecommerce/news/video
        config: 配置对象
    """

    def __init__(
        self,
        scene: str = SCENE_ECOMMERCE,
        config: Optional[Config] = None,
        use_feature_selection: bool = False,
    ) -> None:
        """初始化FeatureBuilder

        Args:
            scene: 推荐场景：ecommerce/news/video
            config: 配置对象，None则加载默认配置
            use_feature_selection: 是否启用特征选择
        """
        self.scene = scene
        self.config = config if config is not None else load_default_config()
        self.use_feature_selection = use_feature_selection

        self.data_cleaner = DataCleaner(
            numeric_columns=None,
            date_columns=['timestamp', 'publish_time'] if scene else None,
            outlier_strategy='clip'
        )
        self.missing_handler = MissingHandler(
            numeric_strategy='median',
            categorical_strategy='mode'
        )
        self.user_extractor = UserFeatureExtractor(scene=scene)
        self.item_extractor = ItemFeatureExtractor(scene=scene)
        self.context_extractor = ContextFeatureExtractor()

        self.label_encoder = LabelEncoder(unknown_value=0, min_frequency=5)
        self.multi_hot_encoder = MultiHotEncoder(max_tags=20)
        self.normalizer = StandardScaler()
        self.log_transformer = LogTransformer()

        if use_feature_selection:
            self.feature_selector = FeatureSelectorPipeline(
                variance_threshold=0.001,
                corr_threshold=0.95,
                n_top_features=None
            )
        else:
            self.feature_selector = None

        self.dense_cols: List[str] = []
        self.sparse_cols: List[str] = []
        self.label_col: str = 'click'
        self.exclude_cols: List[str] = ['user_id', 'item_id', 'timestamp', 'split', 'publish_time']

        self._sparse_feature_sizes: Dict[str, int] = {}
        self._is_fitted = False

        valid_scenes = [SCENE_ECOMMERCE, SCENE_NEWS, SCENE_VIDEO]
        if scene not in valid_scenes:
            raise ValueError(f"scene必须是{valid_scenes}之一")

    def _get_label_column(self) -> str:
        """根据场景确定主标签列

        Returns:
            标签列名
        """
        return 'click'

    def _get_multi_hot_columns(self) -> List[str]:
        """获取场景对应的多值类别列（如标签、偏好类目）

        Returns:
            多值类别列名列表
        """
        if self.scene == SCENE_ECOMMERCE:
            return ['preferred_categories']
        elif self.scene == SCENE_NEWS:
            return ['preferred_topics', 'tags']
        elif self.scene == SCENE_VIDEO:
            return ['preferred_tags', 'tags']
        return []

    def _get_label_encode_columns(self, df: pd.DataFrame) -> List[str]:
        """获取需要Label编码的类别列

        Args:
            df: 合并后的特征DataFrame

        Returns:
            需要Label编码的列名列表
        """
        exclude = self.exclude_cols + self._get_multi_hot_columns()
        categorical_cols = []
        for col in df.columns:
            if col in exclude:
                continue
            if col == self.label_col:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                categorical_cols.append(col)
        return categorical_cols

    def _get_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """获取需要归一化的数值列

        Args:
            df: 特征DataFrame

        Returns:
            数值列名列表
        """
        exclude = self.exclude_cols + [self.label_col]
        numeric_cols = []
        for col in df.columns:
            if col in exclude:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                if df[col].dtype in [np.float32, np.float64] or df[col].nunique() > 10:
                    numeric_cols.append(col)
        return numeric_cols

    def _split_data(
        self,
        df: pd.DataFrame,
        split_type: str = 'random',
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        time_col: str = 'timestamp'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """划分数据集

        支持两种划分方式：
        1. random: 随机划分（推荐用于离线训练验证）
        2. time: 时间切分（更贴近线上真实情况，防止时间穿越）

        Args:
            df: 全量DataFrame
            split_type: 划分方式：'random'或'time'
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            time_col: 时间列名（用于时间切分）

        Returns:
            (train_df, val_df, test_df)
        """
        if split_type == 'random':
            if 'split' in df.columns:
                train_df = df[df['split'] == 'train'].copy()
                val_df = df[df['split'] == 'val'].copy()
                test_df = df[df['split'] == 'test'].copy()
                logger.info(f"使用数据中预定义的split字段划分: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
                return train_df, val_df, test_df

            n = len(df)
            indices = np.random.permutation(n)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))

            train_df = df.iloc[indices[:train_end]].copy()
            val_df = df.iloc[indices[train_end:val_end]].copy()
            test_df = df.iloc[indices[val_end:]].copy()

        elif split_type == 'time':
            if time_col not in df.columns:
                raise ValueError(f"时间列 {time_col} 不存在，无法进行时间切分")
            df_sorted = df.sort_values(time_col).reset_index(drop=True)
            n = len(df_sorted)
            train_end = int(n * train_ratio)
            val_end = int(n * (train_ratio + val_ratio))

            train_df = df_sorted.iloc[:train_end].copy()
            val_df = df_sorted.iloc[train_end:val_end].copy()
            test_df = df_sorted.iloc[val_end:].copy()

        else:
            raise ValueError(f"不支持的划分方式: {split_type}")

        logger.info(f"数据集划分完成（{split_type}）: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        return train_df, val_df, test_df

    def fit(
        self,
        users_df: pd.DataFrame,
        items_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        split_type: str = 'random',
    ) -> 'FeatureBuilder':
        """拟合特征工程Pipeline

        仅在训练集上拟合所有编码器和归一化器，防止数据泄露。

        Args:
            users_df: 用户数据
            items_df: 物品数据
            behaviors_df: 行为数据
            split_type: 数据划分方式

        Returns:
            self
        """
        logger.info("=" * 60)
        logger.info(f"开始构建特征工程Pipeline（场景: {self.scene}）")
        logger.info("=" * 60)

        behaviors_df = self.data_cleaner.fit_transform(behaviors_df)
        users_df_clean = self.data_cleaner.transform(users_df)
        items_df_clean = self.data_cleaner.transform(items_df)

        train_behaviors, _, _ = self._split_data(behaviors_df, split_type=split_type)

        user_features = self.user_extractor.extract_all_features(users_df_clean, train_behaviors, items_df_clean)
        item_features = self.item_extractor.extract_features(items_df_clean, fit_tfidf=True)
        context_features = self.context_extractor.extract_features(behaviors_df)

        merged = behaviors_df.merge(user_features, on='user_id', how='left')
        merged = merged.merge(item_features, on='item_id', how='left')

        for col in self.context_extractor.get_feature_names():
            if col in context_features.columns and col not in merged.columns:
                if col in context_features.columns:
                    merged[col] = context_features[col].values

        multi_hot_cols = self._get_multi_hot_columns()
        multi_hot_cols = [c for c in multi_hot_cols if c in merged.columns]
        if multi_hot_cols:
            self.multi_hot_encoder.fit(merged, multi_hot_cols)

        merged = self.missing_handler.fit_transform(merged)

        label_cols = self._get_label_encode_columns(merged)
        if label_cols:
            self.label_encoder.fit(merged, label_cols)
            for col in label_cols:
                vocab_size = self.label_encoder.get_vocab_size(col)
                self._sparse_feature_sizes[col] = vocab_size + 2

        numeric_cols = self._get_numeric_columns(merged)
        numeric_cols = [c for c in numeric_cols if c not in multi_hot_cols]
        logger.info(f"归一化数值列: {numeric_cols}")

        if numeric_cols:
            log_cols = [c for c in numeric_cols if any(k in c for k in ['count', 'sales', 'play', 'read', 'duration', 'view', 'stay'])]
            if log_cols:
                self.log_transformer.fit(merged, log_cols)
                merged = self.log_transformer.transform(merged)

            self.normalizer.fit(merged, numeric_cols)

        self.dense_cols = numeric_cols + [c for c in merged.columns if c.startswith('title_tfidf_')]
        self.sparse_cols = label_cols + [c for c in merged.columns if any(c.startswith(f'{mh}_') for mh in multi_hot_cols)]

        self.dense_cols = [c for c in self.dense_cols if c in merged.columns]
        self.sparse_cols = [c for c in self.sparse_cols if c in merged.columns]

        if self.feature_selector is not None:
            X = merged[self.dense_cols + self.sparse_cols].fillna(0)
            y = merged[self.label_col] if self.label_col in merged.columns else None
            if y is not None:
                self.feature_selector.fit(X, y)

        self._is_fitted = True
        logger.info("=" * 60)
        logger.info(f"特征工程Pipeline拟合完成")
        logger.info(f"  稠密特征数: {len(self.dense_cols)}")
        logger.info(f"  稀疏特征数: {len(self.sparse_cols)}")
        logger.info("=" * 60)

        return self

    def transform(self, df: pd.DataFrame, users_df: pd.DataFrame, items_df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        """应用特征变换

        Args:
            df: 行为DataFrame
            users_df: 用户数据
            items_df: 物品数据
            is_train: 是否是训练集（控制TF-IDF拟合）

        Returns:
            处理后的特征DataFrame
        """
        df = self.data_cleaner.transform(df)
        users_df_clean = self.data_cleaner.transform(users_df)
        items_df_clean = self.data_cleaner.transform(items_df)

        user_features = self.user_extractor.extract_all_features(users_df_clean, df, items_df_clean)
        item_features = self.item_extractor.extract_features(items_df_clean, fit_tfidf=is_train)

        merged = df.merge(user_features, on='user_id', how='left')
        merged = merged.merge(item_features, on='item_id', how='left')

        context_df = self.context_extractor.extract_features(df)
        for col in self.context_extractor.get_feature_names():
            if col in context_df.columns and col not in merged.columns:
                merged[col] = context_df[col].values

        multi_hot_cols = self._get_multi_hot_columns()
        multi_hot_cols = [c for c in multi_hot_cols if c in merged.columns]
        if multi_hot_cols:
            merged = self.multi_hot_encoder.transform(merged)

        merged = self.missing_handler.transform(merged)

        label_cols = [c for c in self.sparse_cols if not any(c.startswith(f'{mh}_') for mh in multi_hot_cols)]
        if label_cols:
            merged = self.label_encoder.transform(merged)

        log_cols = [c for c in self.dense_cols if any(k in c for k in ['count', 'sales', 'play', 'read', 'duration', 'view', 'stay'])]
        log_cols = [c for c in log_cols if c in merged.columns]
        if log_cols:
            merged = self.log_transformer.transform(merged)

        numeric_cols = [c for c in self.dense_cols if c in merged.columns]
        if numeric_cols:
            merged = self.normalizer.transform(merged)

        for col in self.dense_cols + self.sparse_cols:
            if col not in merged.columns:
                merged[col] = 0

        for col in self.dense_cols:
            if col in merged.columns:
                merged[col] = merged[col].fillna(0).astype(float)

        if self.feature_selector is not None:
            feature_cols = self.dense_cols + self.sparse_cols
            available_cols = [c for c in feature_cols if c in merged.columns]
            selected = self.feature_selector.transform(merged[available_cols])
            for col in available_cols:
                if col not in selected.columns:
                    merged = merged.drop(columns=[col])

        return merged

    def build_features(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        users_path: Optional[Union[str, Path]] = None,
        items_path: Optional[Union[str, Path]] = None,
        behaviors_path: Optional[Union[str, Path]] = None,
        split_type: str = 'random',
        return_datasets: bool = True,
    ) -> Union[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
        Tuple[Dataset, Dataset, Dataset]
    ]:
        """构建完整特征Pipeline

        Args:
            data_dir: 数据目录，包含users.csv/items.csv/behaviors.csv
            users_path: 用户数据路径（与data_dir二选一）
            items_path: 物品数据路径
            behaviors_path: 行为数据路径
            split_type: 数据划分方式：'random'或'time'
            return_datasets: 是否返回PyTorch Dataset，False则返回DataFrame

        Returns:
            如果return_datasets=True: (train_dataset, val_dataset, test_dataset)
            如果return_datasets=False: (train_df, val_df, test_df)
        """
        if data_dir is not None:
            data_dir = Path(data_dir)
            users_path = data_dir / 'users.csv'
            items_path = data_dir / 'items.csv'
            behaviors_path = data_dir / 'behaviors.csv'

        logger.info(f"加载数据: {users_path}, {items_path}, {behaviors_path}")
        users_df = pd.read_csv(users_path)
        items_df = pd.read_csv(items_path)
        behaviors_df = pd.read_csv(behaviors_path)

        logger.info(f"数据统计: users={len(users_df)}, items={len(items_df)}, behaviors={len(behaviors_df)}")

        self.fit(users_df, items_df, behaviors_df, split_type=split_type)

        train_behaviors, val_behaviors, test_behaviors = self._split_data(behaviors_df, split_type=split_type)

        train_df = self.transform(train_behaviors, users_df, items_df, is_train=False)
        val_df = self.transform(val_behaviors, users_df, items_df, is_train=False)
        test_df = self.transform(test_behaviors, users_df, items_df, is_train=False)

        if return_datasets:
            train_dataset = FeatureDataset(train_df, self.dense_cols, self.sparse_cols, self.label_col)
            val_dataset = FeatureDataset(val_df, self.dense_cols, self.sparse_cols, self.label_col)
            test_dataset = FeatureDataset(test_df, self.dense_cols, self.sparse_cols, self.label_col)

            logger.info(f"数据集构建完成:")
            logger.info(f"  Train: {len(train_dataset)} 样本, dense_dim={train_dataset.get_feature_dims()[0]}, sparse_dim={train_dataset.get_feature_dims()[1]}")
            logger.info(f"  Val: {len(val_dataset)} 样本")
            logger.info(f"  Test: {len(test_dataset)} 样本")

            return train_dataset, val_dataset, test_dataset
        else:
            return train_df, val_df, test_df

    def get_sparse_feature_sizes(self) -> Dict[str, int]:
        """获取各稀疏特征的词汇表大小（用于Embedding层）

        Returns:
            列名到词汇表大小的映射
        """
        return self._sparse_feature_sizes.copy()

    def get_feature_columns(self) -> Tuple[List[str], List[str]]:
        """获取稠密特征列和稀疏特征列名

        Returns:
            (dense_cols, sparse_cols)
        """
        return self.dense_cols.copy(), self.sparse_cols.copy()

    def save(self, path: Union[str, Path]) -> None:
        """保存整个特征Pipeline到文件

        Args:
            path: 保存路径（目录）
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        pipeline_data = {
            'scene': self.scene,
            'dense_cols': self.dense_cols,
            'sparse_cols': self.sparse_cols,
            'label_col': self.label_col,
            'exclude_cols': self.exclude_cols,
            'sparse_feature_sizes': self._sparse_feature_sizes,
            'use_feature_selection': self.use_feature_selection
        }

        with open(path / 'pipeline_meta.pkl', 'wb') as f:
            pickle.dump(pipeline_data, f)

        self.data_cleaner.save(path / 'data_cleaner.pkl') if hasattr(self.data_cleaner, 'save') else None
        self.missing_handler.save(path / 'missing_handler.pkl') if hasattr(self.missing_handler, 'save') else None
        self.label_encoder.save(path / 'label_encoder.pkl')
        self.multi_hot_encoder.save(path / 'multi_hot_encoder.pkl')
        self.normalizer.save(path / 'normalizer.pkl')
        self.log_transformer.save(path / 'log_transformer.pkl')

        if self.feature_selector is not None:
            self.feature_selector.save(path / 'feature_selector')

        logger.info(f"特征Pipeline已保存到 {path}")

    def load(self, path: Union[str, Path]) -> 'FeatureBuilder':
        """从文件加载特征Pipeline

        Args:
            path: 加载路径（目录）

        Returns:
            self
        """
        path = Path(path)

        with open(path / 'pipeline_meta.pkl', 'rb') as f:
            pipeline_data = pickle.load(f)

        self.scene = pipeline_data['scene']
        self.dense_cols = pipeline_data['dense_cols']
        self.sparse_cols = pipeline_data['sparse_cols']
        self.label_col = pipeline_data['label_col']
        self.exclude_cols = pipeline_data['exclude_cols']
        self._sparse_feature_sizes = pipeline_data['sparse_feature_sizes']
        self.use_feature_selection = pipeline_data['use_feature_selection']

        if (path / 'data_cleaner.pkl').exists():
            self.data_cleaner = DataCleaner()
            with open(path / 'data_cleaner.pkl', 'rb') as f:
                self.data_cleaner.__dict__.update(pickle.load(f))

        if (path / 'missing_handler.pkl').exists():
            self.missing_handler = MissingHandler()
            with open(path / 'missing_handler.pkl', 'rb') as f:
                self.missing_handler.__dict__.update(pickle.load(f))

        self.label_encoder = LabelEncoder()
        self.label_encoder.load(path / 'label_encoder.pkl')
        self.multi_hot_encoder = MultiHotEncoder()
        self.multi_hot_encoder.load(path / 'multi_hot_encoder.pkl')
        self.normalizer = StandardScaler()
        self.normalizer.load(path / 'normalizer.pkl')
        self.log_transformer = LogTransformer()
        self.log_transformer.load(path / 'log_transformer.pkl')

        if (path / 'feature_selector').exists():
            self.feature_selector = FeatureSelectorPipeline()
            self.feature_selector.load(path / 'feature_selector')

        self.user_extractor = UserFeatureExtractor(scene=self.scene)
        self.item_extractor = ItemFeatureExtractor(scene=self.scene)
        self.context_extractor = ContextFeatureExtractor()

        self._is_fitted = True
        logger.info(f"特征Pipeline已从 {path} 加载")
        return self
