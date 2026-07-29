"""特征工程模块

提供推荐系统完整的特征工程Pipeline，包含：
- 数据清洗：异常值处理、去重、格式统一
- 缺失值处理：多种填充策略
- 特征编码：Label/One-Hot/Target/Multi-Hot编码
- 特征归一化：MinMax/Standard/Robust/Log变换
- 特征选择：方差/相关性/重要性选择
- 用户/物品/上下文特征提取：场景化特征工程
- 特征构建主入口：一站式Pipeline，支持PyTorch Dataset
"""

from .data_cleaner import DataCleaner
from .missing_handler import MissingHandler
from .feature_encoder import LabelEncoder, OneHotEncoder, TargetEncoder, MultiHotEncoder
from .feature_normalizer import MinMaxScaler, StandardScaler, RobustScaler, LogTransformer
from .feature_selector import (
    VarianceThreshold,
    CorrelationSelector,
    FeatureImportanceSelector,
    FeatureSelectorPipeline
)
from .user_features import UserFeatureExtractor, SCENE_ECOMMERCE, SCENE_NEWS, SCENE_VIDEO
from .item_features import ItemFeatureExtractor
from .context_features import ContextFeatureExtractor
from .feature_builder import FeatureBuilder, FeatureDataset

__all__ = [
    'DataCleaner',
    'MissingHandler',
    'LabelEncoder',
    'OneHotEncoder',
    'TargetEncoder',
    'MultiHotEncoder',
    'MinMaxScaler',
    'StandardScaler',
    'RobustScaler',
    'LogTransformer',
    'VarianceThreshold',
    'CorrelationSelector',
    'FeatureImportanceSelector',
    'FeatureSelectorPipeline',
    'UserFeatureExtractor',
    'ItemFeatureExtractor',
    'ContextFeatureExtractor',
    'FeatureBuilder',
    'FeatureDataset',
    'SCENE_ECOMMERCE',
    'SCENE_NEWS',
    'SCENE_VIDEO',
]
