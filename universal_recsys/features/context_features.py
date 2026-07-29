"""上下文特征处理模块

提供推荐系统请求上下文特征的提取功能，包括：
- 时间上下文：小时编码（循环编码）、时段分箱、工作日/周末、周期性特征
- 设备上下文：设备类型编码、是否移动端
- 网络上下文：网络类型编码、是否WiFi
- 位置上下文（可选）：城市等级等

上下文特征意义：
    用户在不同时间、不同设备、不同网络环境下的行为模式有显著差异。
    例如：通勤时段偏好短视频、WiFi下更倾向看长视频/高清内容、
    工作日vs周末浏览内容类型不同等。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from universal_recsys.utils import get_logger

logger = get_logger(__name__)

# 时段定义（与user_features一致）
TIME_PERIODS = {
    'morning': (6, 12),
    'afternoon': (12, 18),
    'evening': (18, 24),
    'night': (0, 6)
}

# 设备类型映射（根据模拟数据：1=PC, 2=Mobile, 3=Tablet）
DEVICE_TYPE_MAP = {1: 'pc', 2: 'mobile', 3: 'tablet'}

# 网络类型映射（根据模拟数据：1=WiFi, 2=4G, 3=其他）
NETWORK_TYPE_MAP = {1: 'wifi', 2: '4g', 3: 'other'}


def get_time_period(hour: int) -> str:
    """根据小时判断时段

    Args:
        hour: 小时（0-23）

    Returns:
        时段名称
    """
    if 6 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 18:
        return 'afternoon'
    elif 18 <= hour < 24:
        return 'evening'
    else:
        return 'night'


class ContextFeatureExtractor:
    """上下文特征提取器

    从行为日志中的上下文信息（时间、设备、网络等）提取特征。
    支持时间周期性编码（sin/cos变换）捕捉时间的循环 nature。

    Attributes:
        use_cyclic_time: 是否使用循环编码（sin/cos）处理小时/星期
        time_period_encoding: 时段编码方式：'onehot'或'label'
    """

    def __init__(
        self,
        use_cyclic_time: bool = True,
        time_period_encoding: str = 'onehot'
    ) -> None:
        """初始化上下文特征提取器

        Args:
            use_cyclic_time: 是否对小时、星期等周期性特征使用sin/cos编码
            time_period_encoding: 时段编码方式：
                - 'onehot': 早/中/晚/夜四个独立0/1特征
                - 'label': 单个0-3的整数标签
        """
        self.use_cyclic_time = use_cyclic_time
        self.time_period_encoding = time_period_encoding

        self._feature_names: List[str] = []
        self._is_fitted = False

        valid_encodings = ['onehot', 'label']
        if time_period_encoding not in valid_encodings:
            raise ValueError(f"time_period_encoding必须是{valid_encodings}之一")

    def _extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取时间相关特征

        时间特征处理：
        - hour_sin/hour_cos: 小时的循环编码，捕捉24小时周期性
        - day_of_week: 星期几（0-6），可选循环编码
        - is_weekend: 是否周末（二值特征）
        - time_period: 时段分箱（早/中/晚/夜）

        为什么使用循环编码？
        小时23和0是相邻的，但直接用整数编码距离是23，
        使用sin/cos变换后可以保持这种邻近关系。

        Args:
            df: 输入DataFrame（需包含timestamp或hour字段）

        Returns:
            添加时间特征后的DataFrame
        """
        logger.info("提取时间上下文特征...")
        df = df.copy()

        has_timestamp = 'timestamp' in df.columns
        has_hour = 'hour' in df.columns

        if has_timestamp:
            ts = pd.to_datetime(df['timestamp'])
            df['hour'] = ts.dt.hour
            df['day_of_week'] = ts.dt.dayofweek
        elif has_hour:
            if 'day_of_week' not in df.columns:
                df['day_of_week'] = 0
        else:
            logger.warning("数据中无timestamp或hour字段，跳时间特征")
            return df

        if self.use_cyclic_time:
            hours = df['hour'].astype(float)
            df['hour_sin'] = np.sin(2 * np.pi * hours / 24)
            df['hour_cos'] = np.cos(2 * np.pi * hours / 24)

            dow = df['day_of_week'].astype(float)
            df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
            df['dow_cos'] = np.cos(2 * np.pi * dow / 7)
        else:
            df['hour_scaled'] = df['hour'] / 23.0
            df['dow_scaled'] = df['day_of_week'] / 6.0

        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        if self.time_period_encoding == 'onehot':
            for period in TIME_PERIODS.keys():
                df[f'is_{period}'] = 0
            for idx, hour in df['hour'].items():
                period = get_time_period(int(hour))
                df.at[idx, f'is_{period}'] = 1
        else:
            period_map = {'morning': 0, 'afternoon': 1, 'evening': 2, 'night': 3}
            df['time_period'] = df['hour'].apply(lambda h: period_map[get_time_period(int(h))])

        time_features = [c for c in df.columns if c not in ['timestamp', 'hour', 'day_of_week']
                        and (c.startswith('hour') or c.startswith('dow') or c.startswith('is_')
                             or c == 'time_period')]
        self._feature_names.extend(time_features)

        return df

    def _extract_device_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取设备相关特征

        设备特征：
        - device_type: 设备类型标签编码（PC=0, Mobile=1, Tablet=2）
        - is_mobile: 是否移动端（手机+平板）

        Args:
            df: 输入DataFrame（需包含device字段）

        Returns:
            添加设备特征后的DataFrame
        """
        logger.info("提取设备上下文特征...")
        df = df.copy()

        if 'device' not in df.columns:
            logger.warning("数据中无device字段，跳设备特征")
            return df

        device_encoded = {1: 0, 2: 1, 3: 2}
        df['device_type'] = df['device'].map(device_encoded).fillna(0).astype(int)
        df['is_mobile'] = df['device'].isin([2, 3]).astype(int)

        self._feature_names.extend(['device_type', 'is_mobile'])
        return df

    def _extract_network_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取网络相关特征

        网络特征：
        - network_type: 网络类型标签编码（WiFi=0, 4G=1, Other=2）
        - is_wifi: 是否WiFi环境

        网络环境影响用户行为：
        - WiFi下更倾向于看长视频、高清内容、下载大文件
        - 移动网络下更偏好短视频、图文内容

        Args:
            df: 输入DataFrame（需包含network字段）

        Returns:
            添加网络特征后的DataFrame
        """
        logger.info("提取网络上下文特征...")
        df = df.copy()

        if 'network' not in df.columns:
            logger.warning("数据中无network字段，跳网络特征")
            return df

        network_encoded = {1: 0, 2: 1, 3: 2}
        df['network_type'] = df['network'].map(network_encoded).fillna(2).astype(int)
        df['is_wifi'] = (df['network'] == 1).astype(int)

        self._feature_names.extend(['network_type', 'is_wifi'])
        return df

    def extract_features(self, behaviors_df: pd.DataFrame) -> pd.DataFrame:
        """提取所有上下文特征

        Args:
            behaviors_df: 行为日志DataFrame

        Returns:
            添加了上下文特征的DataFrame
        """
        logger.info("开始提取上下文特征...")
        self._feature_names = []

        df = behaviors_df.copy()
        df = self._extract_time_features(df)
        df = self._extract_device_features(df)
        df = self._extract_network_features(df)

        self._is_fitted = True
        logger.info(f"上下文特征提取完成，新增 {len(self._feature_names)} 个特征")

        return df

    def get_feature_names(self) -> List[str]:
        """获取特征名列表"""
        return self._feature_names.copy()
