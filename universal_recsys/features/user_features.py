"""用户特征处理模块

提供推荐系统中用户侧特征的提取功能，包括：
- 用户静态画像特征：年龄、性别、城市等级、活跃度等基础属性
- 用户历史行为统计特征：从行为日志中聚合的用户偏好统计
  - 行为计数：点击数、交互数、点击率等
  - 时间分布：不同时段（早/中/晚/夜）的行为分布
  - 偏好分布：类目/主题/标签的Top N偏好
  - 时长统计：平均浏览/播放/停留时长
  - 转化漏斗：各行为转化率（加购率、购买率等）
- 支持电商/资讯/短视频三个场景的差异化特征提取
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from universal_recsys.utils import get_logger

logger = get_logger(__name__)


SCENE_ECOMMERCE = 'ecommerce'
SCENE_NEWS = 'news'
SCENE_VIDEO = 'video'

TIME_PERIODS = {
    'morning': (6, 12),
    'afternoon': (12, 18),
    'evening': (18, 24),
    'night': (0, 6)
}

ECOMMERCE_CATEGORIES = ['数码', '服饰', '食品', '家居', '美妆']


def get_time_period(hour: int) -> str:
    if 6 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 18:
        return 'afternoon'
    elif 18 <= hour < 24:
        return 'evening'
    else:
        return 'night'


class UserFeatureExtractor:
    """用户特征提取器"""

    def __init__(
        self,
        scene: str = SCENE_ECOMMERCE,
        top_n_categories: int = 5,
        behavior_windows: Optional[List[int]] = None
    ) -> None:
        self.scene = scene
        self.top_n_categories = top_n_categories
        self.behavior_windows = behavior_windows or [0]

        self._static_feature_names: List[str] = []
        self._behavior_feature_names: List[str] = []
        self._is_fitted = False

        valid_scenes = [SCENE_ECOMMERCE, SCENE_NEWS, SCENE_VIDEO]
        if scene not in valid_scenes:
            raise ValueError(f"scene必须是{valid_scenes}之一，当前: {scene}")

    def extract_static_features(self, users_df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"提取用户静态特征（{self.scene}场景）...")
        df = users_df.copy()
        self._static_feature_names = []

        if 'age' in df.columns:
            df['age_normalized'] = ((df['age'] - 18) / (65 - 18)).clip(0, 1)
            self._static_feature_names.append('age_normalized')

        if 'gender' in df.columns:
            df['gender'] = df['gender'].astype(int)
            self._static_feature_names.append('gender')

        if 'city_level' in df.columns:
            df['city_level'] = df['city_level'].astype(int)
            self._static_feature_names.append('city_level')

        if 'activity_level' in df.columns:
            df['activity_level'] = df['activity_level'].astype(float).clip(0, 1)
            self._static_feature_names.append('activity_level')

        if self.scene == SCENE_ECOMMERCE:
            if 'price_sensitivity' in df.columns:
                df['price_sensitivity'] = df['price_sensitivity'].astype(float).clip(0, 1)
                self._static_feature_names.append('price_sensitivity')

        elif self.scene == SCENE_NEWS:
            if 'reading_depth' in df.columns:
                df['reading_depth'] = df['reading_depth'].astype(float).clip(0, 1)
                self._static_feature_names.append('reading_depth')

        elif self.scene == SCENE_VIDEO:
            if 'video_preference' in df.columns:
                pref_map = {'短视频': 0, '中视频': 1, '长视频': 2}
                df['video_preference_enc'] = df['video_preference'].map(pref_map).fillna(1).astype(int)
                self._static_feature_names.append('video_preference_enc')

        logger.info(f"静态特征提取完成，共 {len(self._static_feature_names)} 个特征")
        return df

    def _add_time_period_features(self, df: pd.DataFrame, behaviors: pd.DataFrame) -> pd.DataFrame:
        if 'hour' not in behaviors.columns:
            return df

        hours = behaviors['hour'].copy()
        periods = hours.apply(get_time_period)
        period_dummies = pd.get_dummies(periods, prefix='period_ratio')
        period_dummies = period_dummies.groupby(behaviors['user_id']).transform('mean')
        period_dummies['user_id'] = behaviors['user_id']
        period_ratios = period_dummies.groupby('user_id').mean()

        for period in TIME_PERIODS.keys():
            col = f'period_ratio_{period}'
            if col not in period_ratios.columns:
                period_ratios[col] = 0.0
            else:
                period_ratios[col] = period_ratios[col].fillna(0)

        period_ratios = period_ratios[[f'period_ratio_{p}' for p in TIME_PERIODS.keys()]]
        df = df.merge(period_ratios, on='user_id', how='left')
        for col in period_ratios.columns:
            df[col] = df[col].fillna(0)
        return df

    def _extract_ecommerce_behavior_features(self, behaviors: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("提取电商用户行为统计特征...")

        agg_dict = {
            'click': ['sum', 'count'],
        }
        if 'add_to_cart' in behaviors.columns:
            agg_dict['add_to_cart'] = ['sum']
        if 'purchase' in behaviors.columns:
            agg_dict['purchase'] = ['sum']
        if 'view_duration' in behaviors.columns:
            agg_dict['view_duration'] = ['mean']

        user_stats = behaviors.groupby('user_id').agg(agg_dict)
        user_stats.columns = ['_'.join(col).strip() for col in user_stats.columns.values]
        user_stats = user_stats.reset_index()

        rename_map = {'click_sum': 'total_clicks', 'click_count': 'total_impressions'}
        user_stats = user_stats.rename(columns=rename_map)

        user_stats['total_interactions'] = user_stats['total_clicks']
        if 'add_to_cart_sum' in user_stats.columns:
            user_stats['total_interactions'] += user_stats['add_to_cart_sum']
        if 'purchase_sum' in user_stats.columns:
            user_stats['total_interactions'] += user_stats['purchase_sum']

        user_stats['click_rate'] = np.where(
            user_stats['total_impressions'] > 0,
            user_stats['total_clicks'] / user_stats['total_impressions'],
            0
        )

        if 'add_to_cart_sum' in user_stats.columns:
            user_stats['cart_rate'] = np.where(
                user_stats['total_clicks'] > 0,
                user_stats['add_to_cart_sum'] / user_stats['total_clicks'],
                0
            )
        else:
            user_stats['cart_rate'] = 0

        if 'purchase_sum' in user_stats.columns and 'add_to_cart_sum' in user_stats.columns:
            user_stats['purchase_rate'] = np.where(
                user_stats['add_to_cart_sum'] > 0,
                user_stats['purchase_sum'] / user_stats['add_to_cart_sum'],
                0
            )
            user_stats['purchase_rate_total'] = np.where(
                user_stats['total_impressions'] > 0,
                user_stats['purchase_sum'] / user_stats['total_impressions'],
                0
            )
        else:
            user_stats['purchase_rate'] = 0
            user_stats['purchase_rate_total'] = 0

        if 'view_duration_mean' in user_stats.columns:
            user_stats = user_stats.rename(columns={'view_duration_mean': 'avg_view_duration'})
            user_stats['avg_view_duration'] = user_stats['avg_view_duration'].fillna(0)
        else:
            user_stats['avg_view_duration'] = 0

        user_stats = self._add_time_period_features(user_stats, behaviors)

        if 'category' in items_df.columns and 'item_id' in items_df.columns:
            item_cat_map = items_df.set_index('item_id')['category'].to_dict()
            clicked = behaviors[behaviors['click'] == 1].copy()
            if len(clicked) > 0:
                clicked['category'] = clicked['item_id'].map(item_cat_map)
                cat_pivot = pd.crosstab(clicked['user_id'], clicked['category'], normalize='index')
                top_cats = cat_pivot.columns.tolist()

                for rank in range(self.top_n_categories):
                    if rank < len(top_cats):
                        cat = top_cats[rank]
                        user_stats[f'category_{rank}_ratio'] = user_stats['user_id'].map(
                            cat_pivot[cat]
                        ).fillna(0)
                    else:
                        user_stats[f'category_{rank}_ratio'] = 0.0

                user_cat_counts = clicked.groupby('user_id')['category'].nunique()
                user_stats['category_diversity'] = user_stats['user_id'].map(
                    user_cat_counts / len(ECOMMERCE_CATEGORIES)
                ).fillna(0)
            else:
                for rank in range(self.top_n_categories):
                    user_stats[f'category_{rank}_ratio'] = 0.0
                user_stats['category_diversity'] = 0.0

        drop_cols = ['total_impressions']
        if 'add_to_cart_sum' in user_stats.columns:
            drop_cols.append('add_to_cart_sum')
        if 'purchase_sum' in user_stats.columns:
            drop_cols.append('purchase_sum')
        user_stats = user_stats.drop(columns=[c for c in drop_cols if c in user_stats.columns])

        behavior_cols = [c for c in user_stats.columns if c != 'user_id']
        self._behavior_feature_names.extend(behavior_cols)
        return user_stats

    def _extract_news_behavior_features(self, behaviors: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("提取新闻用户行为统计特征...")

        agg_dict = {'click': ['sum', 'count']}
        for col in ['read_complete', 'like', 'collect', 'forward']:
            if col in behaviors.columns:
                agg_dict[col] = ['sum']
        if 'stay_duration' in behaviors.columns:
            agg_dict['stay_duration'] = ['mean']

        user_stats = behaviors.groupby('user_id').agg(agg_dict)
        user_stats.columns = ['_'.join(col).strip() for col in user_stats.columns.values]
        user_stats = user_stats.reset_index()

        rename_map = {'click_sum': 'total_clicks', 'click_count': 'total_impressions'}
        user_stats = user_stats.rename(columns=rename_map)

        user_stats['total_interactions'] = user_stats['total_clicks']
        for col in ['like_sum', 'collect_sum', 'forward_sum']:
            if col in user_stats.columns:
                user_stats['total_interactions'] += user_stats[col]

        user_stats['click_rate'] = np.where(
            user_stats['total_impressions'] > 0,
            user_stats['total_clicks'] / user_stats['total_impressions'],
            0
        )

        rate_mappings = {
            'read_complete_sum': ('complete_rate', 'total_clicks'),
            'like_sum': ('like_rate', 'total_clicks'),
            'collect_sum': ('collect_rate', 'total_clicks'),
            'forward_sum': ('forward_rate', 'total_clicks'),
        }
        for src_col, (dst_col, denom_col) in rate_mappings.items():
            if src_col in user_stats.columns:
                user_stats[dst_col] = np.where(
                    user_stats[denom_col] > 0,
                    user_stats[src_col] / user_stats[denom_col],
                    0
                )
            else:
                user_stats[dst_col] = 0

        if 'stay_duration_mean' in user_stats.columns:
            user_stats = user_stats.rename(columns={'stay_duration_mean': 'avg_stay_duration'})
            user_stats['avg_stay_duration'] = user_stats['avg_stay_duration'].fillna(0)
        else:
            user_stats['avg_stay_duration'] = 0

        user_stats = self._add_time_period_features(user_stats, behaviors)

        if 'topic' in items_df.columns and 'item_id' in items_df.columns:
            item_topic_map = items_df.set_index('item_id')['topic'].to_dict()
            clicked = behaviors[behaviors['click'] == 1].copy()
            if len(clicked) > 0:
                clicked['topic'] = clicked['item_id'].map(item_topic_map)
                topic_pivot = pd.crosstab(clicked['user_id'], clicked['topic'], normalize='index')
                top_topics = topic_pivot.columns.tolist()

                for rank in range(self.top_n_categories):
                    if rank < len(top_topics):
                        topic = top_topics[rank]
                        user_stats[f'topic_{rank}_ratio'] = user_stats['user_id'].map(
                            topic_pivot[topic]
                        ).fillna(0)
                    else:
                        user_stats[f'topic_{rank}_ratio'] = 0.0
            else:
                for rank in range(self.top_n_categories):
                    user_stats[f'topic_{rank}_ratio'] = 0.0

        drop_cols = ['total_impressions']
        for col in ['read_complete_sum', 'like_sum', 'collect_sum', 'forward_sum']:
            if col in user_stats.columns:
                drop_cols.append(col)
        user_stats = user_stats.drop(columns=[c for c in drop_cols if c in user_stats.columns])

        behavior_cols = [c for c in user_stats.columns if c != 'user_id']
        self._behavior_feature_names.extend(behavior_cols)
        return user_stats

    def _extract_video_behavior_features(self, behaviors: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("提取短视频用户行为统计特征...")

        agg_dict = {'click': ['sum', 'count']}
        for col in ['play', 'complete_play', 'like', 'comment', 'share']:
            if col in behaviors.columns:
                agg_dict[col] = ['sum']
        if 'play_duration' in behaviors.columns:
            agg_dict['play_duration'] = ['mean']

        user_stats = behaviors.groupby('user_id').agg(agg_dict)
        user_stats.columns = ['_'.join(col).strip() for col in user_stats.columns.values]
        user_stats = user_stats.reset_index()

        rename_map = {'click_sum': 'total_clicks', 'click_count': 'total_impressions'}
        if 'play_sum' in user_stats.columns:
            rename_map['play_sum'] = 'total_plays'
        user_stats = user_stats.rename(columns=rename_map)

        if 'total_plays' not in user_stats.columns:
            user_stats['total_plays'] = user_stats['total_clicks']

        user_stats['total_interactions'] = user_stats['total_clicks']
        for col in ['like_sum', 'comment_sum', 'share_sum']:
            if col in user_stats.columns:
                user_stats['total_interactions'] += user_stats[col]

        user_stats['click_rate'] = np.where(
            user_stats['total_impressions'] > 0,
            user_stats['total_clicks'] / user_stats['total_impressions'],
            0
        )

        rate_mappings = {
            'complete_play_sum': ('complete_play_rate', 'total_plays'),
            'like_sum': ('like_rate', 'total_plays'),
            'comment_sum': ('comment_rate', 'total_plays'),
            'share_sum': ('share_rate', 'total_plays'),
        }
        for src_col, (dst_col, denom_col) in rate_mappings.items():
            if src_col in user_stats.columns:
                user_stats[dst_col] = np.where(
                    user_stats[denom_col] > 0,
                    user_stats[src_col] / user_stats[denom_col],
                    0
                )
            else:
                user_stats[dst_col] = 0

        if 'play_duration_mean' in user_stats.columns:
            user_stats = user_stats.rename(columns={'play_duration_mean': 'avg_play_duration'})
            user_stats['avg_play_duration'] = user_stats['avg_play_duration'].fillna(0)
        else:
            user_stats['avg_play_duration'] = 0

        user_stats['avg_play_ratio'] = 0.0
        if 'duration' in items_df.columns and 'play_duration' in behaviors.columns and 'item_id' in items_df.columns:
            item_dur_map = items_df.set_index('item_id')['duration'].to_dict()
            played = behaviors[behaviors.get('play', behaviors['click']) == 1].copy() if 'play' in behaviors.columns else behaviors[behaviors['click'] == 1].copy()
            if len(played) > 0:
                played['item_duration'] = played['item_id'].map(item_dur_map)
                played['play_ratio'] = np.where(
                    played['item_duration'] > 0,
                    np.minimum(played['play_duration'] / played['item_duration'], 1.0),
                    0
                )
                avg_ratio = played.groupby('user_id')['play_ratio'].mean()
                user_stats['avg_play_ratio'] = user_stats['user_id'].map(avg_ratio).fillna(0)

        user_stats = self._add_time_period_features(user_stats, behaviors)

        if 'category' in items_df.columns and 'item_id' in items_df.columns:
            item_cat_map = items_df.set_index('item_id')['category'].to_dict()
            clicked = behaviors[behaviors['click'] == 1].copy()
            if len(clicked) > 0:
                clicked['category'] = clicked['item_id'].map(item_cat_map)
                cat_pivot = pd.crosstab(clicked['user_id'], clicked['category'], normalize='index')
                top_cats = cat_pivot.columns.tolist()

                for rank in range(self.top_n_categories):
                    if rank < len(top_cats):
                        cat = top_cats[rank]
                        user_stats[f'video_cat_{rank}_ratio'] = user_stats['user_id'].map(
                            cat_pivot[cat]
                        ).fillna(0)
                    else:
                        user_stats[f'video_cat_{rank}_ratio'] = 0.0
            else:
                for rank in range(self.top_n_categories):
                    user_stats[f'video_cat_{rank}_ratio'] = 0.0

        drop_cols = ['total_impressions']
        for col in ['play_sum', 'complete_play_sum', 'like_sum', 'comment_sum', 'share_sum']:
            if col in user_stats.columns:
                drop_cols.append(col)
        user_stats = user_stats.drop(columns=[c for c in drop_cols if c in user_stats.columns])

        behavior_cols = [c for c in user_stats.columns if c != 'user_id']
        self._behavior_feature_names.extend(behavior_cols)
        return user_stats

    def extract_behavior_features(self, behaviors_df: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        self._behavior_feature_names = []

        if self.scene == SCENE_ECOMMERCE:
            return self._extract_ecommerce_behavior_features(behaviors_df, items_df)
        elif self.scene == SCENE_NEWS:
            return self._extract_news_behavior_features(behaviors_df, items_df)
        elif self.scene == SCENE_VIDEO:
            return self._extract_video_behavior_features(behaviors_df, items_df)
        else:
            raise ValueError(f"不支持的场景: {self.scene}")

    def extract_all_features(
        self,
        users_df: pd.DataFrame,
        behaviors_df: pd.DataFrame,
        items_df: pd.DataFrame
    ) -> pd.DataFrame:
        static_df = self.extract_static_features(users_df)
        behavior_df = self.extract_behavior_features(behaviors_df, items_df)

        user_features = static_df.merge(behavior_df, on='user_id', how='left')

        numeric_cols = user_features.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if col == 'user_id':
                continue
            user_features[col] = user_features[col].fillna(0)

        self._is_fitted = True
        logger.info(f"用户特征提取完成，共 {len(user_features.columns) - 1} 个特征")
        return user_features

    def get_feature_names(self) -> Tuple[List[str], List[str]]:
        return self._static_feature_names.copy(), self._behavior_feature_names.copy()
