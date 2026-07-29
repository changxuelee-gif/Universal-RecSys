"""内容/物品特征处理模块

提供推荐系统中物品侧特征的提取功能，包括：
- 电商商品特征：类目编码、价格归一化、销量对数变换、评分归一化、新鲜度特征
- 新闻资讯特征：主题编码、标签多热编码、热度归一化、阅读量对数、作者等级、新鲜度
- 短视频特征：标签多热编码、时长对数归一化、封面质量、播放/点赞对数、分类编码、新鲜度
- 文本特征：标题TF-IDF/词袋特征（用于DSSM等深度模型）
- 支持三个场景差异化特征提取
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from collections import Counter

from universal_recsys.utils import get_logger

logger = get_logger(__name__)

# 场景定义
SCENE_ECOMMERCE = 'ecommerce'
SCENE_NEWS = 'news'
SCENE_VIDEO = 'video'

# 中文分词简易实现（按字和常见词）
STOP_WORDS = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}


def simple_tokenize(text: str) -> List[str]:
    """简易中文分词（按字切分，去除停用词和标点）

    用于标题文本特征提取，简易实现避免额外依赖jieba。
    生产环境建议使用jieba或pkuseg进行专业分词。

    Args:
        text: 输入文本

    Returns:
        分词后的词语列表
    """
    if pd.isna(text):
        return []
    text = str(text)
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    chars = [c for c in text if c.strip() and c not in STOP_WORDS]
    return chars


class ItemFeatureExtractor:
    """物品/内容特征提取器

    Attributes:
        scene: 场景类型：ecommerce/news/video
        max_tfidf_features: TF-IDF最大特征数
        use_title_tfidf: 是否提取标题TF-IDF特征
    """

    def __init__(
        self,
        scene: str = SCENE_ECOMMERCE,
        max_tfidf_features: int = 50,
        use_title_tfidf: bool = True
    ) -> None:
        """初始化物品特征提取器

        Args:
            scene: 场景类型
            max_tfidf_features: TF-IDF保留的最大特征数
            use_title_tfidf: 是否提取标题文本特征
        """
        self.scene = scene
        self.max_tfidf_features = max_tfidf_features
        self.use_title_tfidf = use_title_tfidf

        self._feature_names: List[str] = []
        self._tfidf_vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._is_fitted = False

        valid_scenes = [SCENE_ECOMMERCE, SCENE_NEWS, SCENE_VIDEO]
        if scene not in valid_scenes:
            raise ValueError(f"scene必须是{valid_scenes}之一，当前: {scene}")

    def _extract_ecommerce_features(self, items_df: pd.DataFrame, ref_time: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """提取电商商品特征

        Args:
            items_df: 商品元数据DataFrame
            ref_time: 参考时间点（用于计算新鲜度），默认使用数据中最大时间

        Returns:
            商品特征DataFrame
        """
        logger.info("提取电商商品特征...")
        df = items_df.copy()

        if ref_time is None and 'publish_time' in df.columns:
            ref_time = pd.to_datetime(df['publish_time']).max()

        if 'price' in df.columns:
            price_log = np.log1p(df['price'])
            df['price_log'] = price_log
            price_min, price_max = price_log.min(), price_log.max()
            if price_max - price_min > 1e-10:
                df['price_normalized'] = (price_log - price_min) / (price_max - price_min)
            else:
                df['price_normalized'] = 0.5

        if 'sales' in df.columns:
            df['sales_log'] = np.log1p(df['sales'])

        if 'rating' in df.columns:
            df['rating_normalized'] = (df['rating'] - 1) / 4
            df['rating_normalized'] = df['rating_normalized'].clip(0, 1)

        if 'publish_time' in df.columns and ref_time is not None:
            publish_time = pd.to_datetime(df['publish_time'])
            days_since_publish = (ref_time - publish_time).dt.total_seconds() / (24 * 3600)
            df['days_since_publish'] = days_since_publish
            df['freshness'] = np.exp(-days_since_publish / 30)
            df['freshness'] = df['freshness'].clip(0, 1)

        feature_cols = [c for c in df.columns if c != 'item_id' and not pd.api.types.is_datetime64_any_dtype(df[c])]
        self._feature_names.extend([c for c in feature_cols if c not in ['category', 'brand_id', 'tags', 'title']])

        return df

    def _extract_news_features(self, items_df: pd.DataFrame, ref_time: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """提取新闻资讯特征

        Args:
            items_df: 新闻元数据DataFrame
            ref_time: 参考时间点

        Returns:
            新闻特征DataFrame
        """
        logger.info("提取新闻资讯特征...")
        df = items_df.copy()

        if ref_time is None and 'publish_time' in df.columns:
            ref_time = pd.to_datetime(df['publish_time']).max()

        if 'heat' in df.columns:
            heat_log = np.log1p(df['heat'])
            heat_min, heat_max = heat_log.min(), heat_log.max()
            if heat_max - heat_min > 1e-10:
                df['heat_normalized'] = (heat_log - heat_min) / (heat_max - heat_min)
            else:
                df['heat_normalized'] = 0.5

        if 'read_count' in df.columns:
            df['read_count_log'] = np.log1p(df['read_count'])

        if 'author_level' in df.columns:
            df['author_level_normalized'] = (df['author_level'] - 1) / 4
            df['author_level_normalized'] = df['author_level_normalized'].clip(0, 1)

        if 'publish_time' in df.columns and ref_time is not None:
            publish_time = pd.to_datetime(df['publish_time'])
            hours_since_publish = (ref_time - publish_time).dt.total_seconds() / 3600
            df['hours_since_publish'] = hours_since_publish
            df['news_freshness'] = np.exp(-hours_since_publish / 24)
            df['news_freshness'] = df['news_freshness'].clip(0, 1)

        feature_cols = [c for c in df.columns if c != 'item_id' and not pd.api.types.is_datetime64_any_dtype(df[c])]
        self._feature_names.extend([c for c in feature_cols if c not in ['topic', 'tags', 'title', 'keywords']])

        return df

    def _extract_video_features(self, items_df: pd.DataFrame, ref_time: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """提取短视频特征

        Args:
            items_df: 视频元数据DataFrame
            ref_time: 参考时间点

        Returns:
            视频特征DataFrame
        """
        logger.info("提取短视频特征...")
        df = items_df.copy()

        if ref_time is None and 'publish_time' in df.columns:
            ref_time = pd.to_datetime(df['publish_time']).max()

        if 'duration' in df.columns:
            df['duration_log'] = np.log1p(df['duration'])
            dur_min, dur_max = df['duration'].min(), df['duration'].max()
            if dur_max - dur_min > 1e-10:
                df['duration_normalized'] = (df['duration'] - dur_min) / (dur_max - dur_min)
            else:
                df['duration_normalized'] = 0.5

        if 'cover_quality' in df.columns:
            df['cover_quality'] = df['cover_quality'].clip(0, 1)

        if 'play_count' in df.columns:
            df['play_count_log'] = np.log1p(df['play_count'])

        if 'like_count' in df.columns and 'play_count' in df.columns:
            df['like_ratio'] = df['like_count'] / df['play_count'].clip(lower=1)
            df['like_ratio'] = df['like_ratio'].clip(0, 0.2)

        if 'publish_time' in df.columns and ref_time is not None:
            publish_time = pd.to_datetime(df['publish_time'])
            days_since_publish = (ref_time - publish_time).dt.total_seconds() / (24 * 3600)
            df['video_days_since_publish'] = days_since_publish
            df['video_freshness'] = np.exp(-days_since_publish / 14)
            df['video_freshness'] = df['video_freshness'].clip(0, 1)

        feature_cols = [c for c in df.columns if c != 'item_id' and not pd.api.types.is_datetime64_any_dtype(df[c])]
        self._feature_names.extend([c for c in feature_cols if c not in ['category', 'tags', 'music_id', 'cover_style']])

        return df

    def _fit_tfidf(self, texts: pd.Series) -> None:
        """拟合TF-IDF词汇表和IDF

        TF-IDF原理：
            TF（词频）：词语在文档中出现的次数 / 文档总词数
            IDF（逆文档频率）：log(总文档数 / 包含该词的文档数 + 1)
            TF-IDF = TF * IDF
            作用：降低常见词权重，提高有区分度的词语权重

        Args:
            texts: 文本Series
        """
        logger.info(f"拟合TF-IDF词汇表（最多{self.max_tfidf_features}个特征）...")

        doc_freq = Counter()
        doc_count = 0
        doc_tokens = []

        for text in texts.dropna():
            tokens = simple_tokenize(text)
            doc_tokens.append(tokens)
            unique_tokens = set(tokens)
            doc_freq.update(unique_tokens)
            doc_count += 1

        if doc_count == 0:
            self._tfidf_vocab = {}
            self._idf = {}
            return

        idf = {}
        for word, df_count in doc_freq.items():
            idf[word] = np.log(doc_count / (df_count + 1)) + 1

        sorted_words = sorted(doc_freq.items(), key=lambda x: -x[1])
        top_words = [w for w, _ in sorted_words[:self.max_tfidf_features]]

        self._tfidf_vocab = {w: i for i, w in enumerate(top_words)}
        self._idf = {w: idf[w] for w in top_words}

    def _transform_tfidf(self, df: pd.DataFrame, text_col: str = 'title') -> pd.DataFrame:
        """应用TF-IDF变换

        Args:
            df: 输入DataFrame
            text_col: 文本列名

        Returns:
            添加了TF-IDF特征的DataFrame
        """
        if not self._tfidf_vocab or text_col not in df.columns:
            return df

        df = df.copy()
        tfidf_cols = [f'title_tfidf_{i}' for i in range(len(self._tfidf_vocab))]

        for col in tfidf_cols:
            df[col] = 0.0

        for idx, text in df[text_col].items():
            if pd.isna(text):
                continue
            tokens = simple_tokenize(text)
            if not tokens:
                continue

            token_counts = Counter(tokens)
            total_tokens = len(tokens)

            for token, count in token_counts.items():
                if token in self._tfidf_vocab:
                    tf = count / total_tokens
                    tfidf = tf * self._idf[token]
                    col_idx = self._tfidf_vocab[token]
                    df.at[idx, f'title_tfidf_{col_idx}'] = tfidf

        self._feature_names.extend(tfidf_cols)
        return df

    def extract_features(
        self,
        items_df: pd.DataFrame,
        fit_tfidf: bool = True,
        ref_time: Optional[pd.Timestamp] = None
    ) -> pd.DataFrame:
        """提取物品/内容特征

        Args:
            items_df: 物品元数据DataFrame
            fit_tfidf: 是否拟合TF-IDF（训练集True，验证/测试集False）
            ref_time: 参考时间点

        Returns:
            包含物品特征的DataFrame
        """
        self._feature_names = []

        if self.scene == SCENE_ECOMMERCE:
            df = self._extract_ecommerce_features(items_df, ref_time)
        elif self.scene == SCENE_NEWS:
            df = self._extract_news_features(items_df, ref_time)
        elif self.scene == SCENE_VIDEO:
            df = self._extract_video_features(items_df, ref_time)
        else:
            raise ValueError(f"不支持的场景: {self.scene}")

        if self.use_title_tfidf and 'title' in df.columns:
            if fit_tfidf:
                self._fit_tfidf(df['title'])
            df = self._transform_tfidf(df)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in numeric_cols:
            if col == 'item_id':
                continue
            df[col] = df[col].fillna(0)

        self._is_fitted = True
        logger.info(f"物品特征提取完成，共 {len([c for c in df.columns if c not in ['item_id', 'category', 'brand_id', 'tags', 'title', 'topic', 'keywords', 'music_id', 'cover_style', 'publish_time']])} 个特征")

        return df

    def get_feature_names(self) -> List[str]:
        """获取特征名列表"""
        return self._feature_names.copy()

    def get_tfidf_vocab(self) -> Dict[str, int]:
        """获取TF-IDF词汇表"""
        return self._tfidf_vocab.copy()
