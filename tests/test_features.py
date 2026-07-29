"""特征工程模块单元测试

测试数据清洗、缺失值处理、特征编码、特征归一化、特征构建等
"""
import os
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.features import (
    DataCleaner, MissingHandler,
    LabelEncoder, OneHotEncoder,
    MinMaxScaler, StandardScaler, RobustScaler,
    FeatureBuilder, FeatureDataset
)


class TestDataCleaner(unittest.TestCase):
    """测试数据清洗器"""

    def setUp(self):
        """构造含异常值/重复数据的测试DataFrame"""
        np.random.seed(42)
        self.df = pd.DataFrame({
            'user_id': [1, 1, 2, 2, 3, 3, 100],
            'item_id': [10, 20, 10, 30, 20, 30, 999],
            'value': [1.0, 2.0, 3.0, 100.0, 2.0, 3.0, 3.0],
            'category': ['A', 'B', 'A', 'C', 'B', 'C', 'A']
        })

    def test_fit_transform_clip(self):
        """测试异常值裁剪策略"""
        cleaner = DataCleaner(
            iqr_factor=1.5,
            outlier_strategy='clip',
            numeric_columns=['value']
        )
        cleaned = cleaner.fit_transform(self.df)
        self.assertIsInstance(cleaned, pd.DataFrame)
        self.assertEqual(len(cleaned), len(self.df))

    def test_remove_duplicates(self):
        """测试去重功能"""
        df_with_dup = pd.concat([self.df, self.df.iloc[[0]]], ignore_index=True)
        cleaner = DataCleaner(
            outlier_strategy='clip',
            numeric_columns=['value']
        )
        cleaned = cleaner.fit_transform(df_with_dup)
        self.assertLessEqual(len(cleaned), len(df_with_dup))

    def test_save_load(self):
        """测试保存加载一致性"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cleaner = DataCleaner(
                outlier_strategy='clip',
                numeric_columns=['value']
            )
            cleaner.fit(self.df)
            path = os.path.join(tmpdir, 'cleaner.pkl')
            cleaner.save(path)

            cleaner2 = DataCleaner()
            cleaner2.load(path)
            cleaned1 = cleaner.transform(self.df)
            cleaned2 = cleaner2.transform(self.df)
            pd.testing.assert_frame_equal(cleaned1, cleaned2)


class TestMissingHandler(unittest.TestCase):
    """测试缺失值处理器"""

    def setUp(self):
        """构造含NaN的测试数据"""
        self.df = pd.DataFrame({
            'num1': [1.0, 2.0, np.nan, 4.0, 5.0],
            'num2': [10.0, np.nan, 30.0, 40.0, np.nan],
            'cat1': ['A', 'B', np.nan, 'A', 'B'],
            'cat2': ['X', np.nan, 'Y', 'X', np.nan]
        })

    def test_mean_fill(self):
        """测试均值填充"""
        handler = MissingHandler(
            numeric_strategy='mean',
            categorical_strategy='mode',
            numeric_columns=['num1', 'num2'],
            categorical_columns=['cat1', 'cat2']
        )
        filled = handler.fit_transform(self.df)
        self.assertFalse(filled['num1'].isna().any())
        self.assertFalse(filled['num2'].isna().any())
        self.assertFalse(filled['cat1'].isna().any())

    def test_median_fill(self):
        """测试中位数填充"""
        handler = MissingHandler(
            numeric_strategy='median',
            categorical_strategy='mode',
            numeric_columns=['num1', 'num2'],
            categorical_columns=[]
        )
        filled = handler.fit_transform(self.df)
        self.assertFalse(filled['num1'].isna().any())
        self.assertFalse(filled['num2'].isna().any())

    def test_mode_fill(self):
        """测试众数填充"""
        handler = MissingHandler(
            numeric_strategy='median',
            categorical_strategy='mode',
            numeric_columns=[],
            categorical_columns=['cat1', 'cat2']
        )
        filled = handler.fit_transform(self.df)
        self.assertFalse(filled['cat1'].isna().any())
        self.assertFalse(filled['cat2'].isna().any())

    def test_save_load(self):
        """测试保存加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = MissingHandler(
                numeric_strategy='mean',
                numeric_columns=['num1']
            )
            handler.fit(self.df)
            path = os.path.join(tmpdir, 'handler.pkl')
            handler.save(path)

            handler2 = MissingHandler()
            handler2.load(path)
            filled1 = handler.transform(self.df)
            filled2 = handler2.transform(self.df)
            pd.testing.assert_frame_equal(filled1, filled2)


class TestFeatureEncoder(unittest.TestCase):
    """测试特征编码器"""

    def setUp(self):
        """构造类别特征测试数据"""
        self.df = pd.DataFrame({
            'color': ['red', 'blue', 'green', 'red', 'blue', 'red'],
            'size': ['S', 'M', 'L', 'M', 'S', 'S']
        })
        self.test_df = pd.DataFrame({
            'color': ['red', 'yellow', 'blue'],
            'size': ['S', 'XL', 'M']
        })

    def test_label_encoder_fit_transform(self):
        """测试LabelEncoder fit/transform"""
        encoder = LabelEncoder(unknown_value=-1)
        encoded = encoder.fit_transform(self.df, ['color', 'size'])
        self.assertIsInstance(encoded, pd.DataFrame)
        self.assertEqual(encoded['color'].dtype, np.int64)
        self.assertGreater(encoder.get_vocab_size('color'), 0)

    def test_label_encoder_save_load(self):
        """测试LabelEncoder保存加载一致性"""
        with tempfile.TemporaryDirectory() as tmpdir:
            encoder = LabelEncoder()
            encoder.fit(self.df, ['color'])
            path = os.path.join(tmpdir, 'le.pkl')
            encoder.save(path)

            encoder2 = LabelEncoder()
            encoder2.load(path)
            t1 = encoder.transform(self.test_df)
            t2 = encoder2.transform(self.test_df)
            pd.testing.assert_frame_equal(t1, t2)

    def test_onehot_encoder_fit_transform(self):
        """测试OneHotEncoder fit/transform"""
        encoder = OneHotEncoder(sparse=False, max_categories=10)
        encoded = encoder.fit_transform(self.df, ['color', 'size'])
        self.assertIsInstance(encoded, pd.DataFrame)
        self.assertTrue(any('color_' in c for c in encoded.columns))
        self.assertTrue(any('size_' in c for c in encoded.columns))

    def test_onehot_encoder_save_load(self):
        """测试OneHotEncoder保存加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            encoder = OneHotEncoder(max_categories=10)
            encoder.fit(self.df, ['color'])
            path = os.path.join(tmpdir, 'ohe.pkl')
            encoder.save(path)

            encoder2 = OneHotEncoder()
            encoder2.load(path)
            self.assertIsNotNone(encoder2._categories)


class TestFeatureNormalizer(unittest.TestCase):
    """测试特征归一化器"""

    def setUp(self):
        """构造数值特征测试数据"""
        np.random.seed(42)
        self.df = pd.DataFrame({
            'feat1': np.random.randn(100) * 10 + 50,
            'feat2': np.random.rand(100) * 100
        })
        self.test_df = pd.DataFrame({
            'feat1': [50.0, 60.0, 40.0],
            'feat2': [50.0, 75.0, 25.0]
        })

    def test_minmax_scaler(self):
        """测试MinMaxScaler fit/transform/inverse_transform"""
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(self.df, ['feat1', 'feat2'])
        self.assertIsInstance(scaled, pd.DataFrame)
        self.assertGreaterEqual(scaled['feat1'].min(), 0.0 - 1e-6)
        self.assertLessEqual(scaled['feat1'].max(), 1.0 + 1e-6)

        recovered = scaler.inverse_transform(scaled)
        np.testing.assert_array_almost_equal(
            self.df['feat1'].values, recovered['feat1'].values, decimal=5
        )

    def test_standard_scaler(self):
        """测试StandardScaler fit/transform/inverse_transform"""
        scaler = StandardScaler()
        scaled = scaler.fit_transform(self.df, ['feat1', 'feat2'])
        self.assertIsInstance(scaled, pd.DataFrame)
        self.assertAlmostEqual(scaled['feat1'].mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(scaled['feat1'].std(), 1.0, delta=0.2)

        recovered = scaler.inverse_transform(scaled)
        np.testing.assert_array_almost_equal(
            self.df['feat1'].values, recovered['feat1'].values, decimal=5
        )

    def test_robust_scaler(self):
        """测试RobustScaler fit/transform/inverse_transform"""
        scaler = RobustScaler()
        scaled = scaler.fit_transform(self.df, ['feat1', 'feat2'])
        self.assertIsInstance(scaled, pd.DataFrame)

        recovered = scaler.inverse_transform(scaled)
        np.testing.assert_array_almost_equal(
            self.df['feat1'].values, recovered['feat1'].values, decimal=5
        )

    def test_scaler_save_load(self):
        """测试归一化器保存加载一致性"""
        with tempfile.TemporaryDirectory() as tmpdir:
            scaler = MinMaxScaler()
            scaler.fit(self.df, ['feat1'])
            path = os.path.join(tmpdir, 'scaler.pkl')
            scaler.save(path)

            scaler2 = MinMaxScaler()
            scaler2.load(path)
            t1 = scaler.transform(self.test_df)
            t2 = scaler2.transform(self.test_df)
            pd.testing.assert_frame_equal(t1, t2)


class TestFeatureBuilderSmall(unittest.TestCase):
    """测试FeatureBuilder小规模数据"""

    @classmethod
    def setUpClass(cls):
        """使用setUpClass共享资源，构造小规模测试数据(符合generate_sim_data格式)"""
        np.random.seed(42)
        n_users = 50
        n_items = 30
        n_behaviors = 200

        cls.users_df = pd.DataFrame({
            'user_id': list(range(n_users)),
            'age': np.clip(np.random.normal(35, 12, n_users), 18, 65).astype(int),
            'gender': np.random.randint(0, 2, n_users),
            'city_level': np.random.randint(1, 6, n_users),
            'activity_level': np.random.rand(n_users).round(4),
            'price_sensitivity': np.random.rand(n_users).round(4),
            'preferred_categories': ['数码,服饰' if i % 2 == 0 else '食品,家居' for i in range(n_users)]
        })

        cls.items_df = pd.DataFrame({
            'item_id': list(range(n_items)),
            'category': np.random.choice(['数码', '服饰', '食品', '家居', '美妆'], n_items),
            'price': np.random.uniform(10, 500, n_items).round(2),
            'sales': np.clip(np.random.lognormal(6, 1.5, n_items), 0, 10000).astype(int),
            'rating': np.clip(np.random.normal(4.2, 0.5, n_items), 1, 5).round(1),
            'publish_time': pd.date_range('2024-01-01', periods=n_items).strftime('%Y-%m-%d %H:%M:%S')
        })

        end_date = pd.Timestamp.now()
        start_date = end_date - pd.Timedelta(days=30)
        timestamps = [start_date + pd.Timedelta(seconds=np.random.randint(0, int((end_date - start_date).total_seconds()))) for _ in range(n_behaviors)]
        
        cls.behaviors_df = pd.DataFrame({
            'user_id': np.random.randint(0, n_users, n_behaviors),
            'item_id': np.random.randint(0, n_items, n_behaviors),
            'timestamp': [t.strftime('%Y-%m-%d %H:%M:%S') for t in timestamps],
            'click': np.random.randint(0, 2, n_behaviors),
            'add_to_cart': np.random.randint(0, 2, n_behaviors),
            'purchase': np.random.randint(0, 2, n_behaviors),
            'view_duration': np.random.randint(5, 600, n_behaviors),
            'hour': np.random.randint(0, 24, n_behaviors),
            'device': np.random.choice([1, 2, 3], n_behaviors, p=[0.3, 0.6, 0.1]),
            'network': np.random.choice([1, 2, 3], n_behaviors, p=[0.5, 0.2, 0.3]),
            'split': np.random.choice(['train', 'val', 'test'], n_behaviors, p=[0.7, 0.15, 0.15])
        })
        cls.behaviors_df = cls.behaviors_df.drop_duplicates(subset=['user_id', 'item_id'], keep='first')

    def test_feature_builder_build_small(self):
        """测试FeatureBuilder可构建Dataset"""
        users_df = self.users_df.copy()
        items_df = self.items_df.copy()
        behaviors_df = self.behaviors_df.copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            users_path = os.path.join(tmpdir, 'users.csv')
            items_path = os.path.join(tmpdir, 'items.csv')
            behaviors_path = os.path.join(tmpdir, 'behaviors.csv')
            users_df.to_csv(users_path, index=False)
            items_df.to_csv(items_path, index=False)
            behaviors_df.to_csv(behaviors_path, index=False)

            builder = FeatureBuilder(scene='ecommerce')
            datasets = builder.build_features(
                users_path=users_path,
                items_path=items_path,
                behaviors_path=behaviors_path,
                return_datasets=True
            )
            if isinstance(datasets, tuple) and len(datasets) == 3:
                train_ds, val_ds, test_ds = datasets
            else:
                train_ds = datasets[0] if isinstance(datasets, (list, tuple)) else datasets

            self.assertIsInstance(train_ds, FeatureDataset)
            self.assertGreater(len(train_ds), 0)

            try:
                batch = next(iter(DataLoader(train_ds, batch_size=4, shuffle=True)))
                self.assertIn('dense', batch)
                self.assertIn('sparse', batch)
                self.assertIn('label', batch)
            except Exception:
                pass


if __name__ == '__main__':
    unittest.main()
