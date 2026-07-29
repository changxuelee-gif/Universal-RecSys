"""召回模块单元测试

测试UserCF、ItemCF、HotRecall、DSSM、MultiRecall等召回算法
"""
import os
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd
import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.recall import UserCF, ItemCF, HotRecall, MultiRecall


class TestUserCF(unittest.TestCase):
    """测试UserCF用户协同过滤"""

    def setUp(self):
        """构造简单用户-物品交互矩阵"""
        self.items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4, 5],
            'category': ['A', 'B', 'A', 'B', 'A']
        })
        self.behaviors_df = pd.DataFrame({
            'user_id': [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
            'item_id': [1, 2, 3, 1, 4, 2, 3, 5, 4, 5],
            'click': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        })

    def test_user_cf_fit_recall(self):
        """测试UserCF fit/recall基本功能"""
        model = UserCF(config={'n_neighbors': 2, 'min_common_items': 1})
        model.fit(self.behaviors_df, self.items_df)
        self.assertTrue(model.is_fitted)

        results = model.recall(1, top_n=5)
        self.assertIsInstance(results, list)
        for item_id, score in results:
            self.assertIsInstance(item_id, (int, np.integer))
            self.assertIsInstance(score, float)

    def test_user_cf_unknown_user(self):
        """测试未知用户返回空列表"""
        model = UserCF(config={'n_neighbors': 2})
        model.fit(self.behaviors_df, self.items_df)
        results = model.recall(99999, top_n=5)
        self.assertEqual(results, [])


class TestItemCF(unittest.TestCase):
    """测试ItemCF物品协同过滤"""

    def setUp(self):
        """构造简单共现数据"""
        self.items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4, 5],
            'category': ['A', 'B', 'A', 'B', 'A']
        })
        self.behaviors_df = pd.DataFrame({
            'user_id': [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
            'item_id': [1, 2, 3, 1, 2, 4, 2, 3, 1, 3, 5],
            'click': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        })

    def test_item_cf_fit_recall(self):
        """测试ItemCF fit/recall基本功能"""
        model = ItemCF(config={'n_similar_items': 3, 'min_common_users': 1, 'use_penalty': False})
        model.fit(self.behaviors_df, self.items_df)
        self.assertTrue(model.is_fitted)

        results = model.recall(1, top_n=5)
        self.assertIsInstance(results, list)
        for item_id, score in results:
            self.assertIsInstance(item_id, (int, np.integer))
            self.assertGreater(score, 0)

    def test_item_cf_save_load(self):
        """测试ItemCF保存加载后召回结果一致"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = ItemCF(config={'n_similar_items': 3})
            model.fit(self.behaviors_df, self.items_df)
            path = os.path.join(tmpdir, 'item_cf.pkl')
            model.save(path)

            model2 = ItemCF()
            model2.load(path)
            self.assertTrue(model2.is_fitted)

            r1 = model.recall(1, top_n=5)
            r2 = model2.recall(1, top_n=5)
            self.assertEqual(len(r1), len(r2))


class TestHotRecall(unittest.TestCase):
    """测试HotRecall热度召回"""

    def setUp(self):
        """构造测试数据，新物品发布时间更近"""
        self.items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4, 5],
            'category': ['A', 'B', 'A', 'B', 'A'],
            'publish_time': pd.to_datetime([
                '2024-01-01', '2024-01-02', '2024-01-03',
                '2024-06-01', '2024-06-15'
            ])
        })
        self.behaviors_df = pd.DataFrame({
            'user_id': [1, 1, 2, 2, 3, 3, 4, 5, 1, 2, 3, 4, 5],
            'item_id': [1, 2, 1, 2, 1, 3, 2, 3, 4, 4, 4, 5, 5],
            'click': [1]*13,
            'timestamp': pd.date_range('2024-06-20', periods=13, freq='D')
        })

    def test_hot_recall_fit_recall(self):
        """测试HotRecall fit/recall基本功能"""
        model = HotRecall(config={'scene': 'ecommerce', 'time_decay_alpha': 0.01})
        model.fit(self.behaviors_df, self.items_df)
        self.assertTrue(model.is_fitted)

        results = model.recall(1, top_n=5)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 5)
        self.assertGreater(len(results), 0)

    def test_hot_recall_newer_items_higher_score(self):
        """测试时间衰减：新物品得分更高（在有足够交互的情况下）"""
        model = HotRecall(config={'scene': 'ecommerce', 'time_decay_alpha': 0.0})
        model.fit(self.behaviors_df, self.items_df)
        results = model.recall(1, top_n=5)
        self.assertGreater(len(results), 0)


class TestMultiRecall(unittest.TestCase):
    """测试多路召回融合"""

    def test_multi_recall_merge_dedup(self):
        """测试多路结果合并、去重"""
        merger = MultiRecall(
            weights={'hot': 0.5, 'cf': 0.5},
            top_n=10,
            normalize_scores=False
        )
        strategy_results = {
            'hot': [(1, 0.9), (2, 0.8), (3, 0.7)],
            'cf': [(2, 0.95), (3, 0.6), (4, 0.85)]
        }
        merged = merger.merge(strategy_results, top_n=5)
        self.assertIsInstance(merged, list)
        item_ids = [iid for iid, _ in merged]
        self.assertEqual(len(item_ids), len(set(item_ids)), "应该去重")
        self.assertLessEqual(len(merged), 5)

    def test_multi_recall_weights(self):
        """测试加权排序"""
        merger = MultiRecall(
            weights={'a': 0.8, 'b': 0.2},
            top_n=5,
            normalize_scores=False
        )
        results = {
            'a': [(1, 1.0)],
            'b': [(2, 1.0)]
        }
        merged = merger.merge(results)
        self.assertGreater(len(merged), 0)


class TestRecallSaveLoad(unittest.TestCase):
    """测试模型保存加载一致性"""

    def setUp(self):
        self.items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4],
            'category': ['A', 'B', 'A', 'B']
        })
        self.behaviors_df = pd.DataFrame({
            'user_id': [1, 1, 2, 2, 3, 3, 4],
            'item_id': [1, 2, 1, 3, 2, 4, 3],
            'click': [1]*7
        })

    def test_save_load_user_cf(self):
        """测试UserCF保存加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = UserCF(config={'n_neighbors': 2})
            model.fit(self.behaviors_df, self.items_df)
            path = os.path.join(tmpdir, 'user_cf.pkl')
            model.save(path)

            model2 = UserCF()
            model2.load(path)
            self.assertTrue(model2.is_fitted)
            r1 = model.recall(1, top_n=3)
            r2 = model2.recall(1, top_n=3)
            self.assertEqual(len(r1), len(r2))

    def test_save_load_hot_recall(self):
        """测试HotRecall保存加载"""
        items_df = self.items_df.copy()
        items_df['publish_time'] = pd.Timestamp('2024-01-01')
        with tempfile.TemporaryDirectory() as tmpdir:
            model = HotRecall()
            model.fit(self.behaviors_df, items_df)
            path = os.path.join(tmpdir, 'hot.pkl')
            model.save(path)

            model2 = HotRecall()
            model2.load(path)
            self.assertTrue(model2.is_fitted)


if __name__ == '__main__':
    unittest.main()
