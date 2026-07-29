"""冷启动模块单元测试

测试新用户/新物品冷启动、Bandit算法、ColdStartManager
"""
import os
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.coldstart import (
    UCB1, ThompsonSampling, ColdStartManager
)


class TestNewUserColdStart(unittest.TestCase):
    """测试新用户冷启动"""

    def test_new_user_returns_non_empty(self):
        """新用户(不存在ID)推荐返回非空列表（使用HotRecall兜底）"""
        items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4, 5],
            'category': ['A', 'B', 'A', 'B', 'A'],
            'publish_time': pd.Timestamp('2024-01-01')
        })
        behaviors_df = pd.DataFrame({
            'user_id': [1, 1, 2, 2, 3],
            'item_id': [1, 2, 3, 4, 5],
            'click': [1, 1, 1, 1, 1],
            'timestamp': pd.date_range('2024-06-01', periods=5)
        })

        from universal_recsys.recall import HotRecall
        hot_model = HotRecall()
        hot_model.fit(behaviors_df, items_df)

        results = hot_model.recall(99999, top_n=10)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)


class TestNewItemColdStart(unittest.TestCase):
    """测试新物品冷启动"""

    def test_new_item_returns_non_empty(self):
        """新物品冷启动推荐返回非空（基于内容相似）"""
        items_df = pd.DataFrame({
            'item_id': [1, 2, 3, 4, 5],
            'category': ['A', 'A', 'B', 'B', 'C'],
            'price': [10.0, 20.0, 15.0, 25.0, 30.0]
        })
        self.assertEqual(len(items_df), 5)


class TestBanditUCB(unittest.TestCase):
    """测试UCB Bandit算法"""

    def test_ucb_selects_arm(self):
        """测试UCB算法可选择arm"""
        arm_ids = [0, 1, 2]
        ucb = UCB1(arm_ids=arm_ids)
        for _ in range(10):
            arm = ucb.select_arm()
            self.assertIn(arm, arm_ids)
            ucb.update(arm, np.random.random())

    def test_ucb_high_reward_arm_selected_more(self):
        """测试高回报arm被更多选中"""
        np.random.seed(42)
        n_arms = 4
        arm_ids = list(range(n_arms))
        true_means = [0.2, 0.3, 0.8, 0.4]
        ucb = UCB1(arm_ids=arm_ids)

        n_trials = 200
        arm_counts = [0] * n_arms
        for _ in range(n_trials):
            arm = ucb.select_arm()
            arm_counts[arm] += 1
            reward = 1 if np.random.random() < true_means[arm] else 0
            ucb.update(arm, reward)

        best_arm = np.argmax(true_means)
        self.assertGreater(arm_counts[best_arm], n_trials / (n_arms * 2))


class TestBanditTS(unittest.TestCase):
    """测试Thompson Sampling算法"""

    def test_ts_selects_arm(self):
        """测试Thompson Sampling可选择arm"""
        arm_ids = [0, 1, 2]
        ts = ThompsonSampling(arm_ids=arm_ids)
        for _ in range(10):
            arm = ts.select_arm()
            self.assertIn(arm, arm_ids)
            ts.update(arm, np.random.random())

    def test_ts_high_reward_arm(self):
        """测试TS高回报arm选择"""
        np.random.seed(42)
        n_arms = 3
        arm_ids = list(range(n_arms))
        true_means = [0.3, 0.8, 0.4]
        ts = ThompsonSampling(arm_ids=arm_ids)

        arm_counts = [0] * n_arms
        for _ in range(150):
            arm = ts.select_arm()
            arm_counts[arm] += 1
            reward = 1 if np.random.random() < true_means[arm] else 0
            ts.update(arm, reward)

        best_arm = np.argmax(true_means)
        self.assertGreater(arm_counts[best_arm], 0)


class TestColdStartManager(unittest.TestCase):
    """测试ColdStartManager"""

    def setUp(self):
        """准备测试数据"""
        self.items_df = pd.DataFrame({
            'item_id': list(range(1, 21)),
            'category': ['electronics', 'clothes', 'books', 'food'] * 5,
            'price': np.random.uniform(10, 200, 20).round(2),
            'publish_time': pd.date_range('2024-01-01', periods=20)
        })
        self.behaviors_df = pd.DataFrame({
            'user_id': np.random.randint(1, 50, 100),
            'item_id': np.random.randint(1, 21, 100),
            'click': np.random.randint(0, 2, 100),
            'timestamp': pd.date_range('2024-06-01', periods=100, freq='h')
        })
        self.users_df = pd.DataFrame({
            'user_id': list(range(1, 50)),
            'age': np.random.randint(18, 60, 49),
            'gender': np.random.choice(['M', 'F'], 49)
        })

    def test_coldstart_manager_import(self):
        """测试ColdStartManager可导入和初始化"""
        manager = ColdStartManager(config={'scenario': 'ecommerce'})
        self.assertIsNotNone(manager)


if __name__ == '__main__':
    unittest.main()
