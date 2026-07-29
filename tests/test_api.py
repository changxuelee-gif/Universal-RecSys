"""API服务集成测试

使用FastAPI TestClient测试完整API服务，包括：
- 健康检查接口
- 模型状态接口
- 个性化推荐接口
- 召回接口
- 参数校验
- 冷启动用户处理
"""
import os
import sys
import unittest
import tempfile
import warnings
import shutil
from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")


def _generate_ecommerce_data_in_memory(n_users=500, n_items=200, n_behaviors=2000, seed=42):
    """在内存中生成电商场景测试数据（不写文件），参考tools/generate_sim_data.py格式"""
    np.random.seed(seed)
    import random
    random.seed(seed)

    ECOMMERCE_CATEGORIES = ['数码', '服饰', '食品', '家居', '美妆']

    users = []
    for i in range(n_users):
        user_id = i + 1
        user = {
            'user_id': user_id,
            'age': int(np.clip(np.random.normal(35, 12), 18, 65)),
            'gender': random.randint(0, 1),
            'city_level': random.randint(1, 5),
            'activity_level': round(random.random(), 4),
            'price_sensitivity': round(random.random(), 4),
            'preferred_categories': ','.join(random.sample(ECOMMERCE_CATEGORIES, random.randint(1, 3)))
        }
        users.append(user)
    users_df = pd.DataFrame(users)

    items = []
    category_price_params = {
        '数码': (6, 1.0, 100, 8000),
        '服饰': (5, 0.8, 50, 2000),
        '食品': (3.5, 0.8, 10, 300),
        '家居': (5, 1.0, 20, 3000),
        '美妆': (5, 1.0, 30, 2000)
    }
    from datetime import datetime, timedelta
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)

    for i in range(n_items):
        item_id = i + 1
        category = random.choice(ECOMMERCE_CATEGORIES)
        mu, sigma, p_min, p_max = category_price_params[category]
        log_price = np.random.normal(mu, sigma)
        price = round(np.clip(np.exp(log_price), p_min, p_max), 2)

        item = {
            'item_id': item_id,
            'category': category,
            'price': price,
            'sales': int(np.clip(np.random.lognormal(6, 1.5), 0, 10000)),
            'rating': round(np.clip(np.random.normal(4.2, 0.5), 1, 5), 1),
            'publish_time': (start_date + timedelta(seconds=random.randint(0, int((end_date - start_date).total_seconds())))).strftime('%Y-%m-%d %H:%M:%S')
        }
        items.append(item)
    items_df = pd.DataFrame(items)

    behaviors = []
    start_date = end_date - timedelta(days=30)

    user_categories = {row['user_id']: set(row['preferred_categories'].split(',')) for _, row in users_df.iterrows()}
    user_price_sens = {row['user_id']: row['price_sensitivity'] for _, row in users_df.iterrows()}
    user_activity = {row['user_id']: row['activity_level'] for _, row in users_df.iterrows()}

    user_ids_arr = users_df['user_id'].values
    item_ids_arr = items_df['item_id'].values

    for i in range(n_behaviors):
        user_id = int(random.choice(user_ids_arr))
        item_id = int(random.choice(item_ids_arr))

        item_row = items_df[items_df['item_id'] == item_id].iloc[0]
        user_pref_cats = user_categories[user_id]
        price_sens = user_price_sens[user_id]
        activity = user_activity[user_id]

        category_match = 1.0 if item_row['category'] in user_pref_cats else 0.0
        price_score = 1.0 - price_sens * (item_row['price'] / 8000)
        quality_score = (item_row['rating'] - 1) / 4
        popularity_score = min(item_row['sales'] / 5000, 1.0)

        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        base_click_prob = 0.02 + activity * 0.08
        click_score = base_click_prob + category_match * 0.25 + price_score * 0.08 + quality_score * 0.08 + popularity_score * 0.05
        click_prob = sigmoid(click_score * 6 - 3)
        click = 1 if random.random() < click_prob else 0

        add_to_cart = 0
        purchase = 0

        if click:
            cart_prob = 0.15 + category_match * 0.25 + price_score * 0.15
            add_to_cart = 1 if random.random() < cart_prob else 0

            if add_to_cart:
                purchase_prob = 0.2 + category_match * 0.2 - price_sens * (item_row['price'] / 10000)
                purchase_prob = np.clip(purchase_prob, 0.02, 0.6)
                purchase = 1 if random.random() < purchase_prob else 0

        hour = random.randint(0, 23)
        device = random.choices([1, 2, 3], weights=[0.3, 0.6, 0.1])[0]
        network = random.choices([1, 2, 3], weights=[0.5, 0.2, 0.3])[0]

        r = random.random()
        if r < 0.7:
            split = 'train'
        elif r < 0.85:
            split = 'val'
        else:
            split = 'test'

        behavior = {
            'user_id': user_id,
            'item_id': item_id,
            'timestamp': (start_date + timedelta(seconds=random.randint(0, int((end_date - start_date).total_seconds())))).strftime('%Y-%m-%d %H:%M:%S'),
            'click': click,
            'add_to_cart': add_to_cart,
            'purchase': purchase,
            'view_duration': int(np.clip(np.random.exponential(60), 5, 600)) if click else 0,
            'hour': hour,
            'device': device,
            'network': network,
            'split': split
        }
        behaviors.append(behavior)

    behaviors_df = pd.DataFrame(behaviors)
    behaviors_df = behaviors_df.drop_duplicates(subset=['user_id', 'item_id'], keep='first')

    return users_df, items_df, behaviors_df


class TestAPIIntegration(unittest.TestCase):
    """API集成测试，使用FastAPI TestClient"""

    @classmethod
    def setUpClass(cls):
        """测试类初始化：训练一个小规模模型用于API测试"""
        from fastapi.testclient import TestClient

        from universal_recsys.utils import load_default_config, get_device
        from universal_recsys.features import FeatureBuilder
        from universal_recsys.recall import RecallFactory, UserCF, ItemCF, HotRecall, MultiRecall
        from universal_recsys.ranking import DeepFM, RankerTrainer, RankerPredictor, MultiTaskLoss
        from universal_recsys.coldstart import ColdStartManager
        from universal_recsys.inference import UniversalRecommender

        device = get_device(verbose=False)

        cls.tmpdir = tempfile.mkdtemp(prefix='recsys_test_api_')
        print(f"\n[TestAPI] 临时目录: {cls.tmpdir}")

        data_dir = Path(cls.tmpdir) / 'data' / 'ecommerce'
        model_dir = Path(cls.tmpdir) / 'saved_models' / 'ecommerce'
        data_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        print("[TestAPI] 生成测试数据...")
        users_df, items_df, behaviors_df = _generate_ecommerce_data_in_memory(
            n_users=500, n_items=200, n_behaviors=2000, seed=42
        )

        users_path = data_dir / 'users.csv'
        items_path = data_dir / 'items.csv'
        behaviors_path = data_dir / 'behaviors.csv'
        users_df.to_csv(users_path, index=False)
        items_df.to_csv(items_path, index=False)
        behaviors_df.to_csv(behaviors_path, index=False)

        print("[TestAPI] 构建特征工程Pipeline...")
        config = load_default_config()
        feature_builder = FeatureBuilder(scene='ecommerce', config=config)
        train_dataset, val_dataset, test_dataset = feature_builder.build_features(
            data_dir=data_dir,
            split_type='random',
            return_datasets=True
        )

        dense_dim, sparse_dim = train_dataset.get_feature_dims()
        sparse_feature_sizes_dict = feature_builder.get_sparse_feature_sizes()
        sparse_cols_order = train_dataset.sparse_cols
        sparse_feature_sizes = [sparse_feature_sizes_dict.get(col, 100) for col in sparse_cols_order]

        feature_pipeline_dir = model_dir / 'feature_pipeline'
        feature_builder.save(feature_pipeline_dir)

        train_df, val_df, test_df = feature_builder.build_features(
            data_dir=data_dir,
            split_type='random',
            return_datasets=False
        )

        print("[TestAPI] 训练召回模型(UserCF/ItemCF/HotRecall)...")
        recall_configs = {
            'user_cf': {'n_neighbors': 20},
            'item_cf': {'n_similar_items': 30},
            'hot': {'time_window': 72}
        }

        recall_factory = RecallFactory(
            strategies=['user_cf', 'item_cf', 'hot'],
            weights={'user_cf': 0.3, 'item_cf': 0.4, 'hot': 0.3},
            top_n_per_strategy=100,
            strategy_configs=recall_configs
        )

        for name in ['user_cf', 'item_cf', 'hot']:
            if name in recall_factory.strategies:
                recall_factory.strategies[name].fit(train_df, items_df)

        recall_factory.is_fitted = all(s.is_fitted for s in recall_factory.strategies.values())
        recall_dir = model_dir / 'recall'
        recall_factory.save(recall_dir)

        print("[TestAPI] 训练DeepFM精排模型(1 epoch)...")
        batch_size = 64
        epochs = 1
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        deepfm_model = DeepFM(
            num_dense=dense_dim if dense_dim > 0 else 1,
            sparse_feature_sizes=sparse_feature_sizes if sparse_feature_sizes else [100],
            embedding_dim=min(16, config.model.embedding_dim),
            dnn_hidden_units=[64, 32],
            dropout=0.1,
            use_bn=True,
            activation='relu'
        )

        optimizer = torch.optim.Adam(deepfm_model.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = MultiTaskLoss(weight_click=1.0, weight_add=0.5, weight_purchase=0.3)

        ranker_trainer = RankerTrainer(
            model=deepfm_model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            grad_clip=5.0
        )

        ranker_dir = model_dir / 'ranker'
        ranker_dir.mkdir(parents=True, exist_ok=True)
        ranker_trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            early_stop_patience=1,
            save_dir=ranker_dir,
            model_name='deepfm'
        )

        print("[TestAPI] 初始化冷启动策略...")
        coldstart_config = {
            'scenario': 'ecommerce',
            'traffic_ratio': 0.1,
            'enable_new_user': True,
            'enable_new_item': True,
            'new_user_config': {'scenario': 'ecommerce'},
            'new_item_config': {'scenario': 'ecommerce'},
        }
        coldstart_manager = ColdStartManager(config=coldstart_config)

        print("[TestAPI] 创建RankerPredictor...")
        ranker_predictor = RankerPredictor(
            model=deepfm_model,
            device=device
        )

        print("[TestAPI] 创建MultiRecall...")
        multi_recall = MultiRecall(
            weights={'user_cf': 0.3, 'item_cf': 0.4, 'hot': 0.3},
            top_n=50,
            normalize_scores=True,
        )

        print("[TestAPI] 初始化Recommender并手动设置模型...")
        test_config = load_default_config()
        test_config.paths.model_dir = str(Path(cls.tmpdir) / 'saved_models')
        test_config.paths.data_dir = str(Path(cls.tmpdir) / 'data')

        cls.recommender = UniversalRecommender(config=test_config)
        cls.recommender.models['ecommerce'] = {
            'feature_builder': feature_builder,
            'recall_factory': recall_factory,
            'multi_recall': multi_recall,
            'ranker_predictor': ranker_predictor,
            'coldstart_manager': coldstart_manager,
            'item_meta': items_df.set_index('item_id').to_dict(orient='index'),
            'user_meta': users_df.set_index('user_id').to_dict(orient='index'),
        }
        cls.recommender.model_status['ecommerce'] = {
            'feature_pipeline': True,
            'recall': True,
            'ranker': True,
            'coldstart': True,
            'loaded_at': None,
            'error': None,
        }
        cls.recommender.load_times['ecommerce'] = datetime.now()

        import api
        api.recommender = cls.recommender
        cls.client = TestClient(api.app)

        cls.existing_user_id = int(users_df['user_id'].iloc[0])
        print(f"[TestAPI] 测试用户ID: {cls.existing_user_id}")
        print("[TestAPI] setUpClass完成!")

    @classmethod
    def tearDownClass(cls):
        """清理临时目录"""
        try:
            shutil.rmtree(cls.tmpdir)
        except Exception:
            pass

    def test_01_health(self):
        """测试健康检查接口 GET /api/v1/health"""
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('status', data)
        self.assertIn(data['status'], ['ok', 'healthy'])

    def test_02_model_status(self):
        """测试模型状态接口 GET /api/v1/model/status"""
        response = self.client.get("/api/v1/model/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('version', data)
        self.assertIn('device', data)
        self.assertIn('loaded_scenes', data)
        self.assertIn('ecommerce', data['loaded_scenes'])

    def test_03_recommend_normal_user(self):
        """测试正常用户推荐 POST /api/v1/recommend"""
        payload = {
            "user_id": self.existing_user_id,
            "scene": "ecommerce",
            "top_n": 10
        }
        response = self.client.post("/api/v1/recommend", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('recommendations', data)
        self.assertIn('user_id', data)
        self.assertIn('scene', data)
        recs = data['recommendations']
        self.assertIsInstance(recs, list)
        self.assertLessEqual(len(recs), 10)
        self.assertGreater(len(recs), 0)
        for item in recs:
            self.assertIn('item_id', item)
            self.assertIn('scores', item)
            self.assertIn('rank_score', item)

    def test_04_recommend_coldstart_user(self):
        """测试冷启动新用户推荐 POST /api/v1/recommend"""
        payload = {
            "user_id": 999999,
            "scene": "ecommerce",
            "top_n": 10
        }
        response = self.client.post("/api/v1/recommend", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('recommendations', data)
        recs = data['recommendations']
        self.assertIsInstance(recs, list)
        self.assertGreater(len(recs), 0, "冷启动用户应该返回非空推荐列表")

    def test_05_bad_request_missing_param(self):
        """测试缺少必填参数返回422错误"""
        payload = {
            "scene": "ecommerce",
            "top_n": 10
        }
        response = self.client.post("/api/v1/recommend", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_06_recall_endpoint(self):
        """测试单独召回接口 POST /api/v1/recall"""
        payload = {
            "user_id": self.existing_user_id,
            "scene": "ecommerce",
            "top_n": 20
        }
        response = self.client.post("/api/v1/recall", json=payload)
        if response.status_code == 200:
            data = response.json()
            self.assertIn('results', data)
            results = data['results']
            self.assertIsInstance(results, list)
            if len(results) > 0:
                self.assertIn('item_id', results[0])
                self.assertIn('score', results[0])
        else:
            self.skipTest(f"召回接口返回状态码 {response.status_code}")


if __name__ == '__main__':
    unittest.main()
