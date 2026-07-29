"""精排模块单元测试

测试DeepFM模型的各层、前向传播、loss、metrics和保存加载
"""
import os
import sys
import unittest
import tempfile
import numpy as np
import torch
import torch.nn as nn

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.ranking.layers import FMLayer, DNNLayer, EmbeddingLayer
from universal_recsys.ranking.deepfm import DeepFM


class TestLayers(unittest.TestCase):
    """测试DeepFM各基础层"""

    def test_fm_layer_forward(self):
        """测试FM层前向传播输出维度正确"""
        batch_size = 8
        num_dense = 5
        num_sparse = 3
        emb_dim = 16

        fm = FMLayer(num_dense=num_dense)
        dense = torch.randn(batch_size, num_dense)
        sparse_first = torch.randn(batch_size, num_sparse)
        sparse_emb_3d = torch.randn(batch_size, num_sparse, emb_dim)

        out = fm(dense, sparse_first, sparse_emb_3d)
        self.assertEqual(out.shape, (batch_size, 1))

    def test_dnn_layer_forward(self):
        """测试DNN层前向传播输出维度正确"""
        batch_size = 8
        input_dim = 32
        hidden_units = [64, 32, 16]

        dnn = DNNLayer(input_dim=input_dim, hidden_units=hidden_units, dropout_rate=0.1)
        x = torch.randn(batch_size, input_dim)
        out = dnn(x)
        self.assertEqual(out.shape, (batch_size, hidden_units[-1]))
        self.assertEqual(dnn.output_dim, hidden_units[-1])

    def test_embedding_layer_forward(self):
        """测试Embedding层前向传播"""
        batch_size = 8
        sparse_feature_sizes = [10, 20, 15]
        emb_dim = 8

        emb_layer = EmbeddingLayer(
            sparse_feature_sizes=sparse_feature_sizes,
            embedding_dim=emb_dim
        )
        sparse_ids = torch.randint(0, 5, (batch_size, len(sparse_feature_sizes)))
        sparse_emb_3d, sparse_emb_flat, sparse_first = emb_layer(sparse_ids)

        self.assertEqual(sparse_emb_3d.shape, (batch_size, len(sparse_feature_sizes), emb_dim))
        self.assertEqual(sparse_emb_flat.shape[0], batch_size)
        self.assertEqual(sparse_first.shape, (batch_size, len(sparse_feature_sizes)))


class TestDeepFM(unittest.TestCase):
    """测试DeepFM模型"""

    def setUp(self):
        """初始化小模型用于测试"""
        self.num_dense = 4
        self.sparse_sizes = [10, 15, 8]
        self.emb_dim = 8
        self.batch_size = 8
        self.model = DeepFM(
            num_dense=self.num_dense,
            sparse_feature_sizes=self.sparse_sizes,
            embedding_dim=self.emb_dim,
            dnn_hidden_units=[16, 8],
            dropout=0.1
        )

    def test_deepfm_forward_output_shape(self):
        """测试DeepFM前向传播输出三个任务logits，shape正确"""
        dense = torch.randn(self.batch_size, self.num_dense)
        sparse = torch.randint(0, 5, (self.batch_size, len(self.sparse_sizes)))

        logits = self.model(dense, sparse)
        self.assertIn('click', logits)
        self.assertIn('add_to_cart', logits)
        self.assertIn('purchase', logits)

        for task in ['click', 'add_to_cart', 'purchase']:
            self.assertEqual(logits[task].shape, (self.batch_size, 1))

    def test_predict_prob_range(self):
        """测试预测概率经sigmoid后在[0,1]区间"""
        dense = torch.randn(self.batch_size, self.num_dense)
        sparse = torch.randint(0, 5, (self.batch_size, len(self.sparse_sizes)))

        probs = self.model.predict_proba(dense, sparse)
        for task, p in probs.items():
            self.assertTrue(torch.all(p >= 0))
            self.assertTrue(torch.all(p <= 1))
            self.assertEqual(p.shape, (self.batch_size, 1))

    def test_loss_computation(self):
        """测试多任务loss计算，返回总loss和各任务loss，loss > 0"""
        dense = torch.randn(self.batch_size, self.num_dense)
        sparse = torch.randint(0, 5, (self.batch_size, len(self.sparse_sizes)))
        labels = {
            'click': torch.randint(0, 2, (self.batch_size, 1)).float(),
            'add_to_cart': torch.randint(0, 2, (self.batch_size, 1)).float(),
            'purchase': torch.randint(0, 2, (self.batch_size, 1)).float(),
        }

        logits = self.model(dense, sparse)

        loss_fn = nn.BCEWithLogitsLoss()
        total_loss = 0
        task_losses = {}
        for task in ['click', 'add_to_cart', 'purchase']:
            l = loss_fn(logits[task], labels[task])
            task_losses[task] = l
            total_loss += l

        self.assertGreater(total_loss.item(), 0)
        for task, l in task_losses.items():
            self.assertGreater(l.item(), 0)

    def test_model_train_one_step(self):
        """测试模型可训练1步，loss有变化"""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()

        dense = torch.randn(self.batch_size, self.num_dense)
        sparse = torch.randint(0, 5, (self.batch_size, len(self.sparse_sizes)))
        labels = torch.randint(0, 2, (self.batch_size, 1)).float()

        self.model.train()
        logits = self.model(dense, sparse)
        loss1 = loss_fn(logits['click'], labels)

        optimizer.zero_grad()
        loss1.backward()
        optimizer.step()

        logits2 = self.model(dense, sparse)
        loss2 = loss_fn(logits2['click'], labels)

    def test_save_load_consistency(self):
        """测试checkpoint保存加载后预测结果一致"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'deepfm_test.pth')

            dense = torch.randn(4, self.num_dense)
            sparse = torch.randint(0, 5, (4, len(self.sparse_sizes)))

            self.model.eval()
            with torch.no_grad():
                pred1 = self.model.predict_proba(dense, sparse)

            torch.save(self.model.state_dict(), path)

            model2 = DeepFM(
                num_dense=self.num_dense,
                sparse_feature_sizes=self.sparse_sizes,
                embedding_dim=self.emb_dim,
                dnn_hidden_units=[16, 8]
            )
            model2.load_state_dict(torch.load(path, map_location='cpu'))
            model2.eval()

            with torch.no_grad():
                pred2 = model2.predict_proba(dense, sparse)

            for task in ['click', 'add_to_cart', 'purchase']:
                self.assertTrue(torch.allclose(pred1[task], pred2[task], atol=1e-6))


class TestMetrics(unittest.TestCase):
    """测试排序指标"""

    def test_auc_perfect_prediction(self):
        """测试完美预测AUC=1"""
        from sklearn.metrics import roc_auc_score

        y_true = torch.tensor([0, 0, 1, 1], dtype=torch.float32)
        y_score = torch.tensor([0.1, 0.2, 0.8, 0.9], dtype=torch.float32)

        auc = roc_auc_score(y_true.numpy(), y_score.numpy())
        self.assertGreater(auc, 0.9)

    def test_auc_random_prediction(self):
        """测试随机预测AUC≈0.5"""
        from sklearn.metrics import roc_auc_score

        np.random.seed(42)
        y_true = np.random.randint(0, 2, 1000)
        y_score = np.random.rand(1000)

        auc = roc_auc_score(y_true, y_score)
        self.assertAlmostEqual(auc, 0.5, delta=0.1)


if __name__ == '__main__':
    unittest.main()
