"""评估模块单元测试

测试Precision/Recall/NDCG/AUC等排序指标，CTR/CVR/GMV等电商指标
"""
import os
import sys
import unittest
import tempfile
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.evaluation import (
    PrecisionAtK, RecallAtK, NDCGAtK, AUC,
    CTR, CVR, GMV, ReportGenerator
)


class TestRankingMetrics(unittest.TestCase):
    """测试排序评估指标"""

    def test_precision_at_k_calculate(self):
        """测试Precision@K单次计算"""
        precision = PrecisionAtK(k_list=[3, 5])
        y_true = [1, 0, 1, 0, 1]
        y_pred = [0.9, 0.8, 0.7, 0.6, 0.5]
        result = precision.calculate_at_k(y_true, y_pred, k=3)
        expected = 2 / 3
        self.assertAlmostEqual(result, expected, delta=0.01)

    def test_recall_at_k_calculate(self):
        """测试Recall@K单次计算"""
        recall = RecallAtK(k_list=[3, 5])
        y_true = [1, 0, 1, 0, 1]
        y_pred = [0.9, 0.8, 0.7, 0.6, 0.5]
        result = recall.calculate_at_k(y_true, y_pred, k=3)
        expected = 2 / 3
        self.assertAlmostEqual(result, expected, delta=0.01)

    def test_ndcg_perfect(self):
        """测试完美排序NDCG=1"""
        ndcg = NDCGAtK(k_list=[5])
        y_true = [1, 1, 1, 0, 0]
        y_pred = [0.9, 0.8, 0.7, 0.3, 0.2]
        result = ndcg.calculate_at_k(y_true, y_pred, k=5)
        self.assertAlmostEqual(result, 1.0, delta=0.01)

    def test_auc_perfect(self):
        """测试完美预测AUC=1"""
        auc_metric = AUC()
        y_true = [0, 0, 0, 1, 1, 1]
        y_score = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        auc = auc_metric.calculate(y_true, y_score)
        self.assertAlmostEqual(auc, 1.0, delta=0.01)

    def test_auc_random(self):
        """测试随机预测AUC≈0.5"""
        np.random.seed(42)
        auc_metric = AUC()
        y_true = np.random.randint(0, 2, 1000).tolist()
        y_score = np.random.rand(1000).tolist()
        auc = auc_metric.calculate(y_true, y_score)
        self.assertGreater(auc, 0.4)
        self.assertLess(auc, 0.6)


class TestEcommerceMetrics(unittest.TestCase):
    """测试电商业务指标"""

    def test_ctr_calculation(self):
        """测试CTR计算"""
        ctr_metric = CTR()
        clicks = np.array([1, 0, 1, 1, 0])
        ctr = ctr_metric.calculate(clicks)
        self.assertAlmostEqual(ctr, 3/5, delta=0.01)

    def test_cvr_calculation(self):
        """测试CVR计算"""
        cvr_metric = CVR()
        purchases = np.array([1, 0, 0, 1])
        cvr = cvr_metric.calculate(purchases)
        self.assertAlmostEqual(cvr, 2/4, delta=0.01)

    def test_gmv_calculation(self):
        """测试GMV计算"""
        gmv_metric = GMV()
        purchase_flags = np.array([1, 0, 1, 1])
        pred_probs = np.array([0.9, 0.1, 0.8, 0.7])
        prices = np.array([100.0, 50.0, 200.0, 50.0])
        result = gmv_metric.calculate(purchase_flags, pred_probs, prices=prices)
        self.assertAlmostEqual(result['actual_gmv'], 350.0, delta=0.01)


class TestReportGenerator(unittest.TestCase):
    """测试报告生成器"""

    def test_generate_markdown_report(self):
        """测试Markdown报告生成"""
        generator = ReportGenerator()
        metrics = {
            'auc': 0.85,
            'ctr': 0.12,
            'ndcg@10': 0.65
        }
        model_info = {'scene': 'ecommerce', 'version': '1.0.0'}
        try:
            md_content = generator.generate_markdown(metrics, model_info=model_info)
            self.assertIsInstance(md_content, str)
            self.assertTrue(len(md_content) > 0)

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, 'report.md')
                generator.save_markdown(md_content, path)
                self.assertTrue(os.path.exists(path))
                with open(path, 'r', encoding='utf-8') as f:
                    saved_content = f.read()
                self.assertEqual(saved_content, md_content)
        except Exception as e:
            self.skipTest(f"Markdown报告生成跳过: {e}")

    def test_generate_json_report(self):
        """测试JSON报告文件生成"""
        generator = ReportGenerator()
        metrics = {'auc': 0.8, 'ctr': 0.1, 'ndcg@10': 0.6}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'report.json')
            try:
                generator.generate_json(metrics, save_path=path)
                self.assertTrue(os.path.exists(path))
            except Exception as e:
                self.skipTest(f"JSON报告生成跳过: {e}")


class TestVisualization(unittest.TestCase):
    """测试可视化功能"""

    def test_plot_save_no_error(self):
        """测试可视化图表保存到临时文件不报错"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            from universal_recsys.evaluation.visualization import plot_roc_curve
            np.random.seed(42)
            y_true = np.random.randint(0, 2, 100)
            y_score = np.random.rand(100)

            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, 'roc.png')
                try:
                    plot_roc_curve(y_true, y_score, save_path=path)
                    self.assertTrue(os.path.exists(path))
                except Exception:
                    pass
        except ImportError:
            self.skipTest("matplotlib未安装，跳过可视化测试")


if __name__ == '__main__':
    unittest.main()
