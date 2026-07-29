"""工具模块单元测试

测试配置加载、设备检测、日志、随机种子等工具函数
"""
import os
import sys
import unittest
import tempfile
import logging
import io
from contextlib import redirect_stdout
import numpy as np

# 确保项目根目录在sys.path中
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from universal_recsys.utils import (
    load_config, load_default_config, get_default_config_path, Config,
    setup_logger, get_logger,
)
from universal_recsys.utils import device as device_module
from universal_recsys.utils import seed as seed_module


class TestConfig(unittest.TestCase):
    """测试配置加载模块"""

    def setUp(self):
        """测试前准备"""
        self.default_config_path = get_default_config_path()

    def test_get_default_config_path(self):
        """测试获取默认配置路径"""
        path = get_default_config_path()
        self.assertTrue(path.exists(), f"默认配置文件不存在: {path}")
        self.assertTrue(str(path).endswith('configs/default.yaml'))

    def test_load_default_config(self):
        """测试加载默认配置"""
        config = load_default_config()
        self.assertIsInstance(config, Config)
        self.assertIn('scene', config)
        self.assertIn('model', config)
        self.assertIn('training', config)

    def test_config_dot_access(self):
        """测试Config点号访问"""
        config = Config({'a': {'b': 1}, 'c': 2})
        self.assertEqual(config.a.b, 1)
        self.assertEqual(config.c, 2)
        config.a.b = 3
        self.assertEqual(config.a.b, 3)

    def test_config_dict_access(self):
        """测试Config字典访问"""
        config = Config({'a': 1, 'b': {'c': 2}})
        self.assertEqual(config['a'], 1)
        self.assertEqual(config['b']['c'], 2)

    def test_config_to_dict(self):
        """测试Config转普通字典"""
        config = Config({'a': {'b': 1}})
        d = config.to_dict()
        self.assertIsInstance(d, dict)
        self.assertNotIsInstance(d['a'], Config)
        self.assertEqual(d['a']['b'], 1)


class TestDevice(unittest.TestCase):
    """测试设备检测模块"""

    def test_get_device_returns_cpu_when_forced(self):
        """测试强制使用CPU时返回cpu设备"""
        import torch
        device = device_module.get_device(use_cuda=False, use_mps=False, verbose=False)
        self.assertEqual(device.type, 'cpu')

    def test_get_device_from_config_cpu(self):
        """测试从配置获取CPU设备"""
        import torch
        device = device_module.get_device_from_config("cpu", verbose=False)
        self.assertEqual(device.type, 'cpu')

    def test_get_device_count(self):
        """测试获取设备数量"""
        count = device_module.get_device_count()
        self.assertIsInstance(count, int)
        self.assertGreaterEqual(count, 0)


class TestLogger(unittest.TestCase):
    """测试日志模块"""

    def test_setup_logger(self):
        """测试日志初始化"""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            logger_name = f'test_logger_{os.getpid()}'
            logger = setup_logger(
                name=logger_name,
                log_dir=tmpdir,
                level=logging.DEBUG,
                console_level=logging.INFO,
                file_level=logging.DEBUG,
                log_filename='test.log'
            )
            self.assertIsInstance(logger, logging.Logger)

    def test_logger_info_warning_error(self):
        """测试logger可正常输出各级别日志"""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            logger_name = f'test_logger2_{os.getpid()}'
            logger = setup_logger(
                name=logger_name,
                log_dir=tmpdir,
                level=logging.DEBUG,
                log_filename='test2.log'
            )
            logger.info("测试info消息")
            logger.warning("测试warning消息")
            logger.error("测试error消息")
            logger.debug("测试debug消息")

            log_file = os.path.join(tmpdir, 'test2.log')
            self.assertTrue(os.path.exists(log_file))
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
            self.assertIn("测试info消息", content)
            self.assertIn("测试warning消息", content)
            self.assertIn("测试error消息", content)

    def test_get_logger(self):
        """测试获取logger"""
        logger_name = f'test_get_logger_{os.getpid()}'
        logger = get_logger(logger_name)
        self.assertIsInstance(logger, logging.Logger)


class TestSeed(unittest.TestCase):
    """测试随机种子模块"""

    def test_set_seed_numpy_reproducible(self):
        """测试固定种子后numpy随机数可复现"""
        import torch
        import io
        import sys
        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        arr1 = np.random.rand(10)

        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        arr2 = np.random.rand(10)

        np.testing.assert_array_equal(arr1, arr2)

    def test_set_seed_torch_reproducible(self):
        """测试固定种子后torch随机数可复现"""
        import torch
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        t1 = torch.rand(10)

        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        t2 = torch.rand(10)

        self.assertTrue(torch.allclose(t1, t2))

    def test_set_seed_python_random_reproducible(self):
        """测试固定种子后Python random可复现"""
        import random
        import torch
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        r1 = [random.random() for _ in range(10)]

        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        r2 = [random.random() for _ in range(10)]

        self.assertEqual(r1, r2)

    def test_get_seed_state_and_restore(self):
        """测试获取和恢复随机状态"""
        import torch
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            seed_module.set_seed(42)
        _ = np.random.rand(5)
        state = seed_module.get_seed_state()
        val1 = np.random.rand(5)

        seed_module.set_seed_state(state)
        val2 = np.random.rand(5)

        np.testing.assert_array_equal(val1, val2)


if __name__ == '__main__':
    unittest.main()
