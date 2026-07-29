"""universal_recsys.utils 工具模块

提供项目通用的工具函数和类，包括：
- config: 配置加载与管理，支持多场景（电商/新闻/视频）配置
- device: 计算设备检测（支持CUDA/MPS/CPU）
- logger: 统一日志设置，支持训练/服务日志分离
- seed: 随机种子固定，保证实验可复现性
"""

from .config import Config, load_config, load_default_config, load_yaml, get_default_config_path
from .logger import setup_logger, get_logger, LoggerWriter, setup_train_logger, setup_service_logger

try:
    from .device import get_device, get_device_from_config, get_device_count, print_gpu_memory_info
    _torch_available = True
except ImportError:
    _torch_available = False
    get_device = None
    get_device_from_config = None
    get_device_count = None
    print_gpu_memory_info = None

try:
    from .seed import set_seed, get_seed_state, set_seed_state, set_dataloader_seed
    if not _torch_available:
        set_seed = None
        get_seed_state = None
        set_seed_state = None
        set_dataloader_seed = None
except ImportError:
    set_seed = None
    get_seed_state = None
    set_seed_state = None
    set_dataloader_seed = None

__all__ = [
    # config
    'Config',
    'load_config',
    'load_default_config',
    'load_yaml',
    'get_default_config_path',
    # logger
    'setup_logger',
    'get_logger',
    'LoggerWriter',
    'setup_train_logger',
    'setup_service_logger',
    # device (require torch)
    'get_device',
    'get_device_from_config',
    'get_device_count',
    'print_gpu_memory_info',
    # seed (require torch)
    'set_seed',
    'get_seed_state',
    'set_seed_state',
    'set_dataloader_seed',
]
