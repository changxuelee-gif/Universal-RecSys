"""随机种子固定模块

固定所有相关库的随机种子，确保实验结果的可复现性。
涵盖：Python random、NumPy、PyTorch（CPU/CUDA/MPS）、cuDNN等。
在推荐系统中，可复现性至关重要，便于模型迭代和A/B测试结果对比。
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch import backends, cuda


def set_seed(seed: int = 42, deterministic: bool = True, benchmark: bool = False) -> None:
    """固定所有随机种子，保证实验可复现性

    统一设置以下随机数生成器的种子：
    - Python标准库random：影响Python层面的随机操作
    - NumPy随机数：影响数据处理、负采样等NumPy相关操作
    - PyTorch CPU随机数：影响模型参数初始化、Dropout等
    - PyTorch所有CUDA设备的随机数：影响GPU计算
    - PyTorch MPS设备的随机数：影响Apple Silicon GPU计算
    - 设置PYTHONHASHSEED环境变量：影响字典、集合等哈希结构的迭代顺序

    同时配置cuDNN的确定性模式和基准模式。

    原理说明：
    - 深度学习训练包含大量随机性（参数初始化、Dropout、数据shuffle、
      数据增强、CUDA卷积算法选择等），固定种子可以让这些随机操作
      每次运行产生相同结果
    - deterministic=True保证cuDNN使用确定性算法，但可能降低性能
    - benchmark=True让cuDNN自动寻找最优算法，但会引入非确定性
    - 完全可复现需要同时满足：固定种子、单线程、相同硬件/软件环境

    Args:
        seed: 随机种子值，默认为42
        deterministic: 是否启用cuDNN确定性模式，默认为True
                       启用后可保证结果复现，但可能降低性能
        benchmark: 是否启用cuDNN基准模式，默认为False
                   启用后会自动寻找最优算法，但会引入随机性

    Note:
        关于deterministic和benchmark的说明：
        - 追求完全可复现（模型迭代、debug、论文复现）：deterministic=True, benchmark=False
        - 追求性能（不要求严格复现，如线上训练）：deterministic=False, benchmark=True
        - 完全可复现可能会带来10-30%的性能损失

    Examples:
        >>> set_seed(42)
        ============================================================
        随机种子已固定
        ============================================================
          种子值: 42
          cuDNN确定性模式: True
          cuDNN基准模式: False
          PYTHONHASHSEED: 42
        ============================================================
    """
    # 设置Python哈希种子（影响字典、集合等的迭代顺序）
    # 必须在Python启动时设置最有效，但在代码中设置仍有部分作用
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 设置Python random模块种子
    # 影响random.random()、random.choice()、random.shuffle()等
    random.seed(seed)

    # 设置NumPy随机种子
    # 影响np.random.rand()、np.random.choice()等，以及数据处理
    np.random.seed(seed)

    # 设置PyTorch CPU随机种子
    # 影响模型参数初始化、Dropout、数据加载器的shuffle等
    torch.manual_seed(seed)

    # 设置PyTorch所有CUDA设备的随机种子
    if cuda.is_available():
        cuda.manual_seed(seed)
        cuda.manual_seed_all(seed)  # 多GPU时需要设置所有GPU

    # 设置PyTorch MPS设备的随机种子（Apple Silicon）
    if backends.mps.is_available():
        # MPS使用与CPU相同的随机种子，通过torch.manual_seed已设置
        pass

    # 配置cuDNN
    if cuda.is_available():
        if deterministic:
            # 启用确定性模式，保证卷积等操作使用确定性算法
            backends.cudnn.deterministic = True
            # 禁用基准模式，防止自动选择最快的非确定性算法
            backends.cudnn.benchmark = False
        else:
            backends.cudnn.deterministic = False
            backends.cudnn.benchmark = benchmark

    print("=" * 60)
    print("随机种子已固定")
    print("=" * 60)
    print(f"  种子值: {seed}")
    print(f"  cuDNN确定性模式: {deterministic}")
    print(f"  cuDNN基准模式: {benchmark}")
    print(f"  PYTHONHASHSEED: {seed}")
    print("=" * 60)


def get_seed_state() -> dict:
    """获取当前所有随机数生成器的状态

    用于保存随机状态，方便后续恢复。
    典型场景：训练到一半保存checkpoint时同时保存随机状态，
    恢复训练时可以完全从中断处继续。

    Returns:
        包含各随机数生成器状态的字典
    """
    state = {
        'random_state': random.getstate(),
        'numpy_state': np.random.get_state(),
        'torch_state': torch.get_rng_state(),
    }

    if cuda.is_available():
        state['torch_cuda_state'] = cuda.get_rng_state_all()

    return state


def set_seed_state(state: dict) -> None:
    """恢复随机数生成器状态

    从之前保存的状态字典恢复随机状态。

    Args:
        state: get_seed_state()返回的状态字典
    """
    random.setstate(state['random_state'])
    np.random.set_state(state['numpy_state'])
    torch.set_rng_state(state['torch_state'])

    if 'torch_cuda_state' in state and cuda.is_available():
        cuda.set_rng_state_all(state['torch_cuda_state'])


def set_dataloader_seed(worker_id: int) -> None:
    """为DataLoader的worker设置随机种子

    用于PyTorch DataLoader的worker_init_fn参数，
    保证多线程数据加载时每个worker的随机种子不同且可复现。

    Args:
        worker_id: DataLoader自动传入的worker ID

    Examples:
        >>> from torch.utils.data import DataLoader
        >>> loader = DataLoader(
        ...     dataset,
        ...     batch_size=256,
        ...     num_workers=4,
        ...     worker_init_fn=set_dataloader_seed
        ... )
    """
    # 使用numpy随机数生成基于worker_id和当前随机状态的种子
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
