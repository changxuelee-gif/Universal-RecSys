"""设备检测模块

自动检测CUDA是否可用，返回合适的torch.device对象。
支持打印详细的设备信息，方便调试和确认运行环境。
同时支持Apple Silicon的MPS（Metal Performance Shaders）设备检测。
"""

from __future__ import annotations

import torch
from torch import backends, cuda


def get_device(use_cuda: bool = True, use_mps: bool = True, verbose: bool = True) -> torch.device:
    """获取可用的计算设备

    自动检测CUDA和MPS是否可用，优先级为：CUDA > MPS > CPU。
    - CUDA: NVIDIA GPU，性能最佳，推荐训练大规模推荐模型
    - MPS: Apple Silicon GPU（M1/M2/M3系列），适合Mac本地开发和小规模训练
    - CPU: 通用计算设备，兼容性最好但速度较慢

    Args:
        use_cuda: 是否尝试使用CUDA，默认为True
        use_mps: 是否尝试使用MPS（Apple Silicon），默认为True
        verbose: 是否打印设备信息，默认为True

    Returns:
        torch.device对象，表示计算设备（'cuda:0' 或 'mps' 或 'cpu'）

    Examples:
        >>> device = get_device()
        使用设备: cuda:0 (NVIDIA GeForce RTX 3090)
        >>> device
        device(type='cuda', index=0)

        >>> device = get_device(use_cuda=False)
        使用设备: mps (Apple Metal)
    """
    # 判断CUDA是否可用
    cuda_available = cuda.is_available() and use_cuda
    # 判断MPS是否可用（Apple Silicon）
    mps_available = backends.mps.is_available() and use_mps and not cuda_available

    if cuda_available:
        device = torch.device('cuda:0')
        if verbose:
            gpu_name = cuda.get_device_name(0)
            gpu_count = cuda.device_count()
            cuda_version = torch.version.cuda
            cudnn_version = backends.cudnn.version() if backends.cudnn.is_available() else '不可用'

            print("=" * 60)
            print("计算设备信息")
            print("=" * 60)
            print(f"  设备类型: GPU (CUDA)")
            print(f"  设备名称: {gpu_name}")
            print(f"  CUDA设备数量: {gpu_count}")
            print(f"  CUDA版本: {cuda_version}")
            print(f"  cuDNN版本: {cudnn_version}")
            print(f"  当前设备: cuda:0")
            print("=" * 60)
    elif mps_available:
        device = torch.device('mps')
        if verbose:
            print("=" * 60)
            print("计算设备信息")
            print("=" * 60)
            print(f"  设备类型: GPU (MPS - Apple Metal)")
            print(f"  设备: Apple Silicon GPU")
            print(f"  注意: MPS适合开发调试，大规模训练建议使用CUDA")
            print("=" * 60)
    else:
        device = torch.device('cpu')
        if verbose:
            print("=" * 60)
            print("计算设备信息")
            print("=" * 60)
            print(f"  设备类型: CPU")
            if use_cuda and not cuda.is_available():
                print(f"  注意: CUDA不可用")
            if use_mps and not backends.mps.is_available():
                print(f"  注意: MPS不可用（非Apple Silicon设备或macOS版本过低）")
            print(f"  已自动切换到CPU，大规模训练建议使用GPU")
            print("=" * 60)

    return device


def get_device_from_config(device_str: str = "auto", verbose: bool = True) -> torch.device:
    """根据配置字符串获取设备

    支持配置文件中的设备配置项直接指定设备：
    - "auto": 自动检测最优设备
    - "cpu": 强制使用CPU
    - "cuda"/"cuda:0"/"cuda:1": 指定使用某块CUDA GPU
    - "mps": 强制使用MPS（Apple Silicon）

    Args:
        device_str: 设备配置字符串，默认为"auto"
        verbose: 是否打印设备信息，默认为True

    Returns:
        torch.device对象

    Raises:
        ValueError: 指定的设备不可用时抛出
    """
    if device_str == "auto":
        return get_device(verbose=verbose)
    elif device_str == "cpu":
        device = torch.device('cpu')
        if verbose:
            print("=" * 60)
            print("计算设备信息")
            print("=" * 60)
            print(f"  设备类型: CPU (手动指定)")
            print("=" * 60)
        return device
    elif device_str == "mps":
        if backends.mps.is_available():
            device = torch.device('mps')
            if verbose:
                print("=" * 60)
                print("计算设备信息")
                print("=" * 60)
                print(f"  设备类型: GPU (MPS - 手动指定)")
                print("=" * 60)
            return device
        else:
            raise ValueError("MPS不可用，请确认是Apple Silicon设备且macOS>=12.3")
    elif device_str.startswith("cuda"):
        if cuda.is_available():
            device = torch.device(device_str)
            if verbose:
                device_idx = int(device_str.split(':')[1]) if ':' in device_str else 0
                if device_idx < cuda.device_count():
                    gpu_name = cuda.get_device_name(device_idx)
                    print("=" * 60)
                    print("计算设备信息")
                    print("=" * 60)
                    print(f"  设备类型: GPU (CUDA - 手动指定)")
                    print(f"  设备名称: {gpu_name}")
                    print(f"  当前设备: {device_str}")
                    print("=" * 60)
                else:
                    raise ValueError(f"CUDA设备{device_idx}不存在，共有{cuda.device_count()}个GPU")
            return device
        else:
            raise ValueError("CUDA不可用，请确认安装了正确版本的PyTorch和CUDA驱动")
    else:
        raise ValueError(f"未知设备配置: {device_str}，可选: auto/cpu/cuda/cuda:0/mps")


def get_device_count() -> int:
    """获取可用的CUDA设备数量

    Returns:
        CUDA设备数量，如果CUDA不可用则返回0
    """
    return cuda.device_count() if cuda.is_available() else 0


def print_gpu_memory_info(device_id: int = 0) -> None:
    """打印指定GPU的显存信息

    用于调试和监控显存使用情况，推荐模型训练前后调用以确认显存泄漏。

    Args:
        device_id: GPU设备ID，默认为0
    """
    if not cuda.is_available():
        print("CUDA不可用，无法查询显存信息")
        return

    if device_id >= cuda.device_count():
        print(f"设备ID {device_id} 不存在，共有 {cuda.device_count()} 个GPU")
        return

    # 设置当前设备
    cuda.set_device(device_id)

    # 获取显存信息（单位：GB）
    total_mem = cuda.get_device_properties(device_id).total_mem / (1024 ** 3)
    allocated_mem = cuda.memory_allocated(device_id) / (1024 ** 3)
    reserved_mem = cuda.memory_reserved(device_id) / (1024 ** 3)
    free_mem = total_mem - reserved_mem

    print("-" * 60)
    print(f"GPU {device_id} 显存信息: {cuda.get_device_name(device_id)}")
    print("-" * 60)
    print(f"  总显存: {total_mem:.2f} GB")
    print(f"  已分配: {allocated_mem:.2f} GB")
    print(f"  已预留: {reserved_mem:.2f} GB")
    print(f"  可用: {free_mem:.2f} GB")
    print(f"  显存利用率: {(allocated_mem/total_mem*100):.1f}%")
    print("-" * 60)
