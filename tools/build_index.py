#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DSSM向量索引构建脚本

为DSSM模型预计算所有物品向量，用于快速检索。
支持两种索引方式：
1. numpy线性扫描（默认，无需额外依赖）
2. FAISS索引（需安装faiss-cpu/faiss-gpu，适合大规模场景）

功能：
1. 加载DSSM模型和物品数据
2. 批量计算所有物品的embedding向量
3. 保存物品向量和索引
4. 支持FAISS或numpy索引

使用示例:
    # 构建电商场景向量索引（numpy模式）
    python tools/build_index.py --scene ecommerce

    # 使用FAISS构建索引
    python tools/build_index.py --scene news --use_faiss

    # 指定模型目录
    python tools/build_index.py --scene video -m saved_models/video/

    # 注意：需要先训练好DSSM模型
"""

import os
import sys
import argparse
import pickle
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from universal_recsys.utils import load_config, get_device, set_seed, get_logger


logger = get_logger(__name__)

SUPPORTED_SCENES = ['ecommerce', 'news', 'video']


def build_numpy_index(
    item_embeddings: np.ndarray,
    item_ids: list,
    index_path: Path
) -> None:
    """构建numpy线性扫描索引

    Args:
        item_embeddings: 物品向量矩阵，形状(n_items, dim)
        item_ids: 物品ID列表
        index_path: 索引保存路径
    """
    logger.info("构建numpy线性扫描索引...")

    # 归一化向量（用于余弦相似度）
    norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normalized_embeddings = item_embeddings / norms

    index_data = {
        'type': 'numpy',
        'embeddings': normalized_embeddings.astype(np.float32),
        'item_ids': item_ids,
        'n_items': len(item_ids),
        'embedding_dim': item_embeddings.shape[1]
    }

    with open(index_path, 'wb') as f:
        pickle.dump(index_data, f)

    logger.info(f"Numpy索引已保存到: {index_path}")
    logger.info(f"  物品数量: {len(item_ids)}")
    logger.info(f"  向量维度: {item_embeddings.shape[1]}")


def build_faiss_index(
    item_embeddings: np.ndarray,
    item_ids: list,
    index_path: Path,
    index_type: str = 'flat'
) -> bool:
    """构建FAISS索引

    Args:
        item_embeddings: 物品向量矩阵
        item_ids: 物品ID列表
        index_path: 索引保存路径
        index_type: 索引类型：'flat', 'ivf', 'hnsw'

    Returns:
        bool: 是否成功构建FAISS索引
    """
    try:
        import faiss
    except ImportError:
        logger.warning("FAISS未安装，请先安装: pip install faiss-cpu")
        return False

    logger.info(f"构建FAISS索引 (类型: {index_type})...")

    dim = item_embeddings.shape[1]
    n_items = len(item_ids)

    # 归一化向量
    norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normalized_embeddings = item_embeddings / norms
    normalized_embeddings = normalized_embeddings.astype(np.float32)

    # 根据数据量选择索引类型
    if index_type == 'flat' or n_items < 10000:
        index = faiss.IndexFlatIP(dim)
    elif index_type == 'ivf':
        nlist = min(int(np.sqrt(n_items)), 100)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(normalized_embeddings)
        index.nprobe = min(10, nlist)
    elif index_type == 'hnsw':
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
    else:
        logger.warning(f"未知索引类型 {index_type}，使用flat索引")
        index = faiss.IndexFlatIP(dim)

    index.add(normalized_embeddings)

    faiss.write_index(index, str(index_path / 'faiss_index.bin'))

    meta_path = index_path / 'faiss_meta.pkl'
    meta_data = {
        'type': 'faiss',
        'faiss_type': index_type,
        'item_ids': item_ids,
        'n_items': n_items,
        'embedding_dim': dim
    }
    with open(meta_path, 'wb') as f:
        pickle.dump(meta_data, f)

    logger.info(f"FAISS索引已保存到: {index_path}")
    logger.info(f"  物品数量: {n_items}")
    logger.info(f"  向量维度: {dim}")
    logger.info(f"  索引类型: {index_type}")

    return True


def build_index_for_scene(
    scene: str,
    config,
    model_dir: Path,
    use_faiss: bool,
    device: torch.device
) -> None:
    """为单个场景构建向量索引

    Args:
        scene: 场景名称
        config: 配置对象
        model_dir: 模型目录
        use_faiss: 是否使用FAISS
        device: 计算设备
    """
    logger.info("=" * 70)
    logger.info(f"构建DSSM向量索引 - 场景: {scene}")
    logger.info("=" * 70)

    # 检查模型文件
    dssm_model_path = model_dir / 'recall' / 'dssm.pkl'
    if not dssm_model_path.exists():
        raise FileNotFoundError(
            f"DSSM模型不存在: {dssm_model_path}\n"
            f"请先训练模型: python tools/train.py --scene {scene}"
        )

    # 加载物品数据
    data_dir = PROJECT_ROOT / 'data' / scene
    items_path = data_dir / 'items.csv'
    if not items_path.exists():
        raise FileNotFoundError(f"物品数据不存在: {items_path}")

    items_df = pd.read_csv(items_path)
    logger.info(f"物品数量: {len(items_df)}")

    # 加载DSSM模型
    logger.info("加载DSSM模型...")
    sys.path.insert(0, str(PROJECT_ROOT))
    from universal_recsys.recall import DSSM
    dssm = DSSM()
    dssm.load(dssm_model_path)
    dssm.device = device
    dssm.user_tower = dssm.user_tower.to(device)
    dssm.item_tower = dssm.item_tower.to(device)
    dssm.item_tower.eval()

    n_items = dssm.n_items
    embedding_dim = dssm.embedding_dim
    logger.info(f"DSSM模型加载成功: n_items={n_items}, embedding_dim={embedding_dim}")

    # 如果已有预计算的向量，直接使用
    if dssm.item_embeddings is not None and dssm.item_embeddings.shape[0] == n_items:
        logger.info("使用DSSM模型中已预计算的物品向量")
        item_embeddings = dssm.item_embeddings
    else:
        # 重新计算物品向量
        logger.info("重新计算所有物品向量...")
        item_embeddings = np.zeros((n_items, embedding_dim), dtype=np.float32)
        batch_size = config.data.batch_size

        with torch.no_grad():
            for start in tqdm(range(0, n_items, batch_size), desc="计算物品向量"):
                end = min(start + batch_size, n_items)
                batch_indices = torch.LongTensor(np.arange(start, end)).to(device)
                batch_emb = dssm.item_tower(batch_indices)
                item_embeddings[start:end] = batch_emb.cpu().numpy()

    # 获取物品ID映射
    item_ids = [dssm.reverse_item_map.get(i, i) for i in range(n_items)]

    # 创建索引输出目录
    index_dir = model_dir / 'dssm_index'
    index_dir.mkdir(parents=True, exist_ok=True)

    # 保存原始向量
    vectors_path = index_dir / 'item_embeddings.npy'
    np.save(vectors_path, item_embeddings.astype(np.float32))
    logger.info(f"原始向量已保存: {vectors_path}")

    # 保存ID映射
    id_map_path = index_dir / 'item_ids.pkl'
    with open(id_map_path, 'wb') as f:
        pickle.dump(item_ids, f)
    logger.info(f"物品ID映射已保存: {id_map_path}")

    # 构建索引
    if use_faiss:
        faiss_success = build_faiss_index(item_embeddings, item_ids, index_dir)
        if not faiss_success:
            logger.info("FAISS构建失败，回退到numpy索引")
            numpy_index_path = index_dir / 'numpy_index.pkl'
            build_numpy_index(item_embeddings, item_ids, numpy_index_path)
    else:
        numpy_index_path = index_dir / 'numpy_index.pkl'
        build_numpy_index(item_embeddings, item_ids, numpy_index_path)

    logger.info("=" * 70)
    logger.info("索引构建完成！")
    logger.info(f"索引保存路径: {index_dir}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='DSSM向量索引构建脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python tools/build_index.py --scene ecommerce          # 电商场景numpy索引
  python tools/build_index.py -s news --use_faiss        # 新闻场景FAISS索引
  python tools/build_index.py -s video -m saved_models/  # 指定模型目录
        """
    )
    parser.add_argument('--config', '-c', type=str, default='configs/default.yaml',
                        help='配置文件路径，默认configs/default.yaml')
    parser.add_argument('--scene', '-s', type=str, required=True,
                        choices=['ecommerce', 'news', 'video'],
                        help='场景选择：ecommerce/news/video')
    parser.add_argument('--model_dir', '-m', type=str, default=None,
                        help='模型目录，默认saved_models/{scene}/')
    parser.add_argument('--use_faiss', action='store_true', default=False,
                        help='是否使用FAISS构建索引（需安装faiss-cpu），默认使用numpy')

    args = parser.parse_args()

    project_root = Path(__file__).parent.parent.resolve()
    os.chdir(project_root)

    config_path = project_root / args.config
    if not config_path.exists():
        logger.error(f"配置文件不存在: {config_path}")
        sys.exit(1)
    config = load_config(str(config_path))

    set_seed(config.seed)
    device = get_device(verbose=True)

    scene = args.scene

    if args.model_dir:
        model_dir = Path(args.model_dir)
    else:
        model_dir = project_root / 'saved_models' / scene

    if not model_dir.exists():
        logger.error(f"模型目录不存在: {model_dir}")
        logger.error(f"请先训练模型: python tools/train.py --scene {scene}")
        sys.exit(1)

    try:
        build_index_for_scene(scene, config, model_dir, args.use_faiss, device)
    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"索引构建失败: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
