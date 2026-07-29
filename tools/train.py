#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端推荐系统训练脚本

一键完成指定场景的全流程训练，包括：
1. 特征工程Pipeline构建
2. 协同过滤召回模型训练（UserCF、ItemCF、HotRecall）
3. DSSM双塔向量召回模型训练
4. DeepFM精排模型训练（带Early Stopping）
5. 冷启动策略训练
6. 模型保存与离线评估

使用示例:
    # 训练电商场景（默认配置）
    python tools/train.py --scene ecommerce

    # 训练所有场景，指定epoch和batch_size
    python tools/train.py --scene all --epochs 3 --batch_size 128

    # 使用GPU训练，指定输出目录
    python tools/train.py --scene news --device cuda --output_dir my_models/

    # 使用自定义配置文件
    python tools/train.py --config configs/my_config.yaml --scene video
"""

import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from universal_recsys.utils import load_config, get_device, set_seed, get_logger, setup_train_logger
from universal_recsys.features import FeatureBuilder
from universal_recsys.recall import UserCF, ItemCF, HotRecall, DSSM, RecallFactory
from universal_recsys.ranking import DeepFM, RankerTrainer, MultiTaskLoss
from universal_recsys.coldstart import ColdStartManager


logger = get_logger(__name__)

SUPPORTED_SCENES = ['ecommerce', 'news', 'video']


def check_data_exists(scene: str, data_dir: Path) -> bool:
    """检查指定场景的数据文件是否存在

    Args:
        scene: 场景名称
        data_dir: 数据根目录

    Returns:
        bool: 数据是否存在
    """
    scene_dir = data_dir / scene
    users_path = scene_dir / 'users.csv'
    items_path = scene_dir / 'items.csv'
    behaviors_path = scene_dir / 'behaviors.csv'
    return users_path.exists() and items_path.exists() and behaviors_path.exists()


def generate_sim_data(scene: str, project_root: Path) -> None:
    """调用generate_sim_data.py生成模拟数据

    Args:
        scene: 场景名称
        project_root: 项目根目录
    """
    logger.info(f"数据不存在，正在生成{scene}场景模拟数据...")
    gen_script = project_root / 'tools' / 'generate_sim_data.py'
    if not gen_script.exists():
        raise FileNotFoundError(f"数据生成脚本不存在: {gen_script}")

    import subprocess
    cmd = [sys.executable, str(gen_script), '--scene', scene, '--output_dir', str(project_root)]
    logger.info(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"数据生成失败: {result.stderr}")
        raise RuntimeError(f"数据生成失败: {result.stderr}")
    logger.info(f"数据生成完成")


def train_single_scene(
    scene: str,
    config,
    args,
    project_root: Path,
    device: torch.device
) -> dict:
    """训练单个场景的完整pipeline

    Args:
        scene: 场景名称
        config: 配置对象
        args: 命令行参数
        project_root: 项目根目录
        device: 计算设备

    Returns:
        dict: 训练结果和关键指标
    """
    logger.info("=" * 70)
    logger.info(f"开始训练场景: {scene}")
    logger.info("=" * 70)

    # 设置输出目录
    if args.output_dir:
        model_dir = Path(args.output_dir) / scene
    else:
        model_dir = project_root / 'saved_models' / scene
    model_dir.mkdir(parents=True, exist_ok=True)

    data_dir = project_root / 'data'

    # 1. 检查并生成数据
    if not check_data_exists(scene, data_dir):
        generate_sim_data(scene, project_root)

    scene_data_dir = data_dir / scene
    users_path = scene_data_dir / 'users.csv'
    items_path = scene_data_dir / 'items.csv'
    behaviors_path = scene_data_dir / 'behaviors.csv'

    logger.info(f"加载数据: {scene_data_dir}")
    users_df = pd.read_csv(users_path)
    items_df = pd.read_csv(items_path)
    behaviors_df = pd.read_csv(behaviors_path)
    logger.info(f"数据统计: users={len(users_df)}, items={len(items_df)}, behaviors={len(behaviors_df)}")

    # 2. 构建特征工程Pipeline
    logger.info("\n[Step 1/6] 构建特征工程Pipeline...")
    feature_builder = FeatureBuilder(scene=scene, config=config)
    train_dataset, val_dataset, test_dataset = feature_builder.build_features(
        data_dir=scene_data_dir,
        split_type='random',
        return_datasets=True
    )

    dense_dim, sparse_dim = train_dataset.get_feature_dims()
    sparse_feature_sizes_dict = feature_builder.get_sparse_feature_sizes()
    sparse_cols_order = train_dataset.sparse_cols
    sparse_feature_sizes = [sparse_feature_sizes_dict.get(col, 100) for col in sparse_cols_order]

    logger.info(f"特征维度: dense={dense_dim}, sparse={sparse_dim}")
    logger.info(f"稀疏特征: {sparse_cols_order}")
    logger.info(f"稀疏特征词汇表大小: {sparse_feature_sizes}")

    # 保存特征Pipeline
    feature_pipeline_dir = model_dir / 'feature_pipeline'
    feature_builder.save(feature_pipeline_dir)
    logger.info(f"特征Pipeline已保存到: {feature_pipeline_dir}")

    # 获取DataFrame格式数据用于召回模型训练
    train_df, val_df, test_df = feature_builder.build_features(
        data_dir=scene_data_dir,
        split_type='random',
        return_datasets=False
    )

    # 3. 训练协同过滤召回模型
    logger.info("\n[Step 2/6] 训练协同过滤召回模型...")
    recall_configs = {
        'user_cf': {'n_neighbors': 30},
        'item_cf': {'n_similar_items': 50},
        'hot': {'time_window': 72}
    }

    recall_factory = RecallFactory(
        strategies=['user_cf', 'item_cf', 'hot', 'dssm'],
        weights={'user_cf': 0.2, 'item_cf': 0.3, 'hot': 0.1, 'dssm': 0.4},
        top_n_per_strategy=config.recall.recall_topn,
        strategy_configs=recall_configs
    )

    # 先训练传统召回（UserCF、ItemCF、HotRecall）
    logger.info("训练UserCF、ItemCF、HotRecall...")
    for name in ['user_cf', 'item_cf', 'hot']:
        if name in recall_factory.strategies:
            logger.info(f"  训练 {name}...")
            recall_factory.strategies[name].fit(train_df, items_df)

    # 4. 训练DSSM向量召回模型
    logger.info("\n[Step 3/6] 训练DSSM双塔向量召回模型...")
    dssm_config = {
        'embedding_dim': config.recall.channels.vector_recall.embedding_dim,
        'batch_size': args.batch_size if args.batch_size else config.data.batch_size,
        'epochs': min(2, args.epochs if args.epochs else 3),
        'lr': config.training.lr,
        'device': str(device),
    }
    dssm_model = DSSM(config=dssm_config)
    dssm_model.fit(train_df, items_df)
    recall_factory.strategies['dssm'] = dssm_model
    recall_factory.is_fitted = all(s.is_fitted for s in recall_factory.strategies.values())

    # 保存召回模型
    recall_dir = model_dir / 'recall'
    recall_factory.save(recall_dir)
    logger.info(f"召回模型已保存到: {recall_dir}")

    # 5. 训练DeepFM精排模型
    logger.info("\n[Step 4/6] 训练DeepFM精排模型...")

    batch_size = args.batch_size if args.batch_size else config.data.batch_size
    epochs = args.epochs if args.epochs else 3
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
        num_dense=dense_dim,
        sparse_feature_sizes=sparse_feature_sizes if sparse_feature_sizes else [100],
        embedding_dim=config.model.embedding_dim,
        dnn_hidden_units=config.model.hidden_units,
        dropout=config.model.dropout,
        use_bn=config.model.use_bn,
        activation=config.model.activation
    )

    optimizer = torch.optim.AdamW(
        deepfm_model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay
    )
    loss_fn = MultiTaskLoss(weight_click=1.0, weight_add=0.5, weight_purchase=0.3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ranker_trainer = RankerTrainer(
        model=deepfm_model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        scheduler=scheduler,
        grad_clip=config.training.grad_clip
    )

    ranker_dir = model_dir / 'ranker'
    history = ranker_trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        early_stop_patience=min(2, config.training.patience),
        save_dir=ranker_dir,
        model_name='deepfm'
    )

    logger.info(f"精排模型已保存到: {ranker_dir}")

    # 6. 训练冷启动策略
    logger.info("\n[Step 5/6] 训练冷启动策略...")
    coldstart_config = {
        'scenario': scene,
        'traffic_ratio': config.coldstart.user_strategy.exploration_rate,
        'new_user_config': {'scenario': scene},
        'new_item_config': {'scenario': scene},
    }
    coldstart_manager = ColdStartManager(config=coldstart_config)
    coldstart_manager.fit(users_df, items_df, behaviors_df)

    coldstart_dir = model_dir / 'coldstart'
    coldstart_dir.mkdir(parents=True, exist_ok=True)
    coldstart_manager.save(coldstart_dir / 'coldstart_manager.pkl')
    logger.info(f"冷启动模型已保存到: {coldstart_dir}")

    # 收集训练结果
    best_val_auc = ranker_trainer.best_val_auc
    best_epoch = ranker_trainer.best_epoch + 1

    results = {
        'scene': scene,
        'model_dir': str(model_dir),
        'best_val_auc': best_val_auc,
        'best_epoch': best_epoch,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'test_samples': len(test_dataset),
        'history': history
    }

    logger.info("\n[Step 6/6] 训练流程完成！")
    logger.info("=" * 70)
    logger.info(f"场景: {scene}")
    logger.info(f"模型保存路径: {model_dir}")
    logger.info(f"最佳验证集AUC: {best_val_auc:.4f} (Epoch {best_epoch})")
    logger.info(f"训练集样本: {len(train_dataset)}")
    logger.info(f"验证集样本: {len(val_dataset)}")
    logger.info(f"测试集样本: {len(test_dataset)}")
    logger.info("=" * 70)

    return results


def main():
    parser = argparse.ArgumentParser(
        description='端到端推荐系统训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python tools/train.py --scene ecommerce                # 训练电商场景
  python tools/train.py --scene all --epochs 3           # 训练所有场景，3轮
  python tools/train.py --scene news --device cuda       # 使用GPU训练新闻场景
  python tools/train.py -c configs/my.yaml -s video -e 5 # 自定义配置
        """
    )
    parser.add_argument('--config', '-c', type=str, default='configs/default.yaml',
                        help='配置文件路径，默认configs/default.yaml')
    parser.add_argument('--scene', '-s', type=str, default='all',
                        choices=['ecommerce', 'news', 'video', 'all'],
                        help='场景选择：ecommerce/news/video/all，默认all')
    parser.add_argument('--epochs', '-e', type=int, default=None,
                        help='训练轮数，覆盖配置文件设置')
    parser.add_argument('--batch_size', '-b', type=int, default=None,
                        help='批次大小，覆盖配置文件设置')
    parser.add_argument('--device', '-d', type=str, default='auto',
                        choices=['cpu', 'cuda', 'mps', 'auto'],
                        help='计算设备：cpu/cuda/mps/auto，默认auto')
    parser.add_argument('--output_dir', '-o', type=str, default=None,
                        help='模型输出目录，默认saved_models/{scene}/')

    args = parser.parse_args()

    # 设置项目根目录
    project_root = Path(__file__).parent.parent.resolve()
    os.chdir(project_root)

    # 加载配置
    config_path = project_root / args.config
    if not config_path.exists():
        logger.error(f"配置文件不存在: {config_path}")
        sys.exit(1)
    config = load_config(str(config_path))

    # 设置随机种子
    set_seed(config.seed)

    # 设置设备
    if args.device == 'auto':
        device = get_device(verbose=True)
    else:
        device = torch.device(args.device)
    logger.info(f"使用设备: {device}")

    # 设置日志
    setup_train_logger(log_dir=project_root / 'logs')

    # 确定要训练的场景
    if args.scene == 'all':
        scenes_to_train = SUPPORTED_SCENES
    else:
        scenes_to_train = [args.scene]

    logger.info(f"将训练以下场景: {scenes_to_train}")
    logger.info(f"训练轮数: {args.epochs if args.epochs else config.training.epochs}")
    logger.info(f"批次大小: {args.batch_size if args.batch_size else config.data.batch_size}")

    # 训练所有场景
    all_results = {}
    for scene in tqdm(scenes_to_train, desc="训练场景"):
        try:
            results = train_single_scene(scene, config, args, project_root, device)
            all_results[scene] = results
        except Exception as e:
            logger.error(f"场景 {scene} 训练失败: {e}", exc_info=True)
            continue

    # 打印最终汇总
    logger.info("\n" + "=" * 70)
    logger.info("所有场景训练完成！汇总：")
    logger.info("=" * 70)
    for scene, results in all_results.items():
        logger.info(f"  {scene}: 最佳AUC={results['best_val_auc']:.4f}, "
                    f"模型路径={results['model_dir']}")
    logger.info("=" * 70)

    # 训练完成后自动在测试集上评估（第一个场景）
    if all_results:
        first_scene = list(all_results.keys())[0]
        first_model_dir = all_results[first_scene]['model_dir']
        logger.info(f"\n是否在测试集上运行评估？您可以手动执行:")
        logger.info(f"  python tools/evaluate.py --scene {first_scene} --model_dir {first_model_dir}")


if __name__ == '__main__':
    main()
