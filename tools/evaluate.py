#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离线评估脚本

加载训练好的模型，在测试集上运行完整评估，生成评估报告和可视化图表。

功能：
1. 加载配置、特征pipeline和训练好的模型
2. 加载测试集数据
3. 使用Evaluator计算所有指标（通用排序指标+场景专属指标）
4. 生成Markdown评估报告（ReportGenerator）
5. 生成JSON指标文件
6. 生成可视化图表（Visualizer）：训练曲线、ROC曲线等
7. 打印评估结果关键指标

使用示例:
    # 评估电商场景（默认模型路径）
    python tools/evaluate.py --scene ecommerce

    # 指定模型目录和输出目录
    python tools/evaluate.py --scene news --model_dir saved_models/news/ --output_dir eval_results/

    # 指定TopK评估
    python tools/evaluate.py --scene video -k 5 -k 10 -k 20 -k 50
"""

import os
import sys
import argparse
import json
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from universal_recsys.utils import load_config, get_device, set_seed, get_logger
from universal_recsys.features import FeatureBuilder, FeatureDataset
from universal_recsys.ranking import DeepFM, RankerPredictor
from universal_recsys.evaluation import Evaluator, ReportGenerator, Visualizer


logger = get_logger(__name__)

SUPPORTED_SCENES = ['ecommerce', 'news', 'video']


def evaluate_scene(
    scene: str,
    config,
    model_dir: Path,
    output_dir: Path,
    top_k_list: list,
    device: torch.device
) -> dict:
    """评估单个场景

    Args:
        scene: 场景名称
        config: 配置对象
        model_dir: 模型目录
        output_dir: 输出目录
        top_k_list: TopK的K值列表
        device: 计算设备

    Returns:
        dict: 评估指标结果
    """
    logger.info("=" * 70)
    logger.info(f"开始评估场景: {scene}")
    logger.info(f"模型目录: {model_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 70)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载数据并构建特征（重新fit确保兼容性）
    logger.info("\n[Step 1/5] 加载特征Pipeline和数据...")
    data_dir = PROJECT_ROOT / 'data' / scene

    feature_builder = FeatureBuilder(scene=scene, config=config)
    train_dataset, val_dataset, test_dataset = feature_builder.build_features(
        data_dir=data_dir,
        split_type='random',
        return_datasets=True
    )

    dense_dim, sparse_dim = test_dataset.get_feature_dims()
    sparse_cols_order = test_dataset.sparse_cols
    sparse_feature_sizes_dict = feature_builder.get_sparse_feature_sizes()
    sparse_feature_sizes = [sparse_feature_sizes_dict.get(col, 100) for col in sparse_cols_order]

    logger.info(f"特征维度: dense={dense_dim}, sparse={sparse_dim}")

    # 同时获取DataFrame格式用于user_id/item_id，并加载items元数据
    train_df, val_df, test_df = feature_builder.build_features(
        data_dir=data_dir,
        split_type='random',
        return_datasets=False
    )
    items_df = pd.read_csv(data_dir / 'items.csv')
    users_df = pd.read_csv(data_dir / 'users.csv')
    logger.info(f"测试集样本数: {len(test_df)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=0
    )

    # 2. 加载精排模型
    logger.info("\n[Step 2/5] 加载精排模型...")
    ranker_path = model_dir / 'ranker' / 'deepfm_best.pth'
    if not ranker_path.exists():
        raise FileNotFoundError(f"精排模型不存在: {ranker_path}")

    deepfm_model = DeepFM(
        num_dense=dense_dim,
        sparse_feature_sizes=sparse_feature_sizes if sparse_feature_sizes else [100],
        embedding_dim=config.model.embedding_dim,
        dnn_hidden_units=config.model.hidden_units,
        dropout=config.model.dropout,
        use_bn=config.model.use_bn,
        activation=config.model.activation
    )

    ranker_predictor = RankerPredictor.from_checkpoint(
        checkpoint_path=str(ranker_path),
        model=deepfm_model,
        device=device
    )
    logger.info("精排模型加载成功")

    # 3. 在测试集上预测并计算指标
    logger.info("\n[Step 3/5] 在测试集上运行评估...")

    all_user_ids = []
    all_item_ids = []
    all_predictions = []
    all_labels = []

    logger.info("开始批量预测...")
    sample_idx = 0
    for batch in tqdm(test_loader, desc="预测中"):
        dense = batch['dense'].numpy()
        sparse = batch['sparse'].numpy()
        labels = batch['label'].numpy()
        batch_size = len(labels)

        probs = ranker_predictor.predict(dense, sparse, return_numpy=True)
        click_probs = probs['click']

        batch_user_ids = test_df['user_id'].values[sample_idx:sample_idx + batch_size]
        batch_item_ids = test_df['item_id'].values[sample_idx:sample_idx + batch_size]

        all_user_ids.extend(batch_user_ids)
        all_item_ids.extend(batch_item_ids)
        all_predictions.extend(click_probs)
        all_labels.extend(labels)

        sample_idx += batch_size

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_labels_dict = {'click': all_labels}

    logger.info(f"预测完成，共{len(all_predictions)}个样本")
    logger.info(f"  标签分布: 正样本={all_labels.sum():.0f}, 负样本={len(all_labels)-all_labels.sum():.0f}")
    logger.info(f"  预测概率: min={all_predictions.min():.4f}, max={all_predictions.max():.4f}, mean={all_predictions.mean():.4f}")

    logger.info("计算评估指标...")
    evaluator = Evaluator(scene=scene, k_list=top_k_list)

    evaluator.update_batch(
        user_ids=all_user_ids,
        item_ids=all_item_ids,
        predictions=all_predictions,
        labels=all_labels_dict,
        items_df=items_df
    )

    metrics = evaluator.compute()

    # 4. 生成报告和可视化
    logger.info("\n[Step 4/5] 生成评估报告和可视化...")

    report_generator = ReportGenerator()
    visualizer = Visualizer()

    model_info = {
        'name': 'DeepFM + Multi-Recall',
        'scene': scene,
        'scene_name': '电商推荐' if scene == 'ecommerce' else ('新闻推荐' if scene == 'news' else '短视频推荐'),
        'eval_samples': len(test_dataset),
        'dense_features': dense_dim,
        'sparse_features': sparse_dim,
    }

    md_report = report_generator.generate_markdown(
        metrics_dict=metrics,
        model_info=model_info,
        scene=scene,
        title=f"{model_info['scene_name']}推荐系统评估报告"
    )

    md_path = output_dir / f'{scene}_eval_report.md'
    report_generator.save_markdown(md_report, str(md_path))
    logger.info(f"Markdown报告已保存: {md_path}")

    json_path = output_dir / f'{scene}_metrics.json'
    report_generator.generate_json(metrics, save_path=str(json_path))
    logger.info(f"JSON指标已保存: {json_path}")

    try:
        y_true = all_labels
        y_score = all_predictions

        roc_path = output_dir / 'roc_curve.png'
        visualizer.plot_roc_curve(y_true, y_score, save_path=str(roc_path),
                                   title=f'{scene}场景ROC曲线')
        logger.info(f"ROC曲线已保存: {roc_path}")
    except Exception as e:
        logger.warning(f"绘制ROC曲线失败: {e}")

    try:
        indicator_path = output_dir / 'model_comparison.png'
        visualizer.plot_metric_comparison(
            metrics_dict={scene: metrics},
            save_path=str(indicator_path)
        )
        logger.info(f"指标对比图已保存: {indicator_path}")
    except Exception as e:
        logger.warning(f"绘制指标对比图失败: {e}")

    logger.info("\n" + "=" * 70)
    logger.info("评估完成！关键指标：")
    logger.info("=" * 70)

    logger.info(f"  AUC: {metrics.get('auc', 0):.4f}")
    logger.info(f"  LogLoss: {metrics.get('logloss', 0):.4f}")
    logger.info(f"  MRR: {metrics.get('mrr', 0):.4f}")

    for k in top_k_list:
        ndcg_key = f'ndcg@{k}'
        hr_key = f'precision@{k}'
        ndcg_val = metrics.get(ndcg_key, 0)
        hr_val = metrics.get(hr_key, 0)
        logger.info(f"  NDCG@{k}: {ndcg_val:.4f}, Precision@{k}: {hr_val:.4f}")

    logger.info("=" * 70)
    logger.info(f"所有结果已保存到: {output_dir}")
    logger.info("=" * 70)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description='离线评估脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python tools/evaluate.py --scene ecommerce              # 评估电商场景
  python tools/evaluate.py -s news -m saved_models/news/  # 指定模型目录
  python tools/evaluate.py -s video -k 5 -k 10 -k 20     # 指定TopK
        """
    )
    parser.add_argument('--config', '-c', type=str, default='configs/default.yaml',
                        help='配置文件路径，默认configs/default.yaml')
    parser.add_argument('--scene', '-s', type=str, required=True,
                        choices=['ecommerce', 'news', 'video'],
                        help='场景选择：ecommerce/news/video')
    parser.add_argument('--model_dir', '-m', type=str, default=None,
                        help='模型目录，默认saved_models/{scene}/')
    parser.add_argument('--output_dir', '-o', type=str, default=None,
                        help='评估结果输出目录，默认evaluation_output/{scene}/')
    parser.add_argument('--top_k', '-k', type=int, action='append', default=None,
                        help='TopK评估的K值，可指定多个，默认[5,10,20]')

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
        logger.error(f"请先运行训练脚本: python tools/train.py --scene {scene}")
        sys.exit(1)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = project_root / 'evaluation_output' / scene

    top_k_list = args.top_k if args.top_k else [5, 10, 20]

    try:
        metrics = evaluate_scene(scene, config, model_dir, output_dir, top_k_list, device)
    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"评估失败: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
