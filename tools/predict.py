#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单用户预测命令行演示脚本

演示单用户推荐效果，展示推荐系统的完整pipeline：
1. 加载训练好的模型
2. 随机选择或指定用户
3. 调用推荐方法获取推荐结果
4. 展示用户历史行为和推荐结果
5. 标注冷启动信息

使用示例:
    # 随机选择电商用户，推荐10个物品
    python tools/predict.py --scene ecommerce

    # 指定用户ID
    python tools/predict.py --scene news --user_id 123

    # 推荐20个物品
    python tools/predict.py --scene video -u 42 -n 20

    # 指定模型目录
    python tools/predict.py --scene ecommerce -m saved_models/ecommerce/
"""

import os
import sys
import argparse
import random
from pathlib import Path

# 添加项目根目录到sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from universal_recsys.utils import load_config, get_device, set_seed, get_logger
from universal_recsys.inference import UniversalRecommender


logger = get_logger(__name__)

SUPPORTED_SCENES = ['ecommerce', 'news', 'video']


def get_item_title_column(scene: str) -> str:
    """获取场景对应的物品标题列名

    Args:
        scene: 场景名称

    Returns:
        str: 标题列名
    """
    title_cols = {
        'ecommerce': 'title',
        'news': 'title',
        'video': 'category'
    }
    return title_cols.get(scene, 'item_id')


def predict_single_user(
    scene: str,
    config,
    model_dir: Path,
    user_id: int,
    top_n: int,
    device: torch.device
) -> None:
    """为单个用户生成推荐并展示结果

    Args:
        scene: 场景名称
        config: 配置对象
        model_dir: 模型目录
        user_id: 用户ID
        top_n: 推荐数量
        device: 计算设备
    """
    logger.info("=" * 70)
    logger.info(f"单用户推荐演示")
    logger.info("=" * 70)
    logger.info(f"场景: {scene}")
    logger.info(f"用户ID: {user_id}")
    logger.info(f"推荐数量: {top_n}")
    logger.info(f"模型目录: {model_dir}")
    logger.info("=" * 70)

    # 加载数据
    data_dir = PROJECT_ROOT / 'data' / scene
    users_df = pd.read_csv(data_dir / 'users.csv')
    items_df = pd.read_csv(data_dir / 'items.csv')
    behaviors_df = pd.read_csv(data_dir / 'behaviors.csv')

    title_col = get_item_title_column(scene)

    # 检查用户是否存在
    is_new_user = user_id not in users_df['user_id'].values
    if is_new_user:
        logger.warning(f"\n⚠️  用户 {user_id} 不在历史用户中，这是一个新用户（冷启动）！")
    else:
        logger.info(f"\n用户信息:")
        user_info = users_df[users_df['user_id'] == user_id].iloc[0]
        for col in users_df.columns:
            if col != 'user_id':
                logger.info(f"  {col}: {user_info[col]}")

    # 展示用户历史行为
    user_behaviors = behaviors_df[behaviors_df['user_id'] == user_id]
    clicked_items = user_behaviors[user_behaviors['click'] == 1]

    logger.info(f"\n用户历史交互（共{len(user_behaviors)}条记录，点击{len(clicked_items)}次）:")
    if len(clicked_items) > 0:
        shown = 0
        for _, row in clicked_items.iterrows():
            if shown >= 10:
                logger.info(f"  ... 还有 {len(clicked_items) - 10} 条历史记录")
                break
            item_id = row['item_id']
            item_info = items_df[items_df['item_id'] == item_id]
            if len(item_info) > 0:
                item_title = item_info.iloc[0].get(title_col, str(item_id))
                logger.info(f"  - [{item_id}] {item_title}")
            else:
                logger.info(f"  - [{item_id}] (物品信息不存在)")
            shown += 1
    else:
        logger.info("  该用户暂无点击历史")

    # 使用UniversalRecommender加载模型并推荐
    logger.info(f"\n加载推荐模型...")
    try:
        config.training.device = str(device)
        recommender = UniversalRecommender(config=config)

        model_dir_str = str(model_dir)
        config.paths.model_dir = str(model_dir.parent)
        recommender.load_models(scene)

        logger.info("生成推荐中...")
        import time
        start_time = time.time()

        result = recommender.recommend(
            user_id=user_id,
            scene=scene,
            top_n=top_n
        )

        latency = (time.time() - start_time) * 1000

        recommendations = result.get('recommendations', [])
        recall_count = result.get('recall_count', 0)
        coldstart_count = result.get('coldstart_count', 0)

        logger.info(f"\n推荐完成！耗时: {latency:.1f}ms")
        logger.info(f"召回候选数: {recall_count}, 冷启动推荐数: {coldstart_count}")
        logger.info("=" * 70)
        logger.info(f"推荐结果 (Top {len(recommendations)}):")
        logger.info("-" * 70)

        if not recommendations:
            logger.warning("没有生成推荐结果！")
            return

        for i, rec in enumerate(recommendations, 1):
            item_id = rec['item_id']
            rank_score = rec['rank_score']
            is_coldstart = rec.get('is_coldstart', False)
            reason = rec.get('reason', '推荐')
            scores = rec.get('scores', {})

            item_info = items_df[items_df['item_id'] == item_id]
            if len(item_info) > 0:
                item_title = str(item_info.iloc[0].get(title_col, str(item_id)))
            else:
                item_title = f"未知物品"

            cs_marker = "🆕" if is_coldstart else "  "
            click_prob = scores.get('click', 0)
            logger.info(
                f"{i:2d}. {cs_marker} [{item_id}] {item_title[:40]:<40} "
                f"得分: {rank_score:.4f} (点击率: {click_prob:.4f})"
            )
            logger.info(f"     原因: {reason}")

        logger.info("-" * 70)
        logger.info("图例: 🆕 = 冷启动推荐")
        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"使用UniversalRecommender推荐失败: {e}", exc_info=True)
        logger.info("\n使用简化模式演示推荐（基于热度和ItemCF）...")
        demo_simple_recommendation(scene, items_df, behaviors_df, user_id, top_n, title_col, is_new_user)


def demo_simple_recommendation(
    scene: str,
    items_df: pd.DataFrame,
    behaviors_df: pd.DataFrame,
    user_id: int,
    top_n: int,
    title_col: str,
    is_new_user: bool
) -> None:
    """简化版推荐演示（当完整pipeline不可用时使用）

    Args:
        scene: 场景名称
        items_df: 物品数据
        behaviors_df: 行为数据
        user_id: 用户ID
        top_n: 推荐数量
        title_col: 标题列名
        is_new_user: 是否新用户
    """
    logger.info("=" * 70)
    logger.info("简化推荐模式演示")
    logger.info("=" * 70)

    # 计算热门物品
    click_counts = behaviors_df[behaviors_df['click'] == 1].groupby('item_id').size()
    item_clicks = click_counts.to_dict()

    items_df_sorted = items_df.copy()
    items_df_sorted['popularity'] = items_df_sorted['item_id'].map(
        lambda x: item_clicks.get(x, 0)
    )
    hot_items = items_df_sorted.sort_values('popularity', ascending=False).head(top_n)

    logger.info(f"\n热门推荐 (Top {top_n}):")
    logger.info("-" * 70)

    for i, (_, item) in enumerate(hot_items.iterrows(), 1):
        item_id = item['item_id']
        item_title = str(item.get(title_col, str(item_id)))
        popularity = item.get('popularity', 0)
        cs_marker = "🆕" if is_new_user else "  "
        logger.info(
            f"{i:2d}. {cs_marker} [{item_id}] {item_title[:40]:<40} "
            f"热度: {popularity}"
        )
        if is_new_user:
            logger.info(f"     原因: 新用户热门推荐")

    logger.info("-" * 70)
    if is_new_user:
        logger.info("🆕 = 新用户冷启动热门推荐")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='单用户预测命令行演示脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python tools/predict.py --scene ecommerce              # 随机电商用户
  python tools/predict.py -s news -u 123                 # 指定新闻用户
  python tools/predict.py -s video -u 42 -n 20           # 视频用户推荐20个
        """
    )
    parser.add_argument('--config', '-c', type=str, default='configs/default.yaml',
                        help='配置文件路径，默认configs/default.yaml')
    parser.add_argument('--scene', '-s', type=str, required=True,
                        choices=['ecommerce', 'news', 'video'],
                        help='场景选择：ecommerce/news/video')
    parser.add_argument('--user_id', '-u', type=int, default=None,
                        help='用户ID，默认随机选择一个测试用户')
    parser.add_argument('--top_n', '-n', type=int, default=10,
                        help='推荐数量，默认10')
    parser.add_argument('--model_dir', '-m', type=str, default=None,
                        help='模型目录，默认saved_models/{scene}/')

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

    data_dir = project_root / 'data' / scene
    behaviors_path = data_dir / 'behaviors.csv'

    if not behaviors_path.exists():
        logger.error(f"行为数据不存在: {behaviors_path}")
        logger.error(f"请先生成数据: python tools/generate_sim_data.py --scene {scene}")
        sys.exit(1)

    # 选择用户ID
    behaviors_df = pd.read_csv(behaviors_path)
    if args.user_id is not None:
        user_id = args.user_id
    else:
        test_behaviors = behaviors_df[behaviors_df['split'] == 'test']
        if len(test_behaviors) > 0:
            user_id = random.choice(test_behaviors['user_id'].unique())
            logger.info(f"随机选择测试用户: {user_id}")
        else:
            user_id = random.choice(behaviors_df['user_id'].unique())
            logger.info(f"随机选择用户: {user_id}")

    try:
        predict_single_user(scene, config, model_dir, user_id, args.top_n, device)
    except FileNotFoundError as e:
        logger.error(f"模型文件不存在: {e}")
        logger.error(f"请先训练模型: python tools/train.py --scene {scene}")

        items_df = pd.read_csv(data_dir / 'items.csv')
        users_df = pd.read_csv(data_dir / 'users.csv')
        title_col = get_item_title_column(scene)
        is_new_user = user_id not in users_df['user_id'].values
        demo_simple_recommendation(scene, items_df, behaviors_df, user_id, args.top_n, title_col, is_new_user)
    except Exception as e:
        logger.error(f"预测失败: {e}", exc_info=True)


if __name__ == '__main__':
    main()
