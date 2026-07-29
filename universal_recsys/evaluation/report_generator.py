"""评估报表生成器模块

提供结构化的评估报告生成功能，支持：
1. Markdown格式报告：适合查看、存档、插入文档
2. JSON格式报告：适合程序解析、数据对接

Markdown报告包含：
- 评估概览（场景、时间、模型版本等）
- 通用排序指标表格
- 场景专属业务指标表格
- 训练曲线摘要（可选）
- 指标分析说明
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..utils.logger import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """评估报表生成器

    将Evaluator计算出的指标字典转换为结构化的报告文档，
    支持Markdown和JSON两种输出格式，支持保存到文件。

    典型用法：
        >>> generator = ReportGenerator()
        >>> metrics = evaluator.compute()
        >>> # 生成Markdown报告
        >>> md_report = generator.generate_markdown(metrics, model_info=model_info)
        >>> # 保存到文件
        >>> generator.save_markdown(md_report, "eval_report.md")
        >>> # 生成JSON并保存
        >>> json_path = generator.generate_json(metrics, save_path="metrics.json")
    """

    SCENE_NAMES = {
        "ecommerce": "电商",
        "news": "资讯",
        "video": "短视频"
    }

    RANKING_METRICS = [
        "precision@5", "precision@10", "precision@20",
        "recall@5", "recall@10", "recall@20",
        "f1@5", "f1@10", "f1@20",
        "ndcg@5", "ndcg@10", "ndcg@20",
        "map@5", "map@10", "map@20",
        "mrr", "auc", "logloss"
    ]

    SCENE_METRICS = {
        "ecommerce": [
            "ctr", "add_to_cart_rate", "cvr", "ctcvr",
            "gmv.predicted_gmv", "gmv.actual_gmv", "avg_order_value"
        ],
        "news": [
            "ctr", "read_completion_rate", "avg_stay_duration",
            "like_rate", "collect_rate", "share_rate"
        ],
        "video": [
            "ctr", "play_rate", "complete_play_rate",
            "avg_play_duration", "like_rate", "comment_rate", "share_rate"
        ]
    }

    METRIC_DESCRIPTIONS = {
        "precision": "准确率 - 推荐列表中相关物品的比例",
        "recall": "召回率 - 相关物品被推荐出来的比例",
        "f1": "F1分数 - Precision和Recall的调和平均",
        "ndcg": "NDCG - 考虑位置权重的排序质量指标",
        "map": "MAP - 平均准确率均值，整体排序质量",
        "mrr": "MRR - 第一个相关结果的平均倒数排名",
        "auc": "AUC - ROC曲线下面积，二分类排序能力",
        "logloss": "LogLoss - 对数损失，概率预测校准度",
        "ctr": "点击率 - 点击数/曝光数",
        "add_to_cart_rate": "加购率 - 加购数/点击数",
        "cvr": "点击转化率 - 购买数/点击数",
        "ctcvr": "曝光转化率 - 购买数/曝光数",
        "gmv": "GMV - 商品交易总额",
        "avg_order_value": "客单价 - GMV/购买用户数",
        "read_completion_rate": "阅读完成率 - 完读数/点击数",
        "avg_stay_duration": "平均停留时长（秒）",
        "like_rate": "点赞率",
        "collect_rate": "收藏率",
        "share_rate": "转发/分享率",
        "play_rate": "播放率 - 播放数/点击数",
        "complete_play_rate": "完播率 - 完播数/播放数",
        "avg_play_duration": "平均播放时长（秒）",
        "comment_rate": "评论率"
    }

    def __init__(self) -> None:
        """初始化报表生成器"""
        logger.debug("报表生成器初始化完成")

    def generate_markdown(
        self,
        metrics_dict: Dict[str, Any],
        model_info: Optional[Dict[str, Any]] = None,
        train_history: Optional[Dict[str, List[float]]] = None,
        scene: str = "ecommerce",
        title: str = "推荐系统评估报告"
    ) -> str:
        """生成Markdown格式评估报告

        Args:
            metrics_dict: 指标结果字典（Evaluator.compute()的输出）
            model_info: 模型信息字典，可包含：
                - name: 模型名称
                - version: 模型版本
                - scene: 场景
                - train_samples: 训练样本数
                - eval_samples: 评估样本数
                - features: 使用的特征列表
            train_history: 训练历史字典，key为指标名（如'loss', 'auc'），
                           value为每轮epoch的指标值列表
            scene: 场景类型
            title: 报告标题

        Returns:
            str: Markdown格式的报告字符串
        """
        sections = []

        sections.append(self._generate_header(title, model_info, scene))

        sections.append(self._generate_ranking_metrics_table(metrics_dict))

        sections.append(self._generate_scene_metrics_table(metrics_dict, scene))

        if train_history is not None:
            sections.append(self._generate_train_history_section(train_history))

        sections.append(self._generate_metric_analysis(metrics_dict, scene))

        sections.append(self._generate_footer())

        return "\n\n".join(sections)

    def _generate_header(
        self,
        title: str,
        model_info: Optional[Dict[str, Any]],
        scene: str
    ) -> str:
        """生成报告头部（评估概览）

        Args:
            title: 报告标题
            model_info: 模型信息
            scene: 场景类型

        Returns:
            str: Markdown格式的头部
        """
        lines = [f"# {title}\n"]
        lines.append("## 评估概览\n")
        lines.append(f"- **评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"- **业务场景**: {self.SCENE_NAMES.get(scene, scene)}")

        if model_info:
            if "name" in model_info:
                lines.append(f"- **模型名称**: {model_info['name']}")
            if "version" in model_info:
                lines.append(f"- **模型版本**: {model_info['version']}")
            if "train_samples" in model_info:
                lines.append(f"- **训练样本数**: {model_info['train_samples']:,}")
            if "eval_samples" in model_info:
                lines.append(f"- **评估样本数**: {model_info['eval_samples']:,}")
            if "features" in model_info:
                features = model_info["features"]
                if isinstance(features, list):
                    lines.append(f"- **特征数**: {len(features)}")

        return "\n".join(lines)

    def _generate_ranking_metrics_table(self, metrics_dict: Dict[str, Any]) -> str:
        """生成通用排序指标表格

        Args:
            metrics_dict: 指标字典

        Returns:
            str: Markdown表格
        """
        lines = ["## 通用排序指标\n"]
        lines.append("| 指标 | 值 | 说明 |")
        lines.append("|------|-----|------|")

        for metric_name in self.RANKING_METRICS:
            if metric_name in metrics_dict and metrics_dict[metric_name] is not None:
                value = metrics_dict[metric_name]
                base_name = metric_name.split("@")[0] if "@" in metric_name else metric_name
                desc = self.METRIC_DESCRIPTIONS.get(base_name, "")

                if isinstance(value, float):
                    if "logloss" in metric_name:
                        value_str = f"{value:.4f}"
                    elif metric_name in ["mrr", "auc"]:
                        value_str = f"{value:.4f}"
                    else:
                        value_str = f"{value:.4f}"
                else:
                    value_str = str(value)

                lines.append(f"| {metric_name} | {value_str} | {desc} |")

        return "\n".join(lines)

    def _generate_scene_metrics_table(
        self,
        metrics_dict: Dict[str, Any],
        scene: str
    ) -> str:
        """生成场景专属指标表格

        Args:
            metrics_dict: 指标字典
            scene: 场景类型

        Returns:
            str: Markdown表格
        """
        scene_name = self.SCENE_NAMES.get(scene, scene)
        lines = [f"## {scene_name}场景业务指标\n"]
        lines.append("| 指标 | 值 | 说明 |")
        lines.append("|------|-----|------|")

        scene_metrics = self.SCENE_METRICS.get(scene, [])
        for metric_name in scene_metrics:
            if metric_name in metrics_dict and metrics_dict[metric_name] is not None:
                value = metrics_dict[metric_name]
                base_name = metric_name.split(".")[0] if "." in metric_name else metric_name
                desc = self.METRIC_DESCRIPTIONS.get(base_name, "")

                if isinstance(value, float):
                    if "gmv" in metric_name or "avg_order_value" in metric_name:
                        value_str = f"¥{value:,.2f}"
                    elif "duration" in metric_name:
                        value_str = f"{value:.1f}秒"
                    else:
                        value_str = f"{value:.4f}"
                else:
                    value_str = str(value)

                display_name = metric_name
                if metric_name == "gmv.predicted_gmv":
                    display_name = "预估GMV"
                elif metric_name == "gmv.actual_gmv":
                    display_name = "实际GMV"

                lines.append(f"| {display_name} | {value_str} | {desc} |")

        return "\n".join(lines)

    def _generate_train_history_section(
        self,
        train_history: Dict[str, List[float]]
    ) -> str:
        """生成训练曲线摘要

        Args:
            train_history: 训练历史

        Returns:
            str: Markdown格式的训练摘要
        """
        lines = ["## 训练曲线摘要\n"]

        for metric_name, values in train_history.items():
            if not values:
                continue

            final_value = values[-1]
            best_value = min(values) if "loss" in metric_name.lower() else max(values)
            best_epoch = values.index(best_value) + 1

            lines.append(f"### {metric_name}")
            lines.append(f"- 最终值: {final_value:.4f}")
            lines.append(f"- 最优值: {best_value:.4f} (Epoch {best_epoch})")
            lines.append(f"- 训练轮数: {len(values)}")

            if len(values) >= 2:
                is_converged = abs(values[-1] - values[-2]) < 0.001
                lines.append(f"- 收敛状态: {'已收敛' if is_converged else '未收敛'}")
            lines.append("")

        return "\n".join(lines)

    def _generate_metric_analysis(
        self,
        metrics_dict: Dict[str, Any],
        scene: str
    ) -> str:
        """生成指标分析说明

        Args:
            metrics_dict: 指标字典
            scene: 场景类型

        Returns:
            str: Markdown格式的分析说明
        """
        lines = ["## 指标分析说明\n"]

        lines.append("### 排序指标解读")
        lines.append("- **AUC**: 0.5为随机水平，0.7以上为可用，0.8以上为良好，0.9以上为优秀")
        lines.append("- **NDCG**: 考虑位置权重，比Precision/Recall更关注排序质量")
        lines.append("- **MRR**: 关注第一个正确结果的位置，适合'用户只看一个结果'的场景")

        if scene == "ecommerce":
            lines.append("\n### 电商指标解读")
            lines.append("- **CTR**: 首页推荐通常5%~15%，广告场景1%~3%")
            lines.append("- **CVR**: 点击后购买转化率通常1%~5%")
            lines.append("- **GMV**: 核心商业指标，需结合流量规模一起看")
        elif scene == "news":
            lines.append("\n### 资讯指标解读")
            lines.append("- **完读率**: 短资讯40%~70%，长文15%~30%")
            lines.append("- **停留时长**: 需结合文章长度综合判断")
            lines.append("- **互动率（点赞/收藏/转发）**: 反映内容质量和传播力")
        elif scene == "video":
            lines.append("\n### 短视频指标解读")
            lines.append("- **完播率**: 15秒视频30%~60%为正常，是最重要的质量指标")
            lines.append("- **5秒完播/3秒播放率**: 反映前3秒钩子质量")
            lines.append("- **互动率**: 点赞>评论>分享，分享带来的裂变价值最高")

        return "\n".join(lines)

    def _generate_footer(self) -> str:
        """生成报告页脚

        Returns:
            str: Markdown页脚
        """
        lines = ["---"]
        lines.append(f"\n*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append("\n*由 Universal RecSys 评估模块自动生成*")
        return "\n".join(lines)

    def save_markdown(self, markdown_content: str, save_path: Union[str, Path]) -> Path:
        """保存Markdown报告到文件

        Args:
            markdown_content: Markdown字符串
            save_path: 保存路径

        Returns:
            Path: 保存后的文件路径
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)

        logger.info(f"Markdown报告已保存至: {save_path}")
        return save_path

    def generate_json(
        self,
        metrics_dict: Dict[str, Any],
        save_path: Optional[Union[str, Path]] = None,
        model_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """生成JSON格式报告并可选保存到文件

        Args:
            metrics_dict: 指标结果字典
            save_path: 保存路径，如果为None则不保存
            model_info: 模型信息

        Returns:
            Dict[str, Any]: 完整的JSON报告字典
        """
        report = {
            "eval_time": datetime.now().isoformat(),
            "model_info": model_info or {},
            "metrics": {}
        }

        for k, v in metrics_dict.items():
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            report["metrics"][k] = v

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

            logger.info(f"JSON报告已保存至: {save_path}")

        return report

    def load_json(self, load_path: Union[str, Path]) -> Dict[str, Any]:
        """从JSON文件加载报告

        Args:
            load_path: JSON文件路径

        Returns:
            Dict[str, Any]: 报告字典
        """
        load_path = Path(load_path)
        with open(load_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        logger.info(f"已加载报告: {load_path}")
        return report
