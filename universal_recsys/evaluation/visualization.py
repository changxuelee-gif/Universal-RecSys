"""可视化模块

提供推荐系统评估相关的图表绘制功能：
- 训练曲线绘制（loss、auc等）
- ROC曲线绘制
- 多模型/多场景指标对比图
- 特征重要性条形图
- 推荐结果case展示

所有图表使用matplotlib和seaborn，配置中文字体支持，
图表美观专业，适合插入评估报告。
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc

from ..utils.logger import get_logger

logger = get_logger(__name__)


def _setup_chinese_font() -> None:
    """配置matplotlib中文字体，适配不同操作系统

    - macOS: Arial Unicode MS / PingFang / Heiti
    - Windows: SimHei / Microsoft YaHei
    - Linux: WenQuanYi / Noto Sans CJK
    """
    system = platform.system()

    available_fonts = set([f.name for f in matplotlib.font_manager.fontManager.ttflist])

    if system == "Darwin":
        candidates = [
            "Arial Unicode MS",
            "PingFang SC", "PingFang HK", "PingFang TC",
            "Heiti TC", "Heiti SC",
            "STHeiti", "Hiragino Sans GB"
        ]
    elif system == "Windows":
        candidates = ["Microsoft YaHei", "SimHei", "SimSun"]
    else:
        candidates = [
            "Noto Sans CJK SC", "WenQuanYi Micro Hei",
            "Source Han Sans CN", "Droid Sans Fallback"
        ]

    selected = []
    for font in candidates:
        if font in available_fonts:
            selected.append(font)

    if not selected:
        for font in sorted(available_fonts):
            if any(kw in font for kw in ["Unicode", "CJK", "Han", "Hei", "YaHei"]):
                selected.append(font)
                break

    selected.append("DejaVu Sans")

    plt.rcParams["font.sans-serif"] = selected
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "sans-serif"


_setup_chinese_font()


class Visualizer:
    """评估可视化器

    提供各种评估图表的绘制功能，统一风格配置。

    典型用法：
        >>> viz = Visualizer()
        >>> viz.plot_train_curves(train_history, save_path="train_curves.png")
        >>> viz.plot_roc_curve(y_true, y_score, save_path="roc.png")
    """

    def __init__(
        self,
        style: str = "whitegrid",
        figsize: tuple = (10, 6),
        dpi: int = 100
    ) -> None:
        """初始化可视化器

        Args:
            style: seaborn风格，可选: whitegrid, darkgrid, white, dark, ticks
            figsize: 默认图表尺寸
            dpi: 图表分辨率
        """
        sns.set_style(style)
        _setup_chinese_font()
        self.figsize = figsize
        self.dpi = dpi
        self.colors = sns.color_palette("husl", 10)
        logger.debug("可视化器初始化完成")

    def plot_train_curves(
        self,
        train_history: Dict[str, List[float]],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "训练曲线",
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制训练loss/auc等指标曲线

        Args:
            train_history: 训练历史字典，key为指标名，value为每epoch值列表
            save_path: 图片保存路径，如果为None则不保存
            title: 图表标题
            figsize: 图表尺寸，默认使用初始化值
            show: 是否显示图表（交互环境下）

        Returns:
            plt.Figure: matplotlib Figure对象
        """
        figsize = figsize or self.figsize
        metrics = list(train_history.keys())
        n_metrics = len(metrics)

        if n_metrics == 0:
            logger.warning("训练历史为空，无法绘制曲线")
            fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=self.dpi)
            return fig

        n_cols = min(2, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(figsize[0] * n_cols // 2, figsize[1] * n_rows // 2),
            dpi=self.dpi
        )
        if n_metrics == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, (metric_name, values) in enumerate(train_history.items()):
            ax = axes[idx]
            epochs = range(1, len(values) + 1)

            ax.plot(epochs, values, color=self.colors[idx % len(self.colors)],
                    linewidth=2, marker='o', markersize=4, label=metric_name)

            best_idx = np.argmin(values) if "loss" in metric_name.lower() else np.argmax(values)
            best_value = values[best_idx]
            ax.scatter([best_idx + 1], [best_value], color='red', s=100, zorder=5,
                       label=f'最优: {best_value:.4f}' if "loss" not in metric_name.lower()
                       else f'最优: {best_value:.4f}')

            ax.set_xlabel("Epoch", fontsize=12)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(f"{metric_name}曲线", fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)

        for idx in range(n_metrics, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path is not None:
            self._save_figure(fig, save_path)

        if show:
            plt.show()

        return fig

    def plot_roc_curve(
        self,
        y_true: Union[List, np.ndarray],
        y_score: Union[List, np.ndarray],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "ROC曲线",
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制ROC曲线

        Args:
            y_true: 真实标签（0/1）
            y_score: 预测得分/概率
            save_path: 保存路径
            title: 图表标题
            figsize: 图表尺寸
            show: 是否显示

        Returns:
            plt.Figure: Figure对象
        """
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score)

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)

        figsize = figsize or self.figsize
        fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=self.dpi)

        ax.plot(fpr, tpr, color=self.colors[0], linewidth=2.5,
                label=f'ROC曲线 (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.7, label='随机猜测 (AUC = 0.5)')

        ax.fill_between(fpr, tpr, alpha=0.2, color=self.colors[0])

        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("假正例率 (FPR)", fontsize=12)
        ax.set_ylabel("真正例率 (TPR)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)

        ax.text(0.95, 0.05, f'AUC = {roc_auc:.4f}',
                transform=ax.transAxes, fontsize=14, fontweight='bold',
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path is not None:
            self._save_figure(fig, save_path)

        if show:
            plt.show()

        return fig

    def plot_metrics_comparison(
        self,
        metrics_dict_list: List[Dict[str, float]],
        names: List[str],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "模型指标对比",
        metrics_to_plot: Optional[List[str]] = None,
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制多模型/多场景指标对比柱状图

        Args:
            metrics_dict_list: 多个指标字典组成的列表
            names: 每个模型/场景的名称列表
            save_path: 保存路径
            title: 图表标题
            metrics_to_plot: 需要对比的指标名列表，为None则自动选择
            figsize: 图表尺寸
            show: 是否显示

        Returns:
            plt.Figure: Figure对象
        """
        assert len(metrics_dict_list) == len(names), \
            "metrics_dict_list和names长度必须一致"

        if metrics_to_plot is None:
            common_metrics = set.intersection(*[set(m.keys()) for m in metrics_dict_list])
            metrics_to_plot = sorted([
                m for m in common_metrics
                if isinstance(metrics_dict_list[0].get(m), (int, float))
                and metrics_dict_list[0].get(m) is not None
            ])[:10]

        n_metrics = len(metrics_to_plot)
        n_models = len(names)

        figsize = figsize or (max(10, n_metrics * 1.5), 6)
        fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=self.dpi)

        x = np.arange(n_metrics)
        width = 0.8 / n_models

        for i, (name, metrics) in enumerate(zip(names, metrics_dict_list)):
            values = [metrics.get(m, 0) for m in metrics_to_plot]
            offset = (i - n_models / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=name,
                          color=self.colors[i % len(self.colors)], alpha=0.85)

            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{val:.3f}' if val < 1 else f'{val:.1f}',
                        ha='center', va='bottom', fontsize=8, rotation=45)

        ax.set_xlabel("指标", fontsize=12)
        ax.set_ylabel("指标值", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_to_plot, rotation=45, ha='right')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path is not None:
            self._save_figure(fig, save_path)

        if show:
            plt.show()

        return fig

    def plot_feature_importance(
        self,
        feature_names: List[str],
        importance_scores: Union[List[float], np.ndarray],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "特征重要性",
        top_n: int = 20,
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制特征重要性条形图

        Args:
            feature_names: 特征名列表
            importance_scores: 重要性分数列表/数组
            save_path: 保存路径
            title: 图表标题
            top_n: 显示前N个最重要的特征
            figsize: 图表尺寸
            show: 是否显示

        Returns:
            plt.Figure: Figure对象
        """
        importance_scores = np.asarray(importance_scores)
        sorted_indices = np.argsort(importance_scores)[::-1][:top_n]

        top_features = [feature_names[i] for i in sorted_indices]
        top_scores = importance_scores[sorted_indices]

        figsize = figsize or (10, max(6, top_n * 0.4))
        fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=self.dpi)

        y_pos = np.arange(len(top_features))
        colors = sns.color_palette("RdYlBu_r", len(top_features))

        bars = ax.barh(y_pos, top_scores, color=colors, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features, fontsize=10)
        ax.invert_yaxis()

        ax.set_xlabel("重要性分数", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2.,
                    f' {score:.4f}', va='center', fontsize=9)

        plt.tight_layout()

        if save_path is not None:
            self._save_figure(fig, save_path)

        if show:
            plt.show()

        return fig

    def plot_recommendation_cases(
        self,
        user_ids: List[Any],
        recommended_items: List[List[Any]],
        true_items: List[List[Any]],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "推荐结果Case展示",
        max_cases: int = 5,
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制推荐结果case展示图

        直观展示每个用户的推荐列表中哪些是命中的（绿色）、哪些未命中（灰色）。

        Args:
            user_ids: 用户ID列表
            recommended_items: 每个用户的推荐物品列表（按得分排序）
            true_items: 每个用户的真实相关物品列表
            save_path: 保存路径
            title: 图表标题
            max_cases: 最多展示多少个用户case
            figsize: 图表尺寸
            show: 是否显示

        Returns:
            plt.Figure: Figure对象
        """
        n_cases = min(max_cases, len(user_ids))
        figsize = figsize or (12, 3 * n_cases)
        fig, axes = plt.subplots(n_cases, 1, figsize=figsize, dpi=self.dpi)

        if n_cases == 1:
            axes = [axes]

        for idx in range(n_cases):
            ax = axes[idx]
            uid = user_ids[idx]
            rec_items = recommended_items[idx]
            true_set = set(true_items[idx])

            n_rec = len(rec_items)
            colors = []
            labels = []
            for item in rec_items:
                if item in true_set:
                    colors.append('#2ecc71')
                    labels.append(f'{item} [命中]')
                else:
                    colors.append('#bdc3c7')
                    labels.append(str(item))

            ax.barh(range(n_rec), [1] * n_rec, color=colors, alpha=0.8)
            ax.set_yticks(range(n_rec))
            ax.set_yticklabels(labels, fontsize=9)
            ax.invert_yaxis()

            n_hits = len(set(rec_items) & true_set)
            precision = n_hits / n_rec if n_rec > 0 else 0
            recall = n_hits / len(true_set) if len(true_set) > 0 else 0

            ax.set_title(
                f'用户 {uid} | 命中: {n_hits}/{len(true_set)} | '
                f'Precision@{n_rec}: {precision:.3f} | Recall@{n_rec}: {recall:.3f}',
                fontsize=11, fontweight='bold'
            )
            ax.set_xticks([])
            ax.set_xlabel('')

            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#2ecc71', alpha=0.8, label='命中(相关)'),
                Patch(facecolor='#bdc3c7', alpha=0.8, label='未命中')
            ]
            ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path is not None:
            self._save_figure(fig, save_path)

        if show:
            plt.show()

        return fig

    def _save_figure(self, fig: plt.Figure, save_path: Union[str, Path]) -> None:
        """保存图表到文件

        Args:
            fig: matplotlib Figure对象
            save_path: 保存路径
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        logger.info(f"图表已保存至: {save_path}")
        plt.close(fig)

    def plot_metric_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        save_path: Optional[Union[str, Path]] = None,
        title: str = "模型指标对比",
        metrics_to_plot: Optional[List[str]] = None,
        figsize: Optional[tuple] = None,
        show: bool = False
    ) -> plt.Figure:
        """绘制单场景/多模型指标对比图（兼容接口）

        Args:
            metrics_dict: {场景名/模型名: 指标字典} 的映射
            save_path: 保存路径
            title: 图表标题
            metrics_to_plot: 需要绘制的指标列表
            figsize: 图表尺寸
            show: 是否显示

        Returns:
            plt.Figure: Figure对象
        """
        names = list(metrics_dict.keys())
        metrics_list = [metrics_dict[name] for name in names]
        return self.plot_metrics_comparison(
            metrics_dict_list=metrics_list,
            names=names,
            save_path=save_path,
            title=title,
            metrics_to_plot=metrics_to_plot,
            figsize=figsize,
            show=show
        )
