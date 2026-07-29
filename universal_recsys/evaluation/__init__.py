"""评估模块

提供推荐系统全链路评估指标和评估工具：

核心类：
- Evaluator: 统一评估器，支持电商/资讯/短视频多场景评估
- ReportGenerator: 评估报表生成器，支持Markdown和JSON格式
- Visualizer: 可视化工具，绘制训练曲线、ROC曲线、指标对比等图

使用示例：
    >>> from universal_recsys.evaluation import Evaluator, ReportGenerator, Visualizer
    >>>
    >>> # 电商场景评估
    >>> evaluator = Evaluator(scene="ecommerce", k_list=[5, 10, 20])
    >>> for batch in eval_dataloader:
    ...     evaluator.update_batch(
    ...         user_ids=batch.user_ids,
    ...         item_ids=batch.item_ids,
    ...         predictions=batch.preds,
    ...         labels={"click": batch.clicks, "buy": batch.buys},
    ...         prices=batch.prices
    ...     )
    >>> metrics = evaluator.compute()
    >>>
    >>> # 生成报告
    >>> generator = ReportGenerator()
    >>> md_report = generator.generate_markdown(metrics, scene="ecommerce")
    >>> generator.save_markdown(md_report, "eval_report.md")
    >>>
    >>> # 可视化
    >>> viz = Visualizer()
    >>> viz.plot_roc_curve(y_true, y_score, save_path="roc.png")
"""

from .evaluator import Evaluator
from .report_generator import ReportGenerator
from .visualization import Visualizer
from .base_metrics import BaseMetric, BaseTopKMetric
from .ranking_metrics import (
    PrecisionAtK, RecallAtK, F1AtK, NDCGAtK, MAPAtK, MRR, AUC, LogLoss
)
from .ecommerce_metrics import (
    CTR, AddToCartRate, CVR, GMV, AvgOrderValue
)
from .news_metrics import (
    ReadCompletionRate, AvgStayDuration, LikeRate as NewsLikeRate,
    CollectRate, ShareRate as NewsShareRate
)
from .video_metrics import (
    PlayRate, CompletePlayRate, AvgPlayDuration,
    VideoLikeRate, CommentRate, ShareRate as VideoShareRate
)

__all__ = [
    "Evaluator",
    "ReportGenerator",
    "Visualizer",
    "BaseMetric",
    "BaseTopKMetric",
    "PrecisionAtK",
    "RecallAtK",
    "F1AtK",
    "NDCGAtK",
    "MAPAtK",
    "MRR",
    "AUC",
    "LogLoss",
    "CTR",
    "AddToCartRate",
    "CVR",
    "GMV",
    "AvgOrderValue",
    "ReadCompletionRate",
    "AvgStayDuration",
    "NewsLikeRate",
    "CollectRate",
    "NewsShareRate",
    "PlayRate",
    "CompletePlayRate",
    "AvgPlayDuration",
    "VideoLikeRate",
    "CommentRate",
    "VideoShareRate",
]
