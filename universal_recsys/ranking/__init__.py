"""精排模块

提供多种排序模型，对召回的候选集进行精准打分排序：
- 传统CTR模型：DeepFM、Wide&Deep、Deep&Cross、xDeepFM
- 序列模型：DIN（Deep Interest Network）、DIEN、SIM
- 多任务模型：MMoE、PLE、ESMM
- 重排模型：MMR多样性、DPP行列式点过程、Listwise排序

核心能力：
- 支持多场景模型结构自动适配
- 支持增量训练、在线学习
- 支持模型蒸馏、模型压缩
"""

from .deepfm import DeepFM
from .loss import MultiTaskLoss
from .metrics import AUCScore, LogLoss, MultiTaskMetrics
from .ranker_trainer import RankerTrainer
from .ranker_predictor import RankerPredictor
from .layers import FMLayer, DNNLayer, EmbeddingLayer

__all__ = [
    'DeepFM',
    'MultiTaskLoss',
    'AUCScore',
    'LogLoss',
    'MultiTaskMetrics',
    'RankerTrainer',
    'RankerPredictor',
    'FMLayer',
    'DNNLayer',
    'EmbeddingLayer',
]
