"""DeepFM精排主模型模块

DeepFM是华为诺亚方舟实验室提出的经典CTR预估模型，结合了FM（因子分解机）和DNN（深度神经网络）的优点，
能够同时学习低阶特征交互（FM部分）和高阶特征交互（DNN部分），且FM和DNN共享embedding层，训练更高效。

算法原理：
DeepFM = FM + DNN，两部分共享稀疏特征的embedding：

1. FM部分（Wide & Deep中的Wide部分升级版）：
   - 一阶部分：捕捉单个特征的重要性
   - 二阶部分：自动学习任意两个特征之间的交互关系
   - 无需人工特征工程，自动学习特征交叉

2. DNN部分（Deep部分）：
   - 学习特征之间的高阶非线性交互
   - 输入为稀疏特征embedding拼接稠密特征
   - 多层全连接网络捕捉复杂模式

3. 共享Embedding：
   - FM二阶和DNN使用相同的embedding向量
   - 既提升了训练效率，又让embedding学习更充分

模型结构：
   稀疏特征 ──> Embedding层 ──┬──> FM二阶部分 ──┐
                              │                   │
                              └──> 拼接后输入DNN ──┤──> 相加 ──> 输出头 ──> 多任务logits
                                                  │
   稠密特征 ──────────────────┬──> FM一阶部分 ──┘
                              │
                              └──> 与embedding拼接后输入DNN

多任务支持：
同时预测三个行为概率：
- click：点击概率
- add_to_cart：加购概率
- purchase：购买/转化概率

三个任务共享底层FM+DNN表征，顶层各自独立输出头。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..utils import get_logger
from .layers import DNNLayer, EmbeddingLayer, FMLayer

logger = get_logger(__name__)


class DeepFM(nn.Module):
    """DeepFM多任务精排模型

    同时预测点击、加购、转化三个任务，共享FM和DNN底层表征。

    Attributes:
        num_dense: 稠密特征维度
        num_sparse: 稀疏特征数量
        embedding_dim: 稀疏特征embedding维度
        tasks: 任务列表，固定为['click', 'add_to_cart', 'purchase']
    """

    TASKS = ['click', 'add_to_cart', 'purchase']

    def __init__(
        self,
        num_dense: int,
        sparse_feature_sizes: List[int],
        embedding_dim: int = 16,
        dnn_hidden_units: List[int] = None,
        dropout: float = 0.2,
        use_bn: bool = True,
        activation: str = 'relu'
    ) -> None:
        """初始化DeepFM模型

        Args:
            num_dense: 稠密特征数量
            sparse_feature_sizes: 每个稀疏特征的词汇表大小列表
            embedding_dim: 稀疏特征embedding维度，默认为16
            dnn_hidden_units: DNN隐藏层维度列表，默认为[128, 64, 32]
            dropout: Dropout概率，默认为0.2
            use_bn: DNN中是否使用BatchNorm，默认为True
            activation: DNN激活函数，默认为'relu'
        """
        super().__init__()
        self.num_dense = num_dense
        self.num_sparse = len(sparse_feature_sizes)
        self.embedding_dim = embedding_dim
        self.sparse_feature_sizes = sparse_feature_sizes

        if dnn_hidden_units is None:
            dnn_hidden_units = [128, 64, 32]
        self.dnn_hidden_units = dnn_hidden_units

        self.embedding_layer = EmbeddingLayer(
            sparse_feature_sizes=sparse_feature_sizes,
            embedding_dim=embedding_dim
        )

        self.fm_layer = FMLayer(
            num_dense=num_dense,
            use_bias=True
        )

        dnn_input_dim = num_dense + self.embedding_layer.total_embedding_dim
        self.dnn_layer = DNNLayer(
            input_dim=dnn_input_dim,
            hidden_units=dnn_hidden_units,
            dropout_rate=dropout,
            use_bn=use_bn,
            activation=activation
        )

        self.output_heads = nn.ModuleDict()
        for task in self.TASKS:
            self.output_heads[task] = nn.Linear(dnn_hidden_units[-1] + 1, 1)

        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"DeepFM模型初始化完成")
        logger.info(f"  稠密特征数: {num_dense}")
        logger.info(f"  稀疏特征数: {self.num_sparse}")
        logger.info(f"  Embedding维度: {embedding_dim}")
        logger.info(f"  DNN结构: {dnn_hidden_units}")
        logger.info(f"  总参数量: {total_params:,}")

    def _init_weights(self) -> None:
        """初始化模型权重

        使用合适的初始化策略，帮助模型更快收敛：
        - Linear层使用Xavier初始化
        - BatchNorm参数初始化为1和0
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        dense_features: torch.Tensor,
        sparse_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """模型前向传播

        Args:
            dense_features: 稠密特征张量，形状(batch_size, num_dense)
            sparse_features: 稀疏特征ID张量，形状(batch_size, num_sparse)
                             每列是一个稀疏特征的类别ID

        Returns:
            各任务的logits字典，格式为：
            {
                'click': logits_tensor,        # 形状(batch_size, 1)，sigmoid前的logits
                'add_to_cart': logits_tensor,  # 形状(batch_size, 1)
                'purchase': logits_tensor      # 形状(batch_size, 1)
            }
            训练时配合BCEWithLogitsLoss使用，无需手动sigmoid；
            预测时可通过torch.sigmoid得到概率。
        """
        sparse_emb_3d, sparse_emb_flat, sparse_first = self.embedding_layer(sparse_features)

        fm_output = self.fm_layer(
            dense_features=dense_features,
            sparse_first_weights=sparse_first,
            sparse_embeddings_3d=sparse_emb_3d
        )

        dnn_input = torch.cat([dense_features, sparse_emb_flat], dim=1)
        dnn_output = self.dnn_layer(dnn_input)

        combined = torch.cat([fm_output, dnn_output], dim=1)

        logits = {}
        for task in self.TASKS:
            logits[task] = self.output_heads[task](combined)

        return logits

    def predict_proba(
        self,
        dense_features: torch.Tensor,
        sparse_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """预测概率（对logits做sigmoid）

        Args:
            dense_features: 稠密特征张量
            sparse_features: 稀疏特征ID张量

        Returns:
            各任务的概率字典，值范围在[0,1]之间
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(dense_features, sparse_features)
            probs = {task: torch.sigmoid(logit) for task, logit in logits.items()}
        return probs

    def get_feature_importance(self) -> Dict[str, float]:
        """计算特征重要性（近似方法）

        基于embedding向量的L2范数和一阶权重绝对值近似估计各特征的重要性。
        重要性分数为一阶权重平均绝对值与embedding范数的加权和。

        Returns:
            特征重要性字典，键为特征索引，值为重要性分数（归一化后）
        """
        importance_scores = {}

        with torch.no_grad():
            for i in range(self.num_dense):
                if self.fm_layer.dense_first_order is not None:
                    first_order_w = self.fm_layer.dense_first_order.weight[0, i].abs().item()
                else:
                    first_order_w = 0.0
                importance_scores[f'dense_{i}'] = first_order_w

            for i in range(self.num_sparse):
                emb_matrix = self.embedding_layer.get_embedding_matrix(i)
                emb_norm = emb_matrix.norm(dim=1).mean().item()
                first_w = self.embedding_layer.get_first_order_weights(i)
                first_abs = first_w.abs().mean().item()
                importance_scores[f'sparse_{i}'] = first_abs + 0.1 * emb_norm

        total = sum(importance_scores.values())
        if total > 0:
            importance_scores = {k: v / total for k, v in importance_scores.items()}

        return importance_scores

    @classmethod
    def from_config(
        cls,
        num_dense: int,
        sparse_feature_sizes: List[int],
        config: 'Config'
    ) -> 'DeepFM':
        """从配置对象创建模型

        Args:
            num_dense: 稠密特征数量
            sparse_feature_sizes: 稀疏特征词汇表大小列表
            config: 配置对象

        Returns:
            初始化好的DeepFM模型
        """
        model_cfg = config.model
        return cls(
            num_dense=num_dense,
            sparse_feature_sizes=sparse_feature_sizes,
            embedding_dim=model_cfg.get('embedding_dim', 16),
            dnn_hidden_units=model_cfg.get('hidden_units', [128, 64, 32]),
            dropout=model_cfg.get('dropout', 0.2),
            use_bn=model_cfg.get('use_bn', True),
            activation=model_cfg.get('activation', 'relu')
        )
