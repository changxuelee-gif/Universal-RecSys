"""DeepFM精排模型基础神经网络层模块

包含FM层、DNN层、Embedding层等基础组件，用于构建DeepFM模型。

各层功能说明：
1. FMLayer: Factorization Machine层，实现一阶和二阶特征交叉
2. DNNLayer: 多层全连接网络，用于高阶特征交互
3. EmbeddingLayer: 稀疏特征嵌入层，统一处理多个稀疏特征的embedding
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FMLayer(nn.Module):
    """Factorization Machine（因子分解机）层

    FM是一种经典的特征交叉模型，能够自动学习特征之间的二阶交互关系，
    同时解决了稀疏数据下特征交叉参数学习困难的问题。

    数学原理：
    FM模型的预测公式为：
    y = w0 + Σ(w_i * x_i) + Σ_{i<j} <v_i, v_j> * x_i * x_j

    其中：
    - w0: 全局偏置项
    - w_i: 第i个特征的一阶权重
    - v_i: 第i个特征的隐向量（embedding），维度为k
    - <v_i, v_j>: 两个隐向量的内积，用于建模特征i和j的交互强度

    二阶交叉项高效计算：
    直接计算二阶交叉项的时间复杂度为O(kn^2)，通过数学变换可以降到O(kn)：
    Σ_{i<j} <v_i, v_j> x_i x_j = 0.5 * (Σ_{f=1}^k (Σ_{i=1}^n v_{i,f} x_i)^2 - Σ_{f=1}^k Σ_{i=1}^n v_{i,f}^2 x_i^2)
    = 0.5 * (sum((V*x)^2, dim=1) - sum(V^2 * x^2, dim=1))

    公式推导：
    (Σ v_i x_i)^2 = Σ v_i^2 x_i^2 + 2 Σ_{i<j} v_i v_j x_i x_j
    所以 Σ_{i<j} v_i v_j x_i x_j = 0.5 * ((Σ v_i x_i)^2 - Σ v_i^2 x_i^2)

    在DeepFM中的实现：
    - 一阶部分：稠密特征通过线性层，稀疏特征通过1维embedding（类别级别权重）
    - 二阶部分：使用稀疏特征的k维embedding计算交叉
    - FM和Deep部分共享k维embedding参数
    """

    def __init__(
        self,
        num_dense: int,
        use_bias: bool = True
    ) -> None:
        """初始化FM层

        Args:
            num_dense: 稠密特征数量
            use_bias: 是否使用全局偏置项w0，默认为True
        """
        super().__init__()
        self.num_dense = num_dense
        self.use_bias = use_bias

        if use_bias:
            self.global_bias = nn.Parameter(torch.zeros(1))

        if num_dense > 0:
            self.dense_first_order = nn.Linear(num_dense, 1, bias=False)
        else:
            self.dense_first_order = None

    def forward(
        self,
        dense_features: torch.Tensor,
        sparse_first_weights: torch.Tensor,
        sparse_embeddings_3d: torch.Tensor
    ) -> torch.Tensor:
        """FM层前向传播

        Args:
            dense_features: 稠密特征张量，形状(batch_size, num_dense)
            sparse_first_weights: 稀疏特征一阶权重（类别级别），形状(batch_size, num_sparse)
                                 通过1维embedding lookup得到
            sparse_embeddings_3d: 稀疏特征的k维embedding，形状(batch_size, num_sparse, embedding_dim)
                                 这是每个稀疏特征取值对应的embedding，同时用于FM二阶和Deep部分

        Returns:
            FM输出，形状(batch_size, 1)
        """
        batch_size = dense_features.size(0) if self.num_dense > 0 else sparse_first_weights.size(0)
        device = dense_features.device if self.num_dense > 0 else sparse_first_weights.device

        first_order = torch.zeros(batch_size, 1, device=device)

        if self.num_dense > 0 and self.dense_first_order is not None:
            dense_first = self.dense_first_order(dense_features)
            first_order = first_order + dense_first

        num_sparse = sparse_first_weights.size(1)
        if num_sparse > 0:
            sparse_first = sparse_first_weights.sum(dim=1, keepdim=True)
            first_order = first_order + sparse_first

        num_sparse_emb = sparse_embeddings_3d.size(1)
        if num_sparse_emb > 0:
            sum_emb = torch.sum(sparse_embeddings_3d, dim=1)
            sum_emb_square = sum_emb ** 2
            square_emb = sparse_embeddings_3d ** 2
            sum_square_emb = torch.sum(square_emb, dim=1)
            second_order = 0.5 * torch.sum(sum_emb_square - sum_square_emb, dim=1, keepdim=True)
        else:
            second_order = torch.zeros(batch_size, 1, device=device)

        if self.use_bias:
            output = self.global_bias + first_order + second_order
        else:
            output = first_order + second_order

        return output


class DNNLayer(nn.Module):
    """DNN（多层全连接神经网络）层

    用于学习特征的高阶交互关系，是Deep部分的核心组件。
    采用经典的MLP结构，每层线性变换后接BatchNorm、激活函数和Dropout。

    结构：Linear -> BatchNorm -> Activation -> Dropout -> Linear -> ...

    BatchNorm的作用：
    - 加速训练收敛
    - 缓解内部协变量偏移问题
    - 提供轻微的正则化效果

    Dropout的作用：
    - 随机失活神经元，防止过拟合
    - 相当于集成多个子网络
    """

    def __init__(
        self,
        input_dim: int,
        hidden_units: List[int],
        dropout_rate: float = 0.2,
        use_bn: bool = True,
        activation: str = 'relu'
    ) -> None:
        """初始化DNN层

        Args:
            input_dim: 输入特征维度
            hidden_units: 隐藏层维度列表，如[256, 128, 64]表示三层隐藏层
            dropout_rate: Dropout概率，默认为0.2
            use_bn: 是否使用BatchNorm，默认为True
            activation: 激活函数类型，支持'relu', 'gelu', 'leaky_relu'
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.use_bn = use_bn

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_units:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU(inplace=True))
            elif activation == 'gelu':
                layers.append(nn.GELU())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.01, inplace=True))
            else:
                layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(p=dropout_rate))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """DNN层前向传播

        Args:
            x: 输入张量，形状(batch_size, input_dim)

        Returns:
            输出张量，形状(batch_size, hidden_units[-1])
        """
        return self.mlp(x)


class EmbeddingLayer(nn.Module):
    """稀疏特征嵌入层

    将离散的类别ID（稀疏特征）映射为低维稠密向量（embedding）。
    支持为每个稀疏特征独立配置词汇表大小，所有特征共享相同embedding维度。

    同时输出：
    1. k维embedding：用于FM二阶交叉和DNN输入（参数共享）
    2. 1维一阶权重：用于FM一阶部分

    Embedding的作用：
    - 将高维稀疏的类别特征转换为低维稠密表示
    - 学习特征之间的语义相似性
    - 缓解one-hot编码带来的维度灾难和稀疏性问题
    """

    def __init__(
        self,
        sparse_feature_sizes: List[int],
        embedding_dim: int = 16
    ) -> None:
        """初始化Embedding层

        Args:
            sparse_feature_sizes: 每个稀疏特征的词汇表大小列表，如[100, 50, 20]表示三个稀疏特征
                                  分别有100、50、20个类别（含padding/unknown=0）
            embedding_dim: k维embedding维度，所有稀疏特征共享此维度
        """
        super().__init__()
        self.sparse_feature_sizes = sparse_feature_sizes
        self.num_sparse_features = len(sparse_feature_sizes)
        self.embedding_dim = embedding_dim

        self.embeddings = nn.ModuleList()
        self.first_order_embeddings = nn.ModuleList()

        for vocab_size in sparse_feature_sizes:
            emb_k = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            nn.init.xavier_uniform_(emb_k.weight)
            emb_k.weight.data[0] = 0
            self.embeddings.append(emb_k)

            emb_1 = nn.Embedding(vocab_size, 1, padding_idx=0)
            nn.init.xavier_uniform_(emb_1.weight)
            emb_1.weight.data[0] = 0
            self.first_order_embeddings.append(emb_1)

        self.total_embedding_dim = self.num_sparse_features * embedding_dim

    def forward(
        self,
        sparse_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embedding层前向传播

        Args:
            sparse_ids: 稀疏特征类别ID张量，形状(batch_size, num_sparse_features)
                        每一列对应一个稀疏特征的类别ID（从0开始，0为padding/unknown）

        Returns:
            (sparse_embeddings_3d, sparse_embeddings_flat, sparse_first_weights):
            - sparse_embeddings_3d: 形状(batch_size, num_sparse, embedding_dim)，用于FM二阶
            - sparse_embeddings_flat: 形状(batch_size, num_sparse * embedding_dim)，用于DNN
            - sparse_first_weights: 形状(batch_size, num_sparse)，用于FM一阶
        """
        batch_size = sparse_ids.size(0)
        embeddings_k_list = []
        embeddings_1_list = []

        for i in range(self.num_sparse_features):
            feat_ids = sparse_ids[:, i]
            feat_emb_k = self.embeddings[i](feat_ids)
            feat_emb_1 = self.first_order_embeddings[i](feat_ids).squeeze(-1)
            embeddings_k_list.append(feat_emb_k)
            embeddings_1_list.append(feat_emb_1)

        sparse_embeddings_3d = torch.stack(embeddings_k_list, dim=1)
        sparse_embeddings_flat = sparse_embeddings_3d.view(batch_size, -1)
        sparse_first_weights = torch.stack(embeddings_1_list, dim=1)

        return sparse_embeddings_3d, sparse_embeddings_flat, sparse_first_weights

    def get_embedding_matrix(self, feature_idx: int) -> torch.Tensor:
        """获取指定特征的k维embedding矩阵（用于特征重要性分析）

        Args:
            feature_idx: 特征索引

        Returns:
            该特征的embedding权重矩阵，形状(vocab_size, embedding_dim)
        """
        return self.embeddings[feature_idx].weight.data

    def get_first_order_weights(self, feature_idx: int) -> torch.Tensor:
        """获取指定特征的一阶权重向量

        Args:
            feature_idx: 特征索引

        Returns:
            该特征的一阶权重，形状(vocab_size,)
        """
        return self.first_order_embeddings[feature_idx].weight.data.squeeze(-1)
