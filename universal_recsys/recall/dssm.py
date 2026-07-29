"""DSSM双塔深度语义向量召回模块

DSSM（Deep Structured Semantic Models，深度结构化语义模型）是微软提出的
经典双塔召回模型，广泛应用于搜索引擎、推荐系统等领域。

算法原理：
DSSM采用双塔结构，分别学习用户和物品的低维稠密向量表示（embedding），
通过计算向量相似度来衡量用户对物品的偏好程度。

模型结构：
1. 用户塔（User Tower）：
   输入用户特征（用户ID embedding、统计特征等）-> MLP多层感知机 -> 用户向量
2. 物品塔（Item Tower）：
   输入物品特征（物品ID embedding、类别embedding等）-> MLP -> 物品向量

训练目标：
使用In-batch Negatives（批内负采样）的交叉熵损失：
- 同一个batch内，(u, i)正样本对的相似度应该高
- 同一个batch内的其他物品作为负样本，相似度应该低
- 损失函数：L = -log(exp(sim(u,i)/tau) / sum_j exp(sim(u,j)/tau))
  其中tau是温度系数，用于调节分布平滑度

相似度计算：
cosine_similarity(u, v) = (u · v) / (||u|| * ||v||)

召回流程：
1. 离线训练完成后，用物品塔为所有物品生成向量，构建向量索引
2. 在线服务时，用用户塔实时计算用户向量
3. 通过向量相似度检索（如FAISS）快速找到TopN相似物品

优点：
- 可以融合多种特征（ID类、统计类、内容类）
- 物品向量可离线预计算，在线检索速度快
- 泛化能力强，能处理一定的冷启动问题
- 工业界成熟方案，可扩展性好

缺点：
- 无法捕捉用户-物品的细粒度交互特征
- 训练目标和最终召回目标存在gap
- 需要大量训练数据
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..utils import get_device_from_config, get_logger
from .base_recall import BaseRecall

logger = get_logger(__name__)


class UserTower(nn.Module):
    """用户塔神经网络

    将用户特征映射为低维稠密向量。
    结构：特征embedding拼接 -> 多层MLP -> L2归一化的用户向量
    """

    def __init__(
        self,
        user_id_embedding_dim: int = 32,
        sparse_feature_dims: Optional[Dict[str, Tuple[int, int]]] = None,
        dense_feature_dim: int = 0,
        hidden_units: List[int] = None,
        output_dim: int = 64,
        dropout: float = 0.2
    ) -> None:
        """初始化用户塔

        Args:
            user_id_embedding_dim: 用户ID embedding维度
            sparse_feature_dims: 稀疏特征字典，{特征名: (类别数, embedding_dim)}
            dense_feature_dim: 稠密特征维度
            hidden_units: MLP隐藏层维度列表
            output_dim: 输出向量维度
            dropout: Dropout概率
        """
        super().__init__()

        if hidden_units is None:
            hidden_units = [128, 64]

        self.user_id_embedding = nn.Embedding(1, user_id_embedding_dim)
        self.sparse_embeddings = nn.ModuleDict()
        total_sparse_dim = user_id_embedding_dim

        if sparse_feature_dims:
            for feat_name, (num_classes, emb_dim) in sparse_feature_dims.items():
                self.sparse_embeddings[feat_name] = nn.Embedding(num_classes, emb_dim)
                total_sparse_dim += emb_dim

        self.dense_feature_dim = dense_feature_dim
        input_dim = total_sparse_dim + dense_feature_dim

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_units:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim

    def forward(
        self,
        user_ids: torch.Tensor,
        sparse_features: Optional[Dict[str, torch.Tensor]] = None,
        dense_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播

        Args:
            user_ids: 用户ID张量，形状(batch_size,)
            sparse_features: 稀疏特征字典
            dense_features: 稠密特征张量

        Returns:
            L2归一化后的用户向量，形状(batch_size, output_dim)
        """
        embeddings = [self.user_id_embedding(user_ids)]

        if sparse_features:
            for feat_name, feat_tensor in sparse_features.items():
                if feat_name in self.sparse_embeddings:
                    embeddings.append(self.sparse_embeddings[feat_name](feat_tensor))

        if dense_features is not None and self.dense_feature_dim > 0:
            embeddings.append(dense_features)

        x = torch.cat(embeddings, dim=1)
        x = self.mlp(x)
        x = F.normalize(x, p=2, dim=1)
        return x

    def set_num_users(self, num_users: int) -> None:
        """设置用户数量（调整embedding层大小）

        Args:
            num_users: 用户总数
        """
        old_emb = self.user_id_embedding
        self.user_id_embedding = nn.Embedding(num_users, old_emb.embedding_dim)
        nn.init.xavier_uniform_(self.user_id_embedding.weight)


class ItemTower(nn.Module):
    """物品塔神经网络

    将物品特征映射为低维稠密向量。
    结构：特征embedding拼接 -> 多层MLP -> L2归一化的物品向量
    """

    def __init__(
        self,
        item_id_embedding_dim: int = 32,
        sparse_feature_dims: Optional[Dict[str, Tuple[int, int]]] = None,
        dense_feature_dim: int = 0,
        hidden_units: List[int] = None,
        output_dim: int = 64,
        dropout: float = 0.2
    ) -> None:
        """初始化物品塔

        Args:
            item_id_embedding_dim: 物品ID embedding维度
            sparse_feature_dims: 稀疏特征字典，{特征名: (类别数, embedding_dim)}
            dense_feature_dim: 稠密特征维度
            hidden_units: MLP隐藏层维度列表
            output_dim: 输出向量维度
            dropout: Dropout概率
        """
        super().__init__()

        if hidden_units is None:
            hidden_units = [128, 64]

        self.item_id_embedding = nn.Embedding(1, item_id_embedding_dim)
        self.sparse_embeddings = nn.ModuleDict()
        total_sparse_dim = item_id_embedding_dim

        if sparse_feature_dims:
            for feat_name, (num_classes, emb_dim) in sparse_feature_dims.items():
                self.sparse_embeddings[feat_name] = nn.Embedding(num_classes, emb_dim)
                total_sparse_dim += emb_dim

        self.dense_feature_dim = dense_feature_dim
        input_dim = total_sparse_dim + dense_feature_dim

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_units:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim

    def forward(
        self,
        item_ids: torch.Tensor,
        sparse_features: Optional[Dict[str, torch.Tensor]] = None,
        dense_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """前向传播

        Args:
            item_ids: 物品ID张量，形状(batch_size,)
            sparse_features: 稀疏特征字典
            dense_features: 稠密特征张量

        Returns:
            L2归一化后的物品向量，形状(batch_size, output_dim)
        """
        embeddings = [self.item_id_embedding(item_ids)]

        if sparse_features:
            for feat_name, feat_tensor in sparse_features.items():
                if feat_name in self.sparse_embeddings:
                    embeddings.append(self.sparse_embeddings[feat_name](feat_tensor))

        if dense_features is not None and self.dense_feature_dim > 0:
            embeddings.append(dense_features)

        x = torch.cat(embeddings, dim=1)
        x = self.mlp(x)
        x = F.normalize(x, p=2, dim=1)
        return x

    def set_num_items(self, num_items: int) -> None:
        """设置物品数量（调整embedding层大小）

        Args:
            num_items: 物品总数
        """
        old_emb = self.item_id_embedding
        self.item_id_embedding = nn.Embedding(num_items, old_emb.embedding_dim)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)


class DSSMDataset(Dataset):
    """DSSM训练数据集

    组织用户-物品正样本对用于训练。
    """

    def __init__(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        user_dense_features: Optional[np.ndarray] = None,
        item_dense_features: Optional[np.ndarray] = None
    ) -> None:
        """初始化数据集

        Args:
            user_indices: 用户内部索引数组
            item_indices: 物品内部索引数组（正样本）
            user_dense_features: 用户稠密特征矩阵
            item_dense_features: 物品稠密特征矩阵
        """
        self.user_indices = torch.LongTensor(user_indices)
        self.item_indices = torch.LongTensor(item_indices)
        self.user_dense_features = torch.FloatTensor(user_dense_features) if user_dense_features is not None else None
        self.item_dense_features = torch.FloatTensor(item_dense_features) if item_dense_features is not None else None

    def __len__(self) -> int:
        return len(self.user_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = {
            'user_ids': self.user_indices[idx],
            'item_ids': self.item_indices[idx]
        }
        if self.user_dense_features is not None:
            sample['user_dense'] = self.user_dense_features[idx]
        if self.item_dense_features is not None:
            sample['item_dense'] = self.item_dense_features[idx]
        return sample


class DSSM(BaseRecall):
    """DSSM双塔召回模型

    实现双塔模型的完整功能：训练、物品向量预计算、用户向量计算、向量检索召回。

    Attributes:
        embedding_dim (int): 向量维度
        user_tower (UserTower): 用户塔模型
        item_tower (ItemTower): 物品塔模型
        item_embeddings (np.ndarray): 所有物品的预计算向量，形状(n_items, embedding_dim)
        device (torch.device): 计算设备
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化DSSM模型

        Args:
            config: 配置参数字典，可包含：
                - embedding_dim: 向量维度，默认64
                - user_id_embedding_dim: 用户ID embedding维度，默认32
                - item_id_embedding_dim: 物品ID embedding维度，默认32
                - hidden_units: MLP隐藏层，默认[128, 64]
                - dropout: Dropout率，默认0.2
                - temperature: 温度系数，默认0.05
                - lr: 学习率，默认1e-3
                - weight_decay: 权重衰减，默认1e-5
                - batch_size: 批大小，默认256
                - epochs: 训练轮数，默认10
                - device: 设备配置，默认'auto'
                - action_cols: 行为列名，默认['click']
                - action_weights: 行为权重
        """
        default_config = {
            'embedding_dim': 64,
            'user_id_embedding_dim': 32,
            'item_id_embedding_dim': 32,
            'hidden_units': [128, 64],
            'dropout': 0.2,
            'temperature': 0.05,
            'lr': 1e-3,
            'weight_decay': 1e-5,
            'batch_size': 256,
            'epochs': 10,
            'device': 'auto',
            'action_cols': ['click'],
            'action_weights': {'click': 1.0, 'add_to_cart': 2.0, 'purchase': 3.0}
        }
        if config is not None:
            default_config.update(config)
        super().__init__(default_config)

        self.embedding_dim = self.config['embedding_dim']
        self.device = get_device_from_config(self.config['device'], verbose=False)

        self.user_tower: Optional[UserTower] = None
        self.item_tower: Optional[ItemTower] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.items_df_cache: Optional[pd.DataFrame] = None
        self.user_dense_features_array: Optional[np.ndarray] = None
        self.item_dense_features_array: Optional[np.ndarray] = None

        logger.info(f"DSSM模型初始化完成，设备: {self.device}, 向量维度: {self.embedding_dim}")

    def _init_models(self) -> None:
        """初始化用户塔和物品塔"""
        self.user_tower = UserTower(
            user_id_embedding_dim=self.config['user_id_embedding_dim'],
            sparse_feature_dims=None,
            dense_feature_dim=self._get_dense_feature_dim('user'),
            hidden_units=self.config['hidden_units'],
            output_dim=self.config['embedding_dim'],
            dropout=self.config['dropout']
        )
        self.user_tower.set_num_users(self.n_users)

        self.item_tower = ItemTower(
            item_id_embedding_dim=self.config['item_id_embedding_dim'],
            sparse_feature_dims=None,
            dense_feature_dim=self._get_dense_feature_dim('item'),
            hidden_units=self.config['hidden_units'],
            output_dim=self.config['embedding_dim'],
            dropout=self.config['dropout']
        )
        self.item_tower.set_num_items(self.n_items)

        self.user_tower.to(self.device)
        self.item_tower.to(self.device)

    def _get_dense_feature_dim(self, tower_type: str) -> int:
        """获取稠密特征维度（简化实现，实际可扩展）

        Args:
            tower_type: 'user'或'item'

        Returns:
            稠密特征维度
        """
        return 0

    def _extract_dense_features(self, df: pd.DataFrame, tower_type: str) -> Optional[np.ndarray]:
        """提取稠密特征（简化实现，可根据实际特征扩展）

        Args:
            df: 数据DataFrame
            tower_type: 'user'或'item'

        Returns:
            稠密特征矩阵或None
        """
        return None

    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None
    ) -> 'DSSM':
        """训练DSSM模型

        训练流程：
        1. 构建ID映射
        2. 初始化双塔模型
        3. 构建训练数据集（正样本对）
        4. 使用In-batch负采样训练
        5. 预计算所有物品向量

        Args:
            user_item_df: 用户行为数据
            items_df: 物品元数据
            config: 可选配置参数

        Returns:
            self: 返回自身
        """
        if config is not None:
            self.config.update(config)

        logger.info("开始训练DSSM双塔模型...")

        self._build_id_mappings(user_item_df, items_df)
        self.items_df_cache = items_df

        self._init_models()

        positive_df = user_item_df[user_item_df[self.config['action_cols']].gt(0).any(axis=1)]
        positive_df = positive_df.drop_duplicates(subset=['user_id', 'item_id'])

        user_indices = np.array([self.user_id_map[uid] for uid in positive_df['user_id']])
        item_indices = np.array([self.item_id_map[iid] for iid in positive_df['item_id']])

        self.user_dense_features_array = self._extract_dense_features(positive_df, 'user')
        self.item_dense_features_array = self._extract_dense_features(
            items_df.set_index('item_id').loc[positive_df['item_id']].reset_index(),
            'item'
        )

        dataset = DSSMDataset(user_indices, item_indices,
                            self.user_dense_features_array,
                            self.item_dense_features_array)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            drop_last=True
        )

        self._train(dataloader)

        self._precompute_item_embeddings(items_df)

        self.is_fitted = True
        logger.info("DSSM双塔模型训练完成")
        return self

    def _train(self, dataloader: DataLoader) -> None:
        """模型训练循环

        Args:
            dataloader: 训练数据加载器
        """
        optimizer = torch.optim.AdamW(
            list(self.user_tower.parameters()) + list(self.item_tower.parameters()),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )

        epochs = self.config['epochs']
        temperature = self.config['temperature']

        self.user_tower.train()
        self.item_tower.train()

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                user_ids = batch['user_ids'].to(self.device)
                item_ids = batch['item_ids'].to(self.device)

                user_dense = batch.get('user_dense')
                item_dense = batch.get('item_dense')
                if user_dense is not None:
                    user_dense = user_dense.to(self.device)
                if item_dense is not None:
                    item_dense = item_dense.to(self.device)

                user_emb = self.user_tower(user_ids, dense_features=user_dense)
                item_emb = self.item_tower(item_ids, dense_features=item_dense)

                sim_matrix = torch.matmul(user_emb, item_emb.T) / temperature

                labels = torch.arange(sim_matrix.size(0), device=self.device)
                loss = F.cross_entropy(sim_matrix, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            avg_loss = total_loss / n_batches
            logger.info(f"Epoch {epoch+1}/{epochs}, 平均损失: {avg_loss:.4f}")

    def _precompute_item_embeddings(self, items_df: pd.DataFrame) -> None:
        """预计算所有物品的向量

        训练完成后离线计算所有物品的向量，在线召回时直接使用。

        Args:
            items_df: 物品元数据
        """
        logger.info("预计算所有物品向量...")
        self.item_tower.eval()

        all_item_indices = np.arange(self.n_items)
        item_embeddings = np.zeros((self.n_items, self.embedding_dim), dtype=np.float32)

        batch_size = self.config['batch_size']
        with torch.no_grad():
            for start in range(0, self.n_items, batch_size):
                end = min(start + batch_size, self.n_items)
                batch_indices = torch.LongTensor(all_item_indices[start:end]).to(self.device)
                batch_emb = self.item_tower(batch_indices)
                item_embeddings[start:end] = batch_emb.cpu().numpy()

        self.item_embeddings = item_embeddings
        logger.info(f"物品向量预计算完成，形状: {item_embeddings.shape}")

    def get_user_embedding(self, user_id: Any) -> Optional[np.ndarray]:
        """计算单个用户的向量

        Args:
            user_id: 用户ID

        Returns:
            用户向量，形状(embedding_dim,)，用户不存在返回None
        """
        if user_id not in self.user_id_map:
            return None

        u_idx = self.user_id_map[user_id]
        self.user_tower.eval()
        with torch.no_grad():
            user_tensor = torch.LongTensor([u_idx]).to(self.device)
            user_emb = self.user_tower(user_tensor)
            return user_emb.cpu().numpy().flatten()

    def recall(
        self,
        user_id: Any,
        top_n: int = 100,
        **kwargs: Any
    ) -> List[Tuple[Any, float]]:
        """为指定用户基于向量相似度召回TopN物品

        使用线性扫描计算用户向量与所有物品向量的余弦相似度。
        代码预留FAISS接口位置，大规模场景可替换为FAISS向量检索。

        Args:
            user_id: 用户ID
            top_n: 返回物品数量
            **kwargs: 可选参数：
                - filter_interacted: 是否过滤已交互物品，默认True
                - use_faiss: 是否使用FAISS检索（需安装faiss），默认False

        Returns:
            List[Tuple[item_id, score]]: 召回结果
        """
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练，请先调用fit方法")

        if user_id not in self.user_id_map:
            logger.warning(f"用户{user_id}不在训练集中，返回空列表")
            return []

        user_emb = self.get_user_embedding(user_id)
        if user_emb is None:
            return []

        similarities = self.item_embeddings @ user_emb

        filter_interacted = kwargs.get('filter_interacted', True)
        if filter_interacted and hasattr(self, 'user_interacted_items'):
            u_idx = self.user_id_map[user_id]
            interacted = self.user_interacted_items.get(u_idx, set())
            for i_idx in interacted:
                similarities[i_idx] = -np.inf

        top_n_actual = min(top_n, self.n_items)
        kth = min(top_n_actual - 1, len(similarities) - 1)
        if kth < 0:
            return []
        top_indices = np.argpartition(-similarities, kth)[:top_n_actual]
        top_indices = top_indices[similarities[top_indices] > 0]

        if len(top_indices) == 0:
            return []

        top_scores = similarities[top_indices]
        sorted_order = np.argsort(-top_scores)
        top_indices = top_indices[sorted_order]
        top_scores = top_scores[sorted_order]

        results = []
        for i_idx, score in zip(top_indices, top_scores):
            item_id = self.reverse_item_map[i_idx]
            results.append((item_id, float(score)))

        return results

    def save(self, path: Union[str, Path]) -> None:
        """保存DSSM模型（包含PyTorch模型权重）

        Args:
            path: 保存路径（pickle文件路径，pth文件会自动在同目录生成）
        """
        from pathlib import Path
        import pickle as pkl

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        pth_path = path.parent / (path.stem + '_towers.pth')
        torch.save({
            'user_tower_state_dict': self.user_tower.state_dict(),
            'item_tower_state_dict': self.item_tower.state_dict(),
        }, pth_path)

        save_dict = {
            'config': self.config,
            'is_fitted': self.is_fitted,
            'user_id_map': self.user_id_map,
            'item_id_map': self.item_id_map,
            'reverse_user_map': self.reverse_user_map,
            'reverse_item_map': self.reverse_item_map,
            'n_users': self.n_users,
            'n_items': self.n_items,
            'item_embeddings': self.item_embeddings,
            'pth_path': str(pth_path)
        }

        with open(path, 'wb') as f:
            pkl.dump(save_dict, f)

        logger.info(f"DSSM模型已保存到: {path}（权重文件: {pth_path}）")

    def load(self, path: Union[str, Path]) -> 'DSSM':
        """加载DSSM模型

        Args:
            path: 模型文件路径

        Returns:
            self: 返回自身
        """
        from pathlib import Path
        import pickle as pkl

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, 'rb') as f:
            save_dict = pkl.load(f)

        self.config = save_dict['config']
        self.is_fitted = save_dict['is_fitted']
        self.user_id_map = save_dict['user_id_map']
        self.item_id_map = save_dict['item_id_map']
        self.reverse_user_map = save_dict['reverse_user_map']
        self.reverse_item_map = save_dict['reverse_item_map']
        self.n_users = save_dict['n_users']
        self.n_items = save_dict['n_items']
        self.item_embeddings = save_dict['item_embeddings']
        self.device = get_device_from_config(self.config['device'], verbose=False)

        self._init_models()

        pth_path = save_dict.get('pth_path', str(path.parent / (path.stem + '_towers.pth')))
        if Path(pth_path).exists():
            checkpoint = torch.load(pth_path, map_location=self.device)
            self.user_tower.load_state_dict(checkpoint['user_tower_state_dict'])
            self.item_tower.load_state_dict(checkpoint['item_tower_state_dict'])
            logger.info(f"模型权重已加载: {pth_path}")

        self.user_tower.eval()
        self.item_tower.eval()

        logger.info(f"DSSM模型已从{path}加载完成")
        return self

    def _get_model_params(self) -> Dict[str, Any]:
        """获取非PyTorch模型参数（被save方法覆盖，这里仅作占位）"""
        return {
            'item_embeddings': self.item_embeddings
        }

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置非PyTorch模型参数（被load方法覆盖）"""
        self.item_embeddings = params.get('item_embeddings')
