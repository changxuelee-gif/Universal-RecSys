"""召回基类模块

定义所有召回策略的统一抽象基类，规范召回接口。

召回（Recall）是推荐系统的第一阶段，负责从海量物品池中快速筛选出
数百个用户可能感兴趣的候选物品，为后续的精排阶段提供输入。

召回的核心特点：
- 快速：要求低延迟，通常在毫秒级完成
- 高覆盖：尽量不遗漏用户可能感兴趣的物品
- 多路：通常融合多种召回策略，互补优势
- 多样性：保证召回结果的多样性，避免信息茧房

本模块定义的BaseRecall基类提供统一接口，便于后续扩展不同的召回策略，
如协同过滤（UserCF/ItemCF）、热度召回、向量召回（DSSM/YoutubeDNN）等。
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..utils import get_logger

logger = get_logger(__name__)


class BaseRecall(ABC):
    """召回策略抽象基类

    所有召回策略都必须继承此类，并实现fit、recall、save、load方法。
    提供统一的接口规范，确保不同召回策略可以互换使用和组合。

    设计原则：
    1. 单一职责：每个召回策略只负责一种召回逻辑
    2. 接口统一：所有召回策略使用相同的fit/recall接口
    3. 可持久化：支持模型保存和加载，便于线上部署
    4. 可配置：通过config字典灵活配置参数

    Attributes:
        config (Dict[str, Any]): 召回配置参数
        is_fitted (bool): 模型是否已训练/拟合
        user_id_map (Dict[Any, int]): 用户ID到内部索引的映射
        item_id_map (Dict[Any, int]): 物品ID到内部索引的映射
        reverse_user_map (Dict[int, Any]): 内部索引到用户ID的映射
        reverse_item_map (Dict[int, Any]): 内部索引到物品ID的映射
        n_users (int): 用户数量
        n_items (int): 物品数量
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """初始化召回基类

        Args:
            config: 配置参数字典，不同召回策略可使用不同的配置项
        """
        self.config: Dict[str, Any] = config or {}
        self.is_fitted: bool = False

        self.user_id_map: Dict[Any, int] = {}
        self.item_id_map: Dict[Any, int] = {}
        self.reverse_user_map: Dict[int, Any] = {}
        self.reverse_item_map: Dict[int, Any] = {}
        self.n_users: int = 0
        self.n_items: int = 0

        logger.debug(f"初始化召回策略: {self.__class__.__name__}")

    def _build_id_mappings(self, user_item_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        """构建用户和物品ID到内部索引的映射

        将原始用户ID和物品ID映射为连续的整数索引，便于矩阵运算。
        同时保存反向映射，用于将内部索引转换回原始ID。

        Args:
            user_item_df: 用户行为数据，包含user_id、item_id列
            items_df: 物品元数据，包含item_id列
        """
        all_user_ids = sorted(user_item_df['user_id'].unique())
        all_item_ids = sorted(items_df['item_id'].unique())

        for idx, uid in enumerate(all_user_ids):
            self.user_id_map[uid] = idx
            self.reverse_user_map[idx] = uid

        for idx, iid in enumerate(all_item_ids):
            self.item_id_map[iid] = idx
            self.reverse_item_map[idx] = iid

        self.n_users = len(all_user_ids)
        self.n_items = len(all_item_ids)

        logger.info(f"ID映射构建完成: {self.n_users}个用户, {self.n_items}个物品")

    def _build_interaction_matrix(
        self,
        user_item_df: pd.DataFrame,
        action_cols: Optional[List[str]] = None,
        action_weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """构建用户-物品交互矩阵

        根据用户行为数据构建稀疏或稠密的交互矩阵，矩阵元素值表示
        用户对物品的偏好程度（如隐式反馈为0/1，显式反馈为评分值）。

        支持多种行为类型的加权组合，例如：
        - 点击(click)权重1.0
        - 加购(add_to_cart)权重2.0
        - 购买(purchase)权重3.0

        Args:
            user_item_df: 用户行为数据
            action_cols: 行为列名列表，默认为['click']
            action_weights: 各行为类型的权重字典，默认权重为1.0

        Returns:
            形状为(n_users, n_items)的交互矩阵，值为用户对物品的偏好分数
        """
        if action_cols is None:
            action_cols = ['click']
        if action_weights is None:
            action_weights = {col: 1.0 for col in action_cols}

        interaction_matrix = np.zeros((self.n_users, self.n_items), dtype=np.float32)

        for _, row in user_item_df.iterrows():
            uid = row['user_id']
            iid = row['item_id']
            if uid in self.user_id_map and iid in self.item_id_map:
                u_idx = self.user_id_map[uid]
                i_idx = self.item_id_map[iid]
                score = 0.0
                for col in action_cols:
                    if col in row and row[col] > 0:
                        score += action_weights.get(col, 1.0)
                if score > 0:
                    interaction_matrix[u_idx, i_idx] = max(interaction_matrix[u_idx, i_idx], score)

        logger.info(f"交互矩阵构建完成，非零元素数: {np.count_nonzero(interaction_matrix)}")
        return interaction_matrix

    @abstractmethod
    def fit(
        self,
        user_item_df: pd.DataFrame,
        items_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None
    ) -> 'BaseRecall':
        """训练/拟合召回模型

        根据用户行为数据和物品元数据训练召回模型。
        不同的召回策略有不同的训练逻辑：
        - UserCF/ItemCF: 计算相似度矩阵
        - 热度召回: 统计物品热度分数
        - DSSM: 训练双塔神经网络

        Args:
            user_item_df: 用户行为数据DataFrame，必须包含user_id、item_id列，
                         以及行为相关列（click/purchase等）
            items_df: 物品元数据DataFrame，必须包含item_id列，可包含其他特征
            config: 可选的额外配置参数，会覆盖初始化时的config

        Returns:
            self: 返回自身，支持链式调用
        """
        pass

    @abstractmethod
    def recall(
        self,
        user_id: Any,
        top_n: int = 100,
        **kwargs: Any
    ) -> List[Tuple[Any, float]]:
        """为指定用户召回TopN物品

        这是召回阶段的核心接口，根据用户ID返回可能感兴趣的物品列表。
        返回结果为(item_id, score)元组列表，按score降序排列。

        Args:
            user_id: 用户ID
            top_n: 返回的召回物品数量，默认100
            **kwargs: 其他可选参数，如：
                - filter_interacted: 是否过滤用户已交互物品，默认True
                - interacted_items: 用户已交互物品集合，用于过滤

        Returns:
            List[Tuple[item_id, score]]: 召回结果列表，每个元素为(物品ID, 相似度/得分)元组，
                                         按得分降序排列
        """
        pass

    def batch_recall(
        self,
        user_ids: List[Any],
        top_n: int = 100,
        **kwargs: Any
    ) -> Dict[Any, List[Tuple[Any, float]]]:
        """批量为多个用户召回物品

        默认实现为循环调用recall方法，子类可覆盖此方法实现更高效的批量召回。

        Args:
            user_ids: 用户ID列表
            top_n: 每个用户返回的召回数量
            **kwargs: 传递给recall方法的参数

        Returns:
            Dict[user_id, List[Tuple[item_id, score]]]: 用户ID到召回结果的映射字典
        """
        results = {}
        for user_id in user_ids:
            try:
                results[user_id] = self.recall(user_id, top_n=top_n, **kwargs)
            except Exception as e:
                logger.warning(f"用户{user_id}召回失败: {e}")
                results[user_id] = []
        return results

    def save(self, path: Union[str, Path]) -> None:
        """保存召回模型到磁盘

        使用pickle序列化模型对象到指定路径。
        PyTorch模型部分应使用torch.save单独保存。

        Args:
            path: 模型保存路径，可以是字符串或Path对象
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'config': self.config,
            'is_fitted': self.is_fitted,
            'user_id_map': self.user_id_map,
            'item_id_map': self.item_id_map,
            'reverse_user_map': self.reverse_user_map,
            'reverse_item_map': self.reverse_item_map,
            'n_users': self.n_users,
            'n_items': self.n_items,
            'model_params': self._get_model_params()
        }

        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

        logger.info(f"模型已保存到: {path}")

    def load(self, path: Union[str, Path]) -> 'BaseRecall':
        """从磁盘加载召回模型

        从pickle文件加载模型参数，恢复模型状态。

        Args:
            path: 模型文件路径

        Returns:
            self: 返回自身，支持链式调用

        Raises:
            FileNotFoundError: 模型文件不存在时抛出
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, 'rb') as f:
            save_dict = pickle.load(f)

        self.config = save_dict['config']
        self.is_fitted = save_dict['is_fitted']
        self.user_id_map = save_dict['user_id_map']
        self.item_id_map = save_dict['item_id_map']
        self.reverse_user_map = save_dict['reverse_user_map']
        self.reverse_item_map = save_dict['reverse_item_map']
        self.n_users = save_dict['n_users']
        self.n_items = save_dict['n_items']
        self._set_model_params(save_dict['model_params'])

        logger.info(f"模型已从{path}加载完成")
        return self

    def _get_model_params(self) -> Dict[str, Any]:
        """获取模型需要保存的参数

        子类应覆盖此方法，返回需要持久化的模型参数字典。
        基类实现返回空字典，子类必须实现此方法以保存特定模型参数。

        Returns:
            模型参数字典
        """
        return {}

    def _set_model_params(self, params: Dict[str, Any]) -> None:
        """设置加载的模型参数

        子类应覆盖此方法，从加载的参数字典中恢复模型状态。
        基类实现为空操作，子类必须实现此方法以加载特定模型参数。

        Args:
            params: 模型参数字典
        """
        pass

    def _get_user_interacted_items(self, user_id: Any, user_item_df: Optional[pd.DataFrame] = None) -> set:
        """获取用户已交互过的物品集合

        用于召回时过滤已交互物品，避免重复推荐。

        Args:
            user_id: 用户ID
            user_item_df: 用户行为数据（可选，如未提供则从内部存储获取）

        Returns:
            用户已交互物品ID的集合
        """
        if user_item_df is not None:
            interacted = set(user_item_df[user_item_df['user_id'] == user_id]['item_id'].unique())
            return interacted
        return set()

    def __repr__(self) -> str:
        """返回模型的字符串表示"""
        status = "已训练" if self.is_fitted else "未训练"
        return f"{self.__class__.__name__}(status={status}, n_users={self.n_users}, n_items={self.n_items})"
