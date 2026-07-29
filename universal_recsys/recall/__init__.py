"""召回模块

提供多路召回策略，从全量物品库中快速筛选候选集：
- 协同过滤召回：ItemCF、UserCF
- 向量召回：DSSM双塔深度语义向量召回
- 热门召回：全局热度召回，支持时间衰减
- 召回工厂：统一管理多路召回策略的创建、训练和预测
- 多路融合：多路召回结果去重、加权、排序融合

召回融合：支持加权融合、RRF倒数排序融合等策略
"""

from .base_recall import BaseRecall
from .user_cf import UserCF
from .item_cf import ItemCF
from .hot_recall import HotRecall
from .dssm import DSSM, UserTower, ItemTower
from .recall_factory import RecallFactory
from .multi_recall import MultiRecall, MultiRecallResult

__all__ = [
    'BaseRecall',
    'UserCF',
    'ItemCF',
    'HotRecall',
    'DSSM',
    'UserTower',
    'ItemTower',
    'RecallFactory',
    'MultiRecall',
    'MultiRecallResult',
]
