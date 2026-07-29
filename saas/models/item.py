"""物品模型

定义推荐物品表结构，存储被推荐的物品数据。
"""

from typing import Optional

from sqlalchemy import ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class Item(TenantModel):
    """物品模型

    代表可被推荐的物品，如商品、文章、视频等。

    Attributes:
        id: 主键ID
        scene_id: 所属场景ID
        item_id: 物品ID（租户内唯一）
        title: 物品标题
        description: 物品描述
        category: 物品分类
        tags: 标签列表
        features: 自定义特征JSON
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "items"
    __table_args__ = (
        UniqueConstraint("tenant_id", "scene_id", "item_id", name="uq_item_tenant_scene_itemid"),
        Index("ix_item_tenant_scene_category", "tenant_id", "scene_id", "category"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    scene_id: Mapped[int] = mapped_column(Integer, ForeignKey("scenes.id"), index=True, nullable=False, comment="场景ID")
    item_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False, comment="物品ID")
    title: Mapped[str] = mapped_column(String(500), nullable=False, comment="物品标题")
    description: Mapped[Optional[str]] = mapped_column(Text, comment="物品描述")
    category: Mapped[Optional[str]] = mapped_column(String(100), index=True, comment="物品分类")
    tags: Mapped[Optional[list]] = mapped_column(JSON, default=list, comment="标签列表")
    features: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="自定义特征")
