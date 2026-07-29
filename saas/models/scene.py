"""场景模型

定义推荐场景表结构，每个场景代表一个独立的推荐业务场景。
"""

from typing import Optional

from sqlalchemy import Boolean, JSON, String, UniqueConstraint, Integer
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class Scene(TenantModel):
    """场景模型

    代表一个推荐场景，如电商首页推荐、新闻信息流推荐等。
    每个场景有独立的物品库、用户行为数据和模型版本。

    Attributes:
        id: 主键ID
        name: 场景名称
        slug: 场景标识，租户内唯一
        description: 场景描述
        scene_type: 场景类型，ecommerce/news/video/custom
        status: 场景状态
        item_fields_config: 物品字段配置
        user_fields_config: 用户字段配置
        behavior_weights: 行为权重配置
        config: 其他配置
        is_deleted: 是否删除（软删除）
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "scenes"
    __table_args__ = (
        UniqueConstraint("tenant_id", "slug", name="uq_scene_tenant_slug"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    name: Mapped[str] = mapped_column(String(100), nullable=False, comment="场景名称")
    slug: Mapped[str] = mapped_column(String(50), index=True, nullable=False, comment="场景标识")
    description: Mapped[Optional[str]] = mapped_column(String(500), comment="场景描述")
    scene_type: Mapped[str] = mapped_column(String(30), default="custom", server_default="custom", comment="场景类型")
    status: Mapped[str] = mapped_column(
        String(20), default="initializing", server_default="initializing", comment="场景状态"
    )
    item_fields_config: Mapped[Optional[dict]] = mapped_column(JSON, comment="物品字段配置")
    user_fields_config: Mapped[Optional[dict]] = mapped_column(JSON, comment="用户字段配置")
    behavior_weights: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="行为权重")
    config: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="其他配置")
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", comment="是否删除")
