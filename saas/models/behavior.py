"""行为模型

定义用户行为表结构，存储用户与物品的交互行为数据。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, text
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class Behavior(TenantModel):
    """行为模型

    记录用户对物品的各种交互行为，如浏览、点击、点赞、购买、评分等。
    这些数据用于模型训练和推荐计算。

    Attributes:
        id: 主键ID
        scene_id: 所属场景ID
        user_id: C端用户ID
        item_id: 物品ID
        behavior_type: 行为类型，view/click/like/purchase/rating等
        timestamp: 行为发生时间
        context: 上下文信息（设备、位置等）
        weight: 行为权重
        rating: 评分值（评分类型行为）
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "behaviors"
    __table_args__ = (
        Index("ix_behavior_tenant_scene_user_time", "tenant_id", "scene_id", "user_id", text("timestamp DESC")),
        Index("ix_behavior_tenant_scene_item_time", "tenant_id", "scene_id", "item_id", text("timestamp DESC")),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    scene_id: Mapped[int] = mapped_column(Integer, ForeignKey("scenes.id"), index=True, nullable=False, comment="场景ID")
    user_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False, comment="C端用户ID")
    item_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False, comment="物品ID")
    behavior_type: Mapped[str] = mapped_column(String(30), index=True, nullable=False, comment="行为类型")
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, index=True, default=datetime.utcnow, comment="行为时间"
    )
    context: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="上下文信息")
    weight: Mapped[float] = mapped_column(Float, default=1.0, server_default="1.0", comment="行为权重")
    rating: Mapped[Optional[float]] = mapped_column(Float, comment="评分值")
