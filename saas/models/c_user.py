"""C端用户模型

定义C端（终端）用户表结构，存储推荐服务的终端用户数据。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class CUser(TenantModel):
    """C端用户模型

    代表使用推荐服务的终端用户，如电商买家、新闻读者等。
    与平台管理User表不同，CUser是业务层面的用户。

    Attributes:
        id: 主键ID
        scene_id: 所属场景ID
        user_id: C端用户ID（租户内唯一）
        profile: 用户画像/特征
        registered_at: 注册时间
        last_active_at: 最后活跃时间
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "c_users"
    __table_args__ = (
        UniqueConstraint("tenant_id", "scene_id", "user_id", name="uq_cuser_tenant_scene_userid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    scene_id: Mapped[int] = mapped_column(Integer, ForeignKey("scenes.id"), index=True, nullable=False, comment="场景ID")
    user_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False, comment="C端用户ID")
    profile: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="用户画像")
    registered_at: Mapped[Optional[datetime]] = mapped_column(DateTime, comment="注册时间")
    last_active_at: Mapped[Optional[datetime]] = mapped_column(DateTime, comment="最后活跃时间")
