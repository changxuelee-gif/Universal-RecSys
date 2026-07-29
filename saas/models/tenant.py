"""租户模型

定义租户表结构，用于多租户数据隔离。
"""

from typing import Optional

from sqlalchemy import Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import BaseModel


class Tenant(BaseModel):
    """租户模型

    代表一个独立的租户/组织，拥有自己的用户、场景、数据等资源。

    Attributes:
        id: 主键ID
        name: 租户名称
        slug: URL友好标识，唯一
        status: 状态，active/disabled
        quota_daily_calls: 日调用配额
        config: 扩展配置JSON
    """

    __tablename__ = "tenants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    name: Mapped[str] = mapped_column(String(100), nullable=False, comment="租户名称")
    slug: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False, comment="URL友好标识")
    status: Mapped[str] = mapped_column(String(20), default="active", server_default="active", comment="状态")
    quota_daily_calls: Mapped[int] = mapped_column(Integer, default=10000, server_default="10000", comment="日调用配额")
    config: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="扩展配置")
