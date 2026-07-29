"""平台用户模型

定义平台管理用户表结构。
"""

from typing import Optional

from sqlalchemy import Boolean, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import BaseModel


class User(BaseModel):
    """平台用户模型

    代表平台管理用户，属于某个租户，拥有不同角色权限。

    Attributes:
        id: 主键ID
        email: 邮箱，唯一
        password_hash: 密码哈希
        nickname: 昵称
        is_active: 是否激活
        is_verified: 是否已验证
        role: 角色，admin/tenant_admin
        tenant_id: 所属租户ID
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False, comment="邮箱")
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False, comment="密码哈希")
    nickname: Mapped[Optional[str]] = mapped_column(String(50), comment="昵称")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true", comment="是否激活")
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", comment="是否已验证")
    role: Mapped[str] = mapped_column(String(20), default="tenant_admin", server_default="tenant_admin", comment="角色")
    tenant_id: Mapped[int] = mapped_column(Integer, ForeignKey("tenants.id"), index=True, nullable=False, comment="租户ID")
