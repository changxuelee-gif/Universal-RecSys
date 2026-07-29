"""API Key模型

定义API密钥表结构，用于API访问认证。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class ApiKey(TenantModel):
    """API Key模型

    用于API调用认证的密钥，每个租户可以有多个API Key。

    Attributes:
        id: 主键ID
        name: 密钥名称
        key_hash: 密钥完整哈希
        key_prefix: 密钥前8位用于展示
        is_active: 是否激活
        last_used_at: 最后使用时间
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    name: Mapped[str] = mapped_column(String(100), nullable=False, comment="密钥名称")
    key_hash: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, comment="密钥完整哈希")
    key_prefix: Mapped[str] = mapped_column(String(12), index=True, comment="密钥前缀")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true", comment="是否激活")
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime, comment="最后使用时间")
