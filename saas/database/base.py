"""数据库基类模块

提供SQLAlchemy 2.0风格的DeclarativeBase、租户模型基类和基础模型基类。
"""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """SQLAlchemy声明式基类

    所有ORM模型都继承自此基类。
    """
    pass


class BaseModel(Base):
    """基础模型抽象基类

    提供通用的创建时间和更新时间字段，用于不需要租户隔离的表（如tenants表）。

    Attributes:
        created_at: 创建时间
        updated_at: 更新时间
    """

    __abstract__ = True

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        comment="创建时间",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
        comment="更新时间",
    )


class TenantModel(Base):
    """租户模型抽象基类

    提供租户ID、创建时间和更新时间字段，用于需要租户隔离的业务表。
    所有多租户业务表都应继承自此基类，确保数据隔离。

    Attributes:
        tenant_id: 租户ID，外键关联tenants表
        created_at: 创建时间
        updated_at: 更新时间
    """

    __abstract__ = True

    tenant_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("tenants.id"),
        index=True,
        nullable=False,
        comment="租户ID",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
        comment="创建时间",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
        comment="更新时间",
    )
