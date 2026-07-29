"""API调用日志模型

定义API调用日志表结构，记录所有API请求。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import Base


class ApiLog(Base):
    """API调用日志模型

    记录所有API调用的详细信息，用于审计、监控和配额统计。
    注意：此表不继承TenantModel，不使用updated_at字段，因为是日志表。

    Attributes:
        id: 主键ID（BigInteger，因为数据量大）
        api_key_id: 使用的API Key ID
        scene_id: 场景ID
        endpoint: 请求的API端点
        request_params: 请求参数
        response_code: 响应状态码
        response_time_ms: 响应时间（毫秒）
        ip_address: 客户端IP
        user_agent: 客户端User-Agent
        tenant_id: 租户ID
        created_at: 创建时间（日志产生时间）
    """

    __tablename__ = "api_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True, comment="主键ID")
    api_key_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("api_keys.id"), index=True, comment="API Key ID"
    )
    scene_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("scenes.id"), index=True, comment="场景ID"
    )
    endpoint: Mapped[str] = mapped_column(String(200), nullable=False, comment="API端点")
    request_params: Mapped[Optional[dict]] = mapped_column(JSON, comment="请求参数")
    response_code: Mapped[int] = mapped_column(Integer, default=200, server_default="200", comment="响应状态码")
    response_time_ms: Mapped[float] = mapped_column(Float, default=0.0, server_default="0.0", comment="响应时间(ms)")
    ip_address: Mapped[Optional[str]] = mapped_column(String(50), comment="客户端IP")
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), comment="User-Agent")
    tenant_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("tenants.id"), index=True, nullable=False, comment="租户ID"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        index=True,
        nullable=False,
        default=datetime.utcnow,
        comment="创建时间",
    )
