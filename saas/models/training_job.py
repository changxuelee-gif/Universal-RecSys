"""训练任务模型

定义模型训练任务表结构，跟踪模型训练过程。
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class TrainingJob(TenantModel):
    """训练任务模型

    记录一次模型训练任务的完整生命周期，包括配置、状态、指标和日志。

    Attributes:
        id: 主键ID
        scene_id: 所属场景ID
        model_version: 模型版本号
        status: 任务状态
        algorithm_type: 算法类型
        config: 训练配置
        metrics: 评估指标
        training_log: 训练日志
        error_message: 错误信息
        started_at: 开始时间
        completed_at: 完成时间
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "training_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    scene_id: Mapped[int] = mapped_column(Integer, ForeignKey("scenes.id"), index=True, nullable=False, comment="场景ID")
    model_version: Mapped[str] = mapped_column(String(50), nullable=False, comment="模型版本号")
    status: Mapped[str] = mapped_column(String(20), default="pending", server_default="pending", comment="任务状态")
    algorithm_type: Mapped[str] = mapped_column(
        String(50), default="deepfm", server_default="deepfm", comment="算法类型"
    )
    config: Mapped[Optional[dict]] = mapped_column(JSON, default=dict, comment="训练配置")
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, comment="评估指标")
    training_log: Mapped[Optional[str]] = mapped_column(Text, comment="训练日志")
    error_message: Mapped[Optional[str]] = mapped_column(Text, comment="错误信息")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, comment="开始时间")
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, comment="完成时间")
