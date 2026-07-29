"""模型版本模型

定义模型版本表结构，管理训练好的模型版本。
"""

from typing import Optional

from sqlalchemy import Boolean, ForeignKey, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from saas.database.base import TenantModel


class ModelVersion(TenantModel):
    """模型版本模型

    管理训练完成的模型版本，支持版本切换和回滚。

    Attributes:
        id: 主键ID
        scene_id: 所属场景ID
        version: 版本号
        file_path: 模型文件路径
        algorithm_type: 算法类型
        metrics: 评估指标
        is_active: 是否可回滚
        is_current: 是否当前线上版本
        training_job_id: 关联的训练任务ID
        tenant_id: 租户ID（继承自TenantModel）
    """

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("tenant_id", "scene_id", "version", name="uq_model_tenant_scene_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    scene_id: Mapped[int] = mapped_column(Integer, ForeignKey("scenes.id"), index=True, nullable=False, comment="场景ID")
    version: Mapped[str] = mapped_column(String(50), nullable=False, comment="版本号")
    file_path: Mapped[str] = mapped_column(String(500), nullable=False, comment="模型文件路径")
    algorithm_type: Mapped[str] = mapped_column(
        String(50), default="deepfm", server_default="deepfm", comment="算法类型"
    )
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, comment="评估指标")
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", comment="是否可回滚")
    is_current: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false", comment="是否当前线上版本")
    training_job_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("training_jobs.id"), comment="训练任务ID"
    )
