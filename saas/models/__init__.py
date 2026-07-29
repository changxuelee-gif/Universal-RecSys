"""数据模型模块

包含SQLAlchemy ORM模型定义。
导入所有模型确保Alembic能检测到所有表。
"""

from saas.models.tenant import Tenant
from saas.models.user import User
from saas.models.api_key import ApiKey
from saas.models.scene import Scene
from saas.models.item import Item
from saas.models.c_user import CUser
from saas.models.behavior import Behavior
from saas.models.training_job import TrainingJob
from saas.models.model_version import ModelVersion
from saas.models.api_log import ApiLog

__all__ = [
    "Tenant",
    "User",
    "ApiKey",
    "Scene",
    "Item",
    "CUser",
    "Behavior",
    "TrainingJob",
    "ModelVersion",
    "ApiLog",
]
