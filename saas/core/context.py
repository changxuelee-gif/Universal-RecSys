"""租户上下文管理模块

使用contextvars实现异步安全的租户和用户上下文存储，
在请求处理过程中传递当前租户ID和用户ID。
"""

from contextvars import ContextVar
from typing import Optional

# 租户ID上下文变量
_tenant_id_var: ContextVar[Optional[int]] = ContextVar("tenant_id", default=None)

# 用户ID上下文变量
_user_id_var: ContextVar[Optional[int]] = ContextVar("user_id", default=None)


def set_current_tenant(tenant_id: int) -> None:
    """设置当前租户ID

    在请求开始时调用，将租户ID存入上下文。

    Args:
        tenant_id: 租户ID
    """
    _tenant_id_var.set(tenant_id)


def get_current_tenant_id() -> Optional[int]:
    """获取当前租户ID

    Returns:
        当前租户ID，如果未设置则返回None
    """
    return _tenant_id_var.get()


def clear_current_tenant() -> None:
    """清除当前租户ID

    在请求结束时调用，清除上下文中的租户ID。
    """
    _tenant_id_var.set(None)


def set_current_user(user_id: int) -> None:
    """设置当前用户ID

    在用户认证成功后调用，将用户ID存入上下文。

    Args:
        user_id: 用户ID
    """
    _user_id_var.set(user_id)


def get_current_user_id() -> Optional[int]:
    """获取当前用户ID

    Returns:
        当前用户ID，如果未设置则返回None
    """
    return _user_id_var.get()


def clear_current_user() -> None:
    """清除当前用户ID

    在请求结束时调用，清除上下文中的用户ID。
    """
    _user_id_var.set(None)


def clear_all_context() -> None:
    """清除所有上下文变量

    在请求结束时调用，清除租户ID和用户ID。
    """
    clear_current_tenant()
    clear_current_user()
