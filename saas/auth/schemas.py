"""认证模块Pydantic模型

定义认证相关的请求和响应数据模型，包含字段验证规则。
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


class MessageResponse(BaseModel):
    """统一消息响应模型"""
    code: int = Field(default=0, description="响应码，0表示成功")
    message: str = Field(default="success", description="响应消息")
    data: Any = Field(default=None, description="响应数据")


class UserRegisterRequest(BaseModel):
    """用户注册请求模型"""
    email: EmailStr = Field(..., description="邮箱地址")
    password: str = Field(
        ...,
        min_length=8,
        description="密码，至少8位，包含字母和数字"
    )
    tenant_name: str = Field(..., min_length=2, description="租户名称")

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        """验证密码强度：至少8位，包含字母和数字"""
        import re
        if not re.match(r"^(?=.*[A-Za-z])(?=.*\d)", v):
            raise ValueError("密码必须包含至少一个字母和一个数字")
        return v


class UserLoginRequest(BaseModel):
    """用户登录请求模型"""
    email: EmailStr = Field(..., description="邮箱地址")
    password: str = Field(..., description="密码")


class TokenResponse(BaseModel):
    """Token响应模型"""
    access_token: str = Field(..., description="访问令牌")
    refresh_token: str = Field(..., description="刷新令牌")
    token_type: str = Field(default="bearer", description="令牌类型")
    expires_in: int = Field(..., description="访问令牌过期时间（秒）")


class RefreshTokenRequest(BaseModel):
    """刷新Token请求模型"""
    refresh_token: str = Field(..., description="刷新令牌")


class UserResponse(BaseModel):
    """用户信息响应模型"""
    id: int = Field(..., description="用户ID")
    email: EmailStr = Field(..., description="邮箱")
    nickname: Optional[str] = Field(None, description="昵称")
    role: str = Field(..., description="角色")
    tenant_id: int = Field(..., description="租户ID")
    is_active: bool = Field(..., description="是否激活")
    is_verified: bool = Field(..., description="是否已验证")
    created_at: datetime = Field(..., description="创建时间")

    model_config = {"from_attributes": True}


class ChangePasswordRequest(BaseModel):
    """修改密码请求模型"""
    old_password: str = Field(..., description="旧密码")
    new_password: str = Field(
        ...,
        min_length=8,
        description="新密码，至少8位"
    )

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        """验证新密码强度"""
        import re
        if not re.match(r"^(?=.*[A-Za-z])(?=.*\d)", v):
            raise ValueError("新密码必须包含至少一个字母和一个数字")
        return v


class ApiKeyCreateRequest(BaseModel):
    """创建API Key请求模型"""
    name: str = Field(..., description="密钥名称")


class ApiKeyResponse(BaseModel):
    """API Key响应模型"""
    id: int = Field(..., description="密钥ID")
    name: str = Field(..., description="密钥名称")
    key_prefix: str = Field(..., description="密钥前缀")
    is_active: bool = Field(..., description="是否激活")
    created_at: datetime = Field(..., description="创建时间")
    last_used_at: Optional[datetime] = Field(None, description="最后使用时间")
    plain_key: Optional[str] = Field(
        None,
        description="明文密钥，仅创建时返回一次"
    )

    model_config = {"from_attributes": True}
