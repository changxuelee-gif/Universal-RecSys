"""安全认证模块

提供密码哈希、JWT令牌管理、API Key生成验证等安全功能。
使用bcrypt进行密码哈希，jose进行JWT处理，secrets生成安全随机字符串。
"""

import secrets
import string
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple

from jose import JWTError, jwt
from passlib.context import CryptContext

from saas.core.config import settings

# 密码哈希上下文，使用bcrypt算法，rounds设为12
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=12,
)

# API Key前缀
API_KEY_PREFIX = "rec_"

# API Key随机部分长度
API_KEY_LENGTH = 32


def hash_password(password: str) -> str:
    """哈希密码

    使用bcrypt算法对明文密码进行哈希。

    Args:
        password: 明文密码

    Returns:
        哈希后的密码字符串
    """
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """验证密码

    验证明文密码与哈希密码是否匹配。

    Args:
        plain_password: 明文密码
        hashed_password: 哈希后的密码

    Returns:
        密码匹配返回True，否则返回False
    """
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(
    data: dict,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """创建JWT访问令牌

    Args:
        data: 要编码到令牌中的数据
        expires_delta: 过期时间增量，默认为配置中的JWT_ACCESS_TOKEN_EXPIRE_MINUTES

    Returns:
        编码后的JWT令牌字符串
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES
        )
    to_encode.update({"exp": expire, "type": "access"})
    encoded_jwt = jwt.encode(
        to_encode,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded_jwt


def create_refresh_token(data: dict) -> str:
    """创建JWT刷新令牌

    Args:
        data: 要编码到令牌中的数据

    Returns:
        编码后的JWT刷新令牌字符串
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(
        days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS
    )
    to_encode.update({"exp": expire, "type": "refresh"})
    encoded_jwt = jwt.encode(
        to_encode,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return encoded_jwt


def decode_token(token: str) -> Optional[dict]:
    """解码并验证JWT令牌

    Args:
        token: JWT令牌字符串

    Returns:
        解码后的令牌数据，如果验证失败返回None
    """
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
        return payload
    except JWTError:
        return None


def _generate_random_string(length: int) -> str:
    """生成安全随机字符串

    使用secrets模块生成加密安全的随机字符串。

    Args:
        length: 字符串长度

    Returns:
        随机字符串，包含字母和数字
    """
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def generate_api_key() -> Tuple[str, str]:
    """生成新的API Key

    生成格式为rec_前缀 + 32位随机字符串的API Key。
    返回明文key和哈希后的key，明文key只在生成时返回一次。

    Returns:
        (明文API Key, 哈希后的API Key)
    """
    random_part = _generate_random_string(API_KEY_LENGTH)
    plain_key = f"{API_KEY_PREFIX}{random_part}"
    key_hash = hash_api_key(plain_key)
    return plain_key, key_hash


def hash_api_key(plain_key: str) -> str:
    """哈希API Key

    使用bcrypt对API Key进行哈希存储。

    Args:
        plain_key: 明文API Key

    Returns:
        哈希后的API Key
    """
    return hash_password(plain_key)


def verify_api_key(plain_key: str, hashed_key: str) -> bool:
    """验证API Key

    Args:
        plain_key: 待验证的明文API Key
        hashed_key: 数据库中存储的哈希API Key

    Returns:
        验证通过返回True，否则返回False
    """
    return verify_password(plain_key, hashed_key)
