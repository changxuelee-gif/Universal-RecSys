"""SaaS配置管理模块

使用pydantic-settings从.env文件加载配置，提供类型安全的配置访问。
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """SaaS应用配置类

    从.env文件或环境变量读取配置项，所有配置项都有类型注解和默认值。

    Attributes:
        DATABASE_URL: 数据库连接URL
        JWT_SECRET_KEY: JWT签名密钥
        JWT_ALGORITHM: JWT签名算法
        JWT_ACCESS_TOKEN_EXPIRE_MINUTES: Access Token过期时间（分钟）
        JWT_REFRESH_TOKEN_EXPIRE_DAYS: Refresh Token过期时间（天）
        ADMIN_EMAIL: 初始管理员邮箱
        ADMIN_PASSWORD: 初始管理员密码
        DEBUG: 调试模式
        API_V1_PREFIX: API v1前缀路径
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql+asyncpg://neondb_owner:npg_G0OiW9KZNoVa@ep-snowy-art-ax8zq6po-pooler.c-4.us-east-2.aws.neon.tech/neondb?sslmode=require"
    JWT_SECRET_KEY: str = "change-me-to-a-random-secret-key-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    ADMIN_EMAIL: str = "admin@recsys.local"
    ADMIN_PASSWORD: str = "admin123456"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"


settings = Settings()
