#!/bin/bash
set -e

echo "=========================================="
echo "千寻 (QianXun) 推荐云平台启动中..."
echo "=========================================="

# 等待数据库就绪（如果需要）
if [ -n "$DATABASE_URL" ]; then
    echo "等待数据库连接..."
    max_retries=30
    retry_count=0
    while [ $retry_count -lt $max_retries ]; do
        python -c "
import asyncio
from saas.database.session import engine
async def check():
    try:
        async with engine.connect() as conn:
            await conn.execute(__import__('sqlalchemy').text('SELECT 1'))
        print('Database connected!')
        return True
    except Exception as e:
        print(f'Database not ready: {e}')
        return False
import sys
sys.exit(0 if asyncio.run(check()) else 1)
" && break
        retry_count=$((retry_count + 1))
        echo "重试 $retry_count/$max_retries..."
        sleep 2
    done
fi

# 执行数据库迁移
echo "执行数据库迁移..."
alembic upgrade head || {
    echo "警告: 数据库迁移失败，继续启动..."
}

# 初始化数据库（创建Demo租户和admin用户）
echo "初始化数据..."
python -m saas.database.init_db || {
    echo "警告: 数据初始化可能已存在，继续启动..."
}

echo "=========================================="
echo "启动推荐服务..."
echo "=========================================="

# 执行传入的命令（gunicorn）
exec "$@"
