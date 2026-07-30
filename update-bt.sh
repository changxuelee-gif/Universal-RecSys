#!/bin/bash
set -e

# 千寻 (QianXun) 宝塔面板更新部署脚本
# 代码更新后执行: ./update-bt.sh

echo "=========================================="
echo "  千寻 (QianXun) - 宝塔面板更新部署"
echo "=========================================="

if docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
else
    COMPOSE_CMD="docker-compose"
fi

echo "1. 拉取最新代码..."
# git pull  # 如果使用git，请取消注释

echo "2. 停止旧服务..."
$COMPOSE_CMD down

echo "3. 重新构建镜像..."
$COMPOSE_CMD build --no-cache

echo "4. 启动新服务..."
$COMPOSE_CMD up -d

echo "5. 等待服务启动..."
sleep 15

# 健康检查
if curl -sf http://127.0.0.1:8000/api/v1/health > /dev/null; then
    echo ""
    echo "=========================================="
    echo -e "\033[0;32m  更新完成！服务运行正常 ✓\033[0m"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo -e "\033[0;31m  服务可能启动中，请稍后查看日志\033[0m"
    echo "  查看日志: $COMPOSE_CMD logs -f api"
    echo "=========================================="
fi

echo ""
echo "查看日志: $COMPOSE_CMD logs -f api"
echo ""
