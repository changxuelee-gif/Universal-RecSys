#!/bin/bash
set -e

# 千寻 (QianXun) 阿里云部署脚本
# 使用方法: chmod +x deploy.sh && ./deploy.sh

echo "=========================================="
echo "  千寻 (QianXun) 推荐云平台 - 阿里云部署"
echo "=========================================="

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 检查Docker是否安装
check_docker() {
    log_info "检查Docker环境..."
    if ! command -v docker &> /dev/null; then
        log_warn "Docker未安装，开始安装..."
        curl -fsSL https://get.docker.com | bash
        systemctl enable docker
        systemctl start docker
        log_info "Docker安装完成"
    else
        log_info "Docker已安装: $(docker --version)"
    fi

    if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
        log_warn "Docker Compose未安装，开始安装..."
        # 安装Docker Compose v2插件
        apt-get update && apt-get install -y docker-compose-plugin || \
        curl -SL https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64 -o /usr/local/bin/docker-compose
        chmod +x /usr/local/bin/docker-compose
        log_info "Docker Compose安装完成"
    fi
}

# 创建必要目录
create_dirs() {
    log_info "创建必要目录..."
    mkdir -p logs saved_models data saas_data evaluation_output
    mkdir -p deploy/nginx/ssl deploy/nginx/logs
}

# 初始化环境配置
init_env() {
    if [ ! -f .env ]; then
        if [ -f .env.production ]; then
            log_info "从.env.production创建.env配置..."
            cp .env.production .env
            
            # 生成JWT密钥
            JWT_SECRET=$(openssl rand -hex 32)
            if [[ "$OSTYPE" == "darwin"* ]]; then
                sed -i '' "s/change-me-to-a-strong-random-secret-key-please-use-openssl/$JWT_SECRET/" .env
            else
                sed -i "s/change-me-to-a-strong-random-secret-key-please-use-openssl/$JWT_SECRET/" .env
            fi
            log_info "JWT密钥已自动生成"
        else
            log_error ".env.production文件不存在"
            exit 1
        fi
    else
        log_info ".env配置文件已存在，跳过初始化"
    fi
}

# 构建并启动服务
deploy() {
    log_info "构建并启动千寻服务..."
    
    # 使用docker compose v2或v1
    if docker compose version &> /dev/null; then
        COMPOSE_CMD="docker compose"
    else
        COMPOSE_CMD="docker-compose"
    fi
    
    $COMPOSE_CMD down --remove-orphans 2>/dev/null || true
    $COMPOSE_CMD build --no-cache
    $COMPOSE_CMD up -d
    
    log_info "等待服务启动..."
    sleep 10
    
    # 等待数据库就绪
    log_info "等待数据库初始化..."
    for i in {1..30}; do
        if $COMPOSE_CMD exec -T postgres pg_isready -U qianxun -d qianxun &> /dev/null; then
            log_info "数据库就绪"
            break
        fi
        echo -n "."
        sleep 2
    done
    
    echo ""
    log_info "等待API服务启动..."
    for i in {1..60}; do
        if curl -sf http://127.0.0.1:8000/api/v1/health &> /dev/null; then
            log_info "API服务启动成功！"
            break
        fi
        echo -n "."
        sleep 2
    done
    
    echo ""
}

# 显示部署结果
show_result() {
    PUBLIC_IP=$(curl -s ifconfig.me || curl -s ipinfo.io/ip || echo "YOUR_SERVER_IP")
    
    echo ""
    echo "=========================================="
    echo -e "${GREEN}  千寻 (QianXun) 部署完成！${NC}"
    echo "=========================================="
    echo ""
    echo "访问地址："
    echo "  - 超级管理员后台: http://$PUBLIC_IP/admin/"
    echo "  - 租户管理后台:   http://$PUBLIC_IP/saas-admin/"
    echo "  - API文档:        http://$PUBLIC_IP/docs"
    echo "  - 健康检查:       http://$PUBLIC_IP/api/v1/health"
    echo ""
    echo "域名访问（配置DNS解析后）："
    echo "  - https://qianxun.tengxiangtech.com/admin/"
    echo ""
    echo "默认管理员账号:"
    echo "  邮箱: admin@tengxiangtech.com"
    echo "  密码: ChangeMe!2024 (请尽快修改！)"
    echo ""
    echo "常用运维命令："
    echo "  查看日志:   docker compose logs -f api"
    echo "  重启服务:   docker compose restart"
    echo "  停止服务:   docker compose down"
    echo "  查看状态:   docker compose ps"
    echo ""
    echo -e "${YELLOW}重要提示:${NC}"
    echo "  1. 请立即登录并修改默认管理员密码"
    echo "  2. 配置阿里云安全组开放80/443端口"
    echo "  3. 添加DNS解析记录: qianxun.tengxiangtech.com -> $PUBLIC_IP"
    echo "  4. 申请SSL证书配置HTTPS（可选但推荐）"
    echo "=========================================="
}

# 主流程
main() {
    check_docker
    create_dirs
    init_env
    deploy
    show_result
}

main "$@"
