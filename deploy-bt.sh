#!/bin/bash
set -e

# 千寻 (QianXun) 宝塔面板一键部署脚本
# 使用方法：在宝塔终端中执行
# cd /www/wwwroot/qianxun.tengxiangtech.com && chmod +x deploy-bt.sh && ./deploy-bt.sh

echo "=========================================="
echo "  千寻 (QianXun) 推荐云平台 - 宝塔面板部署"
echo "=========================================="

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 检查是否在宝塔环境
check_bt_panel() {
    log_info "检查宝塔面板环境..."
    if [ -f /www/server/panel/class/panelSite.py ]; then
        log_info "检测到宝塔面板环境 ✓"
    else
        log_warn "未检测到宝塔面板，继续执行..."
    fi
}

# 检查Docker是否安装
check_docker() {
    log_info "检查Docker环境..."
    
    # 检查宝塔Docker管理器
    if [ -f /usr/bin/docker ]; then
        log_info "Docker已安装: $(docker --version)"
    else
        log_warn "Docker未安装，请先在宝塔面板的「Docker」中安装Docker管理器"
        log_info "安装路径：宝塔面板 -> Docker -> 安装Docker服务"
        exit 1
    fi

    # 检查Docker Compose
    if docker compose version &> /dev/null; then
        COMPOSE_CMD="docker compose"
        log_info "Docker Compose v2 已检测到 ✓"
    elif command -v docker-compose &> /dev/null; then
        COMPOSE_CMD="docker-compose"
        log_info "Docker Compose v1 已检测到 ✓"
    else
        log_warn "Docker Compose未安装，请在宝塔Docker管理器中安装Compose"
        exit 1
    fi
}

# 创建必要目录
create_dirs() {
    log_info "创建必要目录..."
    mkdir -p logs saved_models data saas_data evaluation_output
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
            log_info "JWT密钥已自动生成 ✓"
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
    log_info "构建并启动千寻服务（首次构建需要几分钟，请耐心等待）..."
    
    $COMPOSE_CMD down --remove-orphans 2>/dev/null || true
    $COMPOSE_CMD build --no-cache
    $COMPOSE_CMD up -d
    
    log_info "等待服务启动..."
    sleep 10
    
    # 等待数据库就绪
    log_info "等待数据库初始化..."
    for i in {1..30}; do
        if $COMPOSE_CMD exec -T postgres pg_isready -U qianxun -d qianxun &> /dev/null; then
            log_info "数据库就绪 ✓"
            break
        fi
        echo -n "."
        sleep 2
    done
    
    echo ""
    log_info "等待API服务启动..."
    for i in {1..60}; do
        if curl -sf http://127.0.0.1:8000/api/v1/health &> /dev/null; then
            log_info "API服务启动成功！✓"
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
    echo -e "${YELLOW}【重要】接下来请在宝塔面板完成以下配置：${NC}"
    echo ""
    echo "步骤1：添加网站"
    echo "  宝塔面板 -> 网站 -> 添加站点"
    echo "  域名：qianxun.tengxiangtech.com"
    echo "  根目录：/www/wwwroot/qianxun.tengxiangtech.com"
    echo "  PHP版本：纯静态"
    echo ""
    echo "步骤2：配置反向代理"
    echo "  网站设置 -> 配置文件"
    echo "  将 deploy/bt-panel/qianxun-nginx.conf 内容复制替换"
    echo ""
    echo "步骤3：配置SSL证书（推荐）"
    echo "  网站设置 -> SSL -> Let's Encrypt 申请免费证书"
    echo ""
    echo "访问地址（DNS解析生效后）："
    echo "  - 超级管理员后台: http://qianxun.tengxiangtech.com/admin/"
    echo "  - 租户管理后台:   http://qianxun.tengxiangtech.com/saas-admin/"
    echo "  - API文档:        http://qianxun.tengxiangtech.com/docs"
    echo ""
    echo "本地访问测试（配置Nginx前）："
    echo "  - http://$PUBLIC_IP:8000/admin/"
    echo ""
    echo "默认管理员账号:"
    echo "  邮箱: admin@tengxiangtech.com"
    echo "  密码: ChangeMe!2024 (请尽快修改！)"
    echo ""
    echo "常用运维命令："
    echo "  查看日志:   $COMPOSE_CMD logs -f api"
    echo "  重启服务:   $COMPOSE_CMD restart"
    echo "  停止服务:   $COMPOSE_CMD down"
    echo "  查看状态:   $COMPOSE_CMD ps"
    echo ""
    echo "=========================================="
}

# 主流程
main() {
    check_bt_panel
    check_docker
    create_dirs
    init_env
    deploy
    show_result
}

main "$@"
