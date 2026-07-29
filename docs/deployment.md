# 🚢 部署教程

本文档详细介绍如何将推荐系统部署到本地、服务器以及使用 Docker 容器化部署，并包含生产环境优化建议。

---

## 💻 本地部署

本地部署适合开发测试、演示或内部使用。

### 步骤1：完成环境安装

按照 [安装教程](installation.md) 完成环境搭建和依赖安装。

### 步骤2：训练模型

```bash
# 进入项目目录
cd universal_recsys

# 激活虚拟环境（如果使用了虚拟环境）
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 生成模拟数据并训练（如果还没有训练过）
python tools/generate_sim_data.py --scenario ecommerce
python tools/train.py --scenario ecommerce
```

### 步骤3：启动 API 服务

```bash
# 最简启动（默认端口8000，默认场景ecommerce）
python api.py

# 指定参数启动
python api.py \
  --host 0.0.0.0 \
  --port 8000 \
  --scenario ecommerce \
  --workers 1
```

启动参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--host` | 0.0.0.0 | 监听地址，0.0.0.0允许外部访问，127.0.0.1仅本地访问 |
| `--port` | 8000 | 服务端口 |
| `--scenario` | ecommerce | 推荐场景：ecommerce/news/video |
| `--workers` | 1 | worker进程数（开发环境建议1） |

### 步骤4：验证服务

```bash
# 健康检查
curl http://localhost:8000/api/health

# 访问Swagger文档
# 浏览器打开 http://localhost:8000/docs
```

---

## 🖥️ 服务器部署（Linux）

以下以 Ubuntu 20.04/22.04 为例，介绍生产环境部署步骤。

### 系统环境准备

```bash
# 更新系统包
sudo apt update && sudo apt upgrade -y

# 安装必要系统依赖
sudo apt install -y python3 python3-pip python3-venv python3-dev
sudo apt install -y build-essential libopenblas-dev g++
sudo apt install -y nginx supervisor
```

### 项目部署

```bash
# 1. 创建项目目录
sudo mkdir -p /opt/universal_recsys
sudo chown $USER:$USER /opt/universal_recsys

# 2. 上传或克隆项目代码
cd /opt/universal_recsys
# git clone <your-repo-url> .  # 或者scp上传

# 3. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 4. 安装依赖
pip install --upgrade pip
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# （可选）安装GPU版本PyTorch，如果有NVIDIA显卡
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 5. 准备数据和训练模型
python tools/generate_sim_data.py --scenario ecommerce
python tools/train.py --scenario ecommerce

# 6. 测试服务是否能正常启动
python api.py --host 127.0.0.1 --port 8000
# Ctrl+C 停止测试服务
```

### 使用 Gunicorn + Uvicorn Workers（生产环境推荐）

Uvicorn 自带的开发服务器不适合生产环境高并发场景，建议使用 Gunicorn 作为进程管理器，配合 Uvicorn Workers。

安装 Gunicorn：
```bash
pip install gunicorn
```

创建 Gunicorn 启动脚本 `/opt/universal_recsys/start.sh`：
```bash
#!/bin/bash
cd /opt/universal_recsys
source venv/bin/activate

# CPU配置示例（4核服务器）
exec gunicorn api:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 127.0.0.1:8000 \
  --timeout 120 \
  --access-logfile /opt/universal_recsys/logs/gunicorn_access.log \
  --error-logfile /opt/universal_recsys/logs/gunicorn_error.log \
  --log-level info \
  --daemon
```

赋予执行权限并启动：
```bash
chmod +x start.sh
mkdir -p logs
./start.sh

# 检查进程是否启动
ps aux | grep gunicorn

# 检查端口是否监听
netstat -tlnp | grep 8000
```

### 配置 Systemd 服务（推荐）

创建 systemd 服务文件 `/etc/systemd/system/recsys.service`：

```ini
[Unit]
Description=Universal Recommendation System API
After=network.target

[Service]
Type=notify
User=www-data
Group=www-data
WorkingDirectory=/opt/universal_recsys
Environment="PATH=/opt/universal_recsys/venv/bin"
ExecStart=/opt/universal_recsys/venv/bin/gunicorn api:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 127.0.0.1:8000 \
    --timeout 120 \
    --access-logfile /opt/universal_recsys/logs/access.log \
    --error-logfile /opt/universal_recsys/logs/error.log
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

启动并设置开机自启：
```bash
# 重新加载systemd配置
sudo systemctl daemon-reload

# 启动服务
sudo systemctl start recsys

# 设置开机自启
sudo systemctl enable recsys

# 查看服务状态
sudo systemctl status recsys

# 查看日志
sudo journalctl -u recsys -f
```

常用服务管理命令：
```bash
sudo systemctl start recsys      # 启动
sudo systemctl stop recsys       # 停止
sudo systemctl restart recsys    # 重启
sudo systemctl status recsys     # 查看状态
sudo journalctl -u recsys -f     # 实时查看日志
```

---

## 🐳 Docker 部署

### 创建 Dockerfile

在项目根目录创建 `Dockerfile`：

```dockerfile
FROM python:3.9-slim

LABEL maintainer="recsys-team"
LABEL description="Commercial Universal Recommendation System"

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libopenblas-dev \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装Python依赖
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install gunicorn && \
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制项目代码
COPY . .

# 创建必要目录
RUN mkdir -p logs saved_models data evaluation_output

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# 启动命令
CMD ["gunicorn", "api:app", \
     "--workers", "2", \
     "--worker-class", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--timeout", "120", \
     "--access-logfile", "-", \
     "--error-logfile", "-"]
```

### 创建 docker-compose.yml

在项目根目录创建 `docker-compose.yml`：

```yaml
version: '3.8'

services:
  recsys-api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: universal-recsys
    restart: unless-stopped
    ports:
      - "8000:8000"
    volumes:
      # 挂载数据目录
      - ./data:/app/data
      # 挂载模型目录（模型持久化）
      - ./saved_models:/app/saved_models
      # 挂载日志目录
      - ./logs:/app/logs
      # 挂载评估输出目录
      - ./evaluation_output:/app/evaluation_output
      # 挂载配置文件
      - ./configs:/app/configs
    environment:
      - TZ=Asia/Shanghai
      - PYTHONUNBUFFERED=1
    # （可选）GPU支持，需要安装nvidia-docker2
    # deploy:
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: 1
    #           capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
    networks:
      - recsys-network

  # （可选）Nginx反向代理
  nginx:
    image: nginx:alpine
    container_name: recsys-nginx
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./nginx/conf.d:/etc/nginx/conf.d:ro
      - ./nginx/ssl:/etc/nginx/ssl:ro
      - ./nginx/logs:/var/log/nginx
    depends_on:
      - recsys-api
    networks:
      - recsys-network

networks:
  recsys-network:
    driver: bridge
```

### Docker 构建和运行命令

```bash
# 1. 构建镜像
docker build -t universal-recsys:v1.0 .

# 2. 首次运行：需要训练模型
# 方式一：先在宿主机训练好，再启动
python tools/generate_sim_data.py --scenario ecommerce
python tools/train.py --scenario ecommerce
docker-compose up -d

# 方式二：进入容器训练（适合无Python环境的机器）
# docker-compose up -d
# docker exec -it universal-recsys bash
# python tools/generate_sim_data.py --scenario ecommerce
# python tools/train.py --scenario ecommerce
# docker-compose restart

# 3. 查看服务状态
docker-compose ps

# 4. 查看日志
docker-compose logs -f recsys-api

# 5. 停止服务
docker-compose down

# 6. 重启服务
docker-compose restart

# 7. 更新镜像后重新部署
docker-compose down
docker build -t universal-recsys:v1.0 .
docker-compose up -d
```

### Docker 常用运维命令

```bash
# 进入容器
docker exec -it universal-recsys bash

# 查看容器资源使用
docker stats universal-recsys

# 查看容器日志
docker logs -f universal-recsys

# 复制文件到容器/从容器复制
docker cp ./saved_models/. universal-recsys:/app/saved_models/
docker cp universal-recsys:/app/logs/. ./logs/
```

---

## 🌐 Nginx 反向代理配置

生产环境建议使用 Nginx 作为反向代理，处理 HTTPS、静态资源、负载均衡等。

创建 Nginx 配置文件 `nginx/conf.d/recsys.conf`：

```nginx
upstream recsys_backend {
    server 127.0.0.1:8000 weight=1;
    # 多节点负载均衡
    # server 192.168.1.101:8000 weight=1;
    # server 192.168.1.102:8000 weight=1;
    keepalive 64;
}

server {
    listen 80;
    server_name your-domain.com;  # 替换为你的域名或IP

    # 请求体大小限制（如果有大请求）
    client_max_body_size 10M;

    # 日志配置
    access_log /var/log/nginx/recsys_access.log;
    error_log /var/log/nginx/recsys_error.log;

    # API接口代理
    location /api/ {
        proxy_pass http://recsys_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket支持（如果需要）
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";

        # 超时配置
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    # Swagger文档
    location /docs {
        proxy_pass http://recsys_backend/docs;
        proxy_set_header Host $host;
    }
    location /redoc {
        proxy_pass http://recsys_backend/redoc;
        proxy_set_header Host $host;
    }
    location /openapi.json {
        proxy_pass http://recsys_backend/openapi.json;
        proxy_set_header Host $host;
    }

    # 健康检查（不记录日志）
    location /api/health {
        proxy_pass http://recsys_backend/api/health;
        access_log off;
    }
}

# HTTPS配置示例（需要SSL证书）
# server {
#     listen 443 ssl http2;
#     server_name your-domain.com;
#
#     ssl_certificate /etc/nginx/ssl/your-domain.pem;
#     ssl_certificate_key /etc/nginx/ssl/your-domain.key;
#
#     ssl_protocols TLSv1.2 TLSv1.3;
#     ssl_ciphers HIGH:!aNULL:!MD5;
#
#     # 其他配置同上...
# }
#
# # HTTP自动跳转HTTPS
# server {
#     listen 80;
#     server_name your-domain.com;
#     return 301 https://$server_name$request_uri;
# }
```

创建主配置文件 `nginx/nginx.conf`：

```nginx
user nginx;
worker_processes auto;
worker_rlimit_nofile 65535;

events {
    worker_connections 10240;
    use epoll;
    multi_accept on;
}

http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;

    log_format main '$remote_addr - $remote_user [$time_local] "$request" '
                    '$status $body_bytes_sent "$http_referer" '
                    '"$http_user_agent" "$http_x_forwarded_for"';

    access_log /var/log/nginx/access.log main;
    error_log /var/log/nginx/error.log warn;

    sendfile on;
    tcp_nopush on;
    tcp_nodelay on;

    keepalive_timeout 65;
    keepalive_requests 100;

    # Gzip压缩
    gzip on;
    gzip_vary on;
    gzip_proxied any;
    gzip_comp_level 6;
    gzip_types text/plain text/css application/json application/javascript text/xml application/xml application/xml+rss text/javascript;

    include /etc/nginx/conf.d/*.conf;
}
```

---

## ⚙️ 生产环境建议

### Workers 数量配置

| CPU核数 | Workers数量 | 说明 |
|---------|------------|------|
| 2核 | 2-4 | 测试/小规模 |
| 4核 | 4-8 | 中小规模（推荐起步） |
| 8核 | 8-16 | 中大规模 |
| 16核+ | 16-32 | 大规模 |

> 💡 **公式参考**：workers = 2 * CPU核数 + 1（CPU密集型），但推荐系统推荐 workers = CPU核数，因为有GIL限制且模型加载占用内存。

### 内存配置建议

- 每个worker进程会加载一份模型，注意内存占用
- DeepFM模型约10-50MB，DSSM向量索引根据物品数量：
  - 10万物品：约100MB
  - 100万物品：约1GB
  - 1000万物品：约10GB
- 预留系统内存：建议总内存的20%
- 示例：4核8GB服务器 → 建议2-4 workers

### 其他优化建议

1. **开启模型预热**：服务启动时预先加载模型，避免首次请求慢
2. **接口限流**：使用Nginx limit_req或中间件限流，防止流量洪峰
3. **超时设置**：合理设置proxy_timeout，避免长时间阻塞
4. **连接复用**：开启keepalive连接复用
5. **日志轮转**：配置logrotate防止日志文件过大
6. **监控告警**：配置Prometheus+Grafana监控（见下文）

配置 logrotate（`/etc/logrotate.d/recsys`）：
```
/opt/universal_recsys/logs/*.log {
    daily
    missingok
    rotate 30
    compress
    delaycompress
    notifempty
    copytruncate
}
```

---

## 🔄 模型更新流程

### 方案一：手动更新（简单）

```bash
# 1. 在开发机训练新模型
python tools/train.py --scenario ecommerce --epochs 20

# 2. 备份旧模型
cp -r saved_models/ecommerce saved_models/ecommerce_backup_$(date +%Y%m%d)

# 3. 上传新模型到服务器
scp -r saved_models/ecommerce/* user@server:/opt/universal_recsys/saved_models/ecommerce/

# 4. 重启服务加载新模型
sudo systemctl restart recsys
# 或 docker-compose restart
```

### 方案二：蓝绿发布（零停机）

1. 训练新模型到 `saved_models/ecommerce_v2/`
2. 启动新服务实例（端口8001），加载v2模型
3. 测试v2服务正常后，修改Nginx配置切流
4. 停止v1服务
5. 出现问题快速回滚到v1

### 方案三：热更新（进阶）

通过API接口触发热重载（需要自行实现）：
1. 新增管理接口 `POST /api/admin/reload-model`
2. 加载新模型到内存
3. 原子切换模型引用
4. 无重启零停机更新

> 💡 注意：热更新需要考虑内存占用（同时加载两份模型）和线程安全问题。

---

## 📊 监控和日志配置

### 日志说明

| 日志文件 | 位置 | 说明 |
|---------|------|------|
| 服务运行日志 | `logs/service/service.log` | 应用层日志，按天轮转 |
| Gunicorn访问日志 | `logs/gunicorn_access.log` | HTTP访问日志 |
| Gunicorn错误日志 | `logs/gunicorn_error.log` | 错误日志 |
| 训练日志 | `logs/train_*.log` | 模型训练日志 |

### 关键监控指标

1. **系统指标**：CPU、内存、磁盘、网络IO
2. **服务指标**：QPS、P50/P95/P99延迟、错误率
3. **业务指标**：推荐点击率、转化率、覆盖率
4. **模型指标**：AUC、NDCG等离线指标（定期评估）

### 简易监控脚本示例

创建监控脚本 `tools/monitor.py`（可根据需要自行扩展）：
```python
import psutil
import requests
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_service():
    try:
        resp = requests.get("http://localhost:8000/api/health", timeout=5)
        return resp.status_code == 200
    except:
        return False

def monitor_loop():
    while True:
        cpu = psutil.cpu_percent()
        mem = psutil.virtual_memory().percent
        service_ok = check_service()
        
        logger.info(f"CPU: {cpu}%, MEM: {mem}%, Service: {'OK' if service_ok else 'DOWN'}")
        
        if not service_ok:
            logger.error("Service is down! Sending alert...")
            # 这里可以添加告警逻辑：邮件、钉钉、企业微信等
        
        time.sleep(60)

if __name__ == "__main__":
    monitor_loop()
```

---

## ✅ 部署检查清单

部署完成后，请检查以下项目：

- [ ] 服务健康检查接口正常返回 `{"status": "ok"}`
- [ ] Swagger文档页面可访问（/docs）
- [ ] 推荐接口正常返回结果（单用户推荐、批量推荐等）
- [ ] 日志正常输出，无ERROR级别错误
- [ ] Nginx反向代理配置正确（如果使用）
- [ ] HTTPS配置正常（如果使用）
- [ ] 服务开机自启配置（systemd）
- [ ] 日志轮转配置
- [ ] 防火墙端口开放（80/443/8000）
- [ ] 模型文件挂载/持久化正确
- [ ] 备份策略已配置
