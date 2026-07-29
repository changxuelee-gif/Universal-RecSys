# 🔧 运维手册

本文档介绍推荐系统上线后的日常运维操作，包括模型更新、日志查看、监控告警、故障排查、备份扩容等。

---

## 🔄 模型更新

推荐系统需要定期更新模型以适应用户兴趣和物品库的变化。根据业务需求选择增量训练或全量重训。

### 增量训练（日常更新）

**适用场景**：每天/每小时新增行为数据，需要快速更新模型捕捉最新兴趣变化。

**更新频率**：建议每天凌晨低峰期执行，或根据业务量每6-12小时一次。

**流程步骤**：

1. **数据准备**：收集最近一段时间（如过去24小时）的新增行为数据
2. **更新UserCF/ItemCF相似度矩阵**：增量更新用户/物品相似度
3. **更新DSSM向量索引**：
   - 新增物品的向量计算并加入FAISS索引
   - 用户向量可在线更新或批量更新
4. **更新热度榜单**：重新计算近期热度分
5. **（可选）DeepFM增量训练**：使用新数据做少量epoch微调
6. **原子切换**：模型更新完成后，原子切换到新模型（或重启服务）

**增量训练脚本示例**（可根据需要自行扩展）：

```bash
# 伪代码：实际实现需要编写增量训练脚本
# python tools/incremental_train.py \
#   --scenario ecommerce \
#   --new_behavior_data data/ecommerce/new_behaviors.csv \
#   --update_recall true \
#   --update_ranker false \
#   --model_dir saved_models/ecommerce
```

---

### 全量重训（定期全量更新）

**适用场景**：
- 特征工程有变更
- 积累了大量新数据（如一周/一月）
- 模型效果衰减明显
- 代码版本升级

**更新频率**：建议每周/每两周全量重训一次。

**流程步骤**：

1. **备份当前模型**（重要！）
   ```bash
   # 备份当前线上模型
   cp -r saved_models/ecommerce saved_models/ecommerce_backup_$(date +%Y%m%d_%H%M%S)
   ```

2. **准备全量数据**：合并历史数据和新增数据，确保数据质量
3. **全量训练**：
   ```bash
   python tools/train.py \
     --scenario ecommerce \
     --data_dir data/ecommerce \
     --model_dir saved_models/ecommerce_new \
     --epochs 15
   ```

4. **离线评估**：在测试集上评估新模型效果
   ```bash
   python tools/evaluate.py \
     --scenario ecommerce \
     --model_dir saved_models/ecommerce_new \
     --output_dir evaluation_output/ecommerce_new
   ```

5. **A/B测试（推荐）**：
   - 启动新模型实例（不同端口）
   - 切10%流量到新模型
   - 观察线上指标（CTR、CVR等）
   - 确认效果提升后再全量上线

6. **模型上线**：
   ```bash
   # 替换模型目录
   mv saved_models/ecommerce saved_models/ecommerce_old
   mv saved_models/ecommerce_new saved_models/ecommerce

   # 重启服务（或热更新）
   sudo systemctl restart recsys
   # 或 docker-compose restart
   ```

7. **验证上线成功**：
   - 检查服务健康：`curl http://localhost:8000/api/health`
   - 测试推荐接口是否正常返回
   - 查看日志无错误

---

### 回滚方案

如果新模型上线后出现问题（效果暴跌、服务异常等），立即回滚：

```bash
# 方案一：使用备份回滚
mv saved_models/ecommerce saved_models/ecommerce_bad
mv saved_models/ecommerce_backup_YYYYMMDD saved_models/ecommerce
sudo systemctl restart recsys

# 方案二：如果有蓝绿部署，切换Nginx流量回旧版本
```

---

## 📜 日志查看

### 日志目录结构

```
logs/
├── recsys_YYYY-MM-DD.log      # 训练日志（按天）
├── train_YYYYMMDD_HHMMSS.log  # 单次训练日志
└── service/
    └── service.log            # 服务运行日志
```

如果使用Gunicorn/Systemd，额外日志位置：
```
logs/
├── access.log                 # Gunicorn访问日志
└── error.log                  # Gunicorn错误日志

# Systemd日志
journalctl -u recsys -f
```

---

### 日志查看常用命令

```bash
# 实时查看服务日志
tail -f logs/service/service.log

# 查看最近100行日志
tail -n 100 logs/service/service.log

# 搜索ERROR级别的日志
grep "ERROR" logs/service/service.log

# 统计今天的错误数量
grep "$(date +%Y-%m-%d).*ERROR" logs/service/service.log | wc -l

# 查看特定请求ID的日志
grep "req_abc123" logs/service/service.log

# 实时查看Systemd日志
sudo journalctl -u recsys -f

# 查看最近1小时的Systemd日志
sudo journalctl -u recsys --since "1 hour ago"

# Docker部署查看日志
docker logs -f universal-recsys
docker-compose logs -f recsys-api
```

---

### 日志格式说明

服务日志格式：
```
时间 | 级别 | 模块 | 消息
2024-07-28 10:30:45.123 | INFO | recommender | 用户u00001推荐完成, 耗时23ms
2024-07-28 10:30:46.456 | WARNING | coldstart | 新用户new_user_001使用冷启动策略
2024-07-28 10:30:47.789 | ERROR | api | 模型加载失败: FileNotFoundError...
```

Gunicorn访问日志格式：
```
客户端IP - - [时间] "请求方法 路径 HTTP/1.1" 状态码 响应大小 "Referer" "User-Agent" 响应时间
192.168.1.100 - - [28/Jul/2024:10:30:45 +0800] "POST /api/recommend HTTP/1.1" 200 523 "-" "python-requests/2.28.0" 0.023
```

---

### 常见日志错误说明

| 错误信息 | 可能原因 | 严重程度 |
|---------|---------|---------|
| `CUDA out of memory` | GPU显存不足 | HIGH |
| `Model file not found` | 模型文件缺失 | HIGH |
| `Failed to load model` | 模型加载失败（版本不兼容/文件损坏） | HIGH |
| `KeyError: 'xxx'` | 特征缺失或字段名错误 | MEDIUM |
| `Empty recommendation result` | 召回结果为空（新物品/冷启动问题） | MEDIUM |
| `Request timeout` | 请求超时 | MEDIUM |
| `Number of workers exceeded` | 请求队列满 | LOW |
| `Deprecated feature` | 使用了废弃的特征/接口 | LOW |

---

## 📊 性能监控

### 关键监控指标

#### 系统指标

| 指标 | 告警阈值 | 说明 |
|------|---------|------|
| CPU使用率 | > 80% 持续5分钟 | CPU负载过高，考虑扩容 |
| 内存使用率 | > 85% | 内存不足，可能OOM |
| 磁盘使用率 | > 80% | 磁盘快满，清理日志/备份 |
| 磁盘IO | await > 50ms | 磁盘IO瓶颈 |
| 网络流量 | > 带宽80% | 网络瓶颈 |

#### 服务指标

| 指标 | 告警阈值 | 说明 |
|------|---------|------|
| QPS | 根据业务设定 | 每秒请求数 |
| P50延迟 | < 30ms | 50%请求的响应时间 |
| P95延迟 | < 80ms | 95%请求的响应时间 |
| P99延迟 | < 150ms | 99%请求的响应时间 |
| 错误率 | > 1% | 5xx错误比例过高 |
| 4xx比例 | > 5% | 客户端请求错误多（可能参数问题） |
| 服务存活状态 | = 0 | 服务挂了 |

#### 业务指标

| 指标 | 说明 |
|------|------|
| 推荐CTR | 推荐点击率，低于基线需排查 |
| 推荐CVR | 推荐转化率 |
| 覆盖率(Coverage) | 被推荐物品占总物品比例，过低说明信息茧房 |
| 多样性(Diversity) | 推荐结果多样性 |
| 冷启动用户占比 | 新用户比例，过高需优化冷启动 |

---

### 监控方案

#### 方案一：简易监控脚本（适合小规模）

参考 [部署教程](deployment.md) 中的 `tools/monitor.py` 示例脚本，配置crontab定时执行：

```bash
# 编辑crontab
crontab -e

# 每分钟执行一次监控脚本
* * * * * cd /opt/universal_recsys && /opt/universal_recsys/venv/bin/python tools/monitor.py >> logs/monitor.log 2>&1
```

#### 方案二：Prometheus + Grafana（推荐生产环境）

如果需要专业监控，可以：
1. 添加FastAPI Prometheus中间件（如 `prometheus-fastapi-instrumentator`）
2. 暴露 `/metrics` 端点
3. Prometheus采集指标
4. Grafana配置仪表盘展示
5. Alertmanager配置告警（邮件/钉钉/企业微信）

#### 方案三：云厂商监控

如果部署在阿里云/腾讯云/AWS上：
- 使用云监控采集CPU/内存/磁盘
- 配置负载均衡健康检查
- 使用APM服务（如ARMS）监控API延迟和错误率

---

## 🔍 故障排查

### 问题1：服务无法启动

**症状**：启动后立即退出，或端口未监听

**排查步骤**：

1. **查看错误日志**
   ```bash
   # 查看详细错误
   python api.py  # 前台启动看报错
   # 或查看日志
   tail -n 100 logs/service/service.log
   sudo journalctl -u recsys -n 100 --no-pager
   ```

2. **常见原因排查**：
   - ❌ **端口被占用**：
     ```bash
     # 查看端口占用
     lsof -i :8000
     # 或 netstat -tlnp | grep 8000
     # 解决：换端口或结束占用进程
     python api.py --port 8001
     ```
   
   - ❌ **模型文件不存在**：
     ```bash
     # 检查模型目录是否存在
     ls -la saved_models/ecommerce/
     # 解决：先训练模型
     python tools/train.py --scenario ecommerce
     ```
   
   - ❌ **依赖未安装或虚拟环境未激活**：
     ```bash
     # 检查Python和依赖
     which python
     python -c "import torch; import fastapi"
     # 解决：激活虚拟环境或安装依赖
     source venv/bin/activate
     pip install -r requirements.txt
     ```
   
   - ❌ **权限问题**：
     ```bash
     # 检查日志和模型目录权限
     ls -la logs/ saved_models/
     # 解决：修改权限
     sudo chown -R $USER:$USER logs/ saved_models/
     ```

3. **Docker部署排查**：
   ```bash
   # 查看容器状态
   docker-compose ps
   # 查看容器日志
   docker-compose logs recsys-api
   # 进入容器排查
   docker exec -it universal-recsys bash
   ```

---

### 问题2：推荐结果为空或全是热门

**症状**：调用推荐接口返回空列表，或者所有用户推荐结果都一样（全是热门）

**排查步骤**：

1. **检查是否是冷启动用户**：
   - 新用户冷启动阶段返回热门是正常现象
   - 查看返回中 `is_cold_start` 字段是否为 `true`
   - 确认该用户是否有历史行为数据

2. **检查用户ID是否存在**：
   ```bash
   # 检查用户是否在训练集中
   grep "u00001" data/ecommerce/users.csv
   grep "u00001" data/ecommerce/behaviors.csv | head -5
   ```

3. **检查召回配置**：
   - 召回数量是否设置过小
   - `exclude_interacted` 是否过滤掉了所有候选
   - 尝试调大召回topk和最终返回top_k

4. **查看日志错误**：
   - 是否有特征处理错误
   - 是否有召回失败的WARNING日志

5. **测试推荐接口**：
   ```bash
   # 用一个确定有行为的用户测试
   curl -X POST http://localhost:8000/api/recommend \
     -H "Content-Type: application/json" \
     -d '{"user_id": "u00001", "top_k": 20, "exclude_interacted": false}'
   ```

---

### 问题3：模型加载失败

**症状**：启动时报错模型加载失败，或返回503 Service Unavailable

**排查步骤**：

1. **检查模型文件完整性**：
   ```bash
   # 检查模型目录结构
   find saved_models/ecommerce/ -type f
   # 应该包含：feature_pipeline/, recall/, dssm_index/, ranker/, coldstart/
   ```

2. **检查PyTorch版本兼容性**：
   - 模型是用什么版本PyTorch训练的？
   - 当前部署环境PyTorch版本是否一致？
   - 大版本差异可能导致加载失败
   ```bash
   python -c "import torch; print(torch.__version__)"
   ```

3. **检查设备映射**：
   - GPU训练的模型在CPU上加载需要map_location
   - 确认代码中正确处理了设备映射

4. **重新训练模型**：
   - 如果模型文件损坏，最直接的解决方法是重新训练
   ```bash
   python tools/train.py --scenario ecommerce
   ```

---

### 问题4：API超时或响应慢

**症状**：请求时间过长，或超时返回504

**排查步骤**：

1. **检查系统资源**：
   ```bash
   # CPU/内存使用
   top
   htop
   
   # GPU使用（如果用GPU）
   nvidia-smi
   
   # 磁盘IO
   iostat -x 1
   ```

2. **检查是否是模型预热问题**：
   - 服务刚启动时第一次请求会慢（模型加载）
   - 后续请求应该恢复正常

3. **检查召回数量**：
   - 召回候选集太大导致精排慢
   - 调整配置减少recall_topk（如从200降到100）

4. **检查workers数量**：
   - workers太少导致请求排队
   - workers太多导致内存不足或CPU争抢
   - 参考部署教程调整workers数量

5. **查看慢请求日志**：
   - 日志中会记录每个请求的耗时
   - 找出哪些请求慢，分析原因

6. **优化建议**：
   - 开启模型预热
   - 使用GPU推理
   - 增加workers（注意内存）
   - 对热门用户结果做缓存（进阶）

---

### 问题5：推荐结果不准确

**症状**：推荐结果不符合用户兴趣，线上CTR低

**排查方向**：

1. **数据问题**：
   - 行为数据是否正确导入？
   - 行为类型权重是否设置合理？
   - 是否有大量脏数据/异常数据？

2. **特征工程问题**：
   - 重要特征是否缺失？
   - 特征编码/归一化是否正确？
   - 检查特征重要性分析

3. **模型训练问题**：
   - 训练轮数是否足够？loss是否收敛？
   - 学习率是否合适？
   - 离线评估AUC是多少？是否过拟合？

4. **召回问题**：
   - 多路召回的融合权重是否合理？
   - DSSM向量质量如何？
   - 召回的候选集是否覆盖了正样本？

5. **冷启动问题**：
   - 新用户/新物品是否快速走出冷启动？
   - Bandit探索是否充分？

6. **解决步骤**：
   - 先跑离线评估，看AUC/NDCG指标
   - 如果离线指标差，从数据和模型找问题
   - 如果离线指标好但线上差，检查特征一致性、位置偏差等

---

## 💾 备份策略

### 需要备份的内容

| 内容 | 备份频率 | 保留时长 | 说明 |
|------|---------|---------|------|
| 模型文件 | 每次全量训练前 | 保留最近3个版本 | `saved_models/{scenario}/` |
| 原始数据 | 每天 | 永久（或按数据策略） | `data/{scenario}/` |
| 训练日志 | 每次训练 | 30天 | `logs/train_*.log` |
| 服务日志 | 每天 | 30天 | `logs/service/` |
| 评估报告 | 每次评估 | 永久 | `evaluation_output/` |
| 配置文件 | 修改前 | 永久 | `configs/` |

---

### 备份脚本示例

创建备份脚本 `tools/backup.sh`：

```bash
#!/bin/bash
# 模型备份脚本

BACKUP_ROOT="/data/backup/universal_recsys"
DATE=$(date +%Y%m%d_%H%M%S)
SCENARIO=$1

if [ -z "$SCENARIO" ]; then
    SCENARIO="ecommerce"
fi

echo "开始备份场景: $SCENARIO, 时间: $DATE"

# 创建备份目录
mkdir -p $BACKUP_ROOT/$DATE

# 备份模型
cp -r saved_models/$SCENARIO $BACKUP_ROOT/$DATE/saved_models_$SCENARIO

# 备份配置
cp -r configs $BACKUP_ROOT/$DATE/configs

# 打包压缩
cd $BACKUP_ROOT
tar -czf backup_$DATE.tar.gz $DATE/
rm -rf $DATE/

# 删除30天前的备份
find $BACKUP_ROOT -name "backup_*.tar.gz" -mtime +30 -delete

echo "备份完成: $BACKUP_ROOT/backup_$DATE.tar.gz"

# 列出当前备份
ls -lh $BACKUP_ROOT/
```

使用方式：
```bash
chmod +x tools/backup.sh
./tools/backup.sh ecommerce
```

配置定时备份（crontab）：
```bash
# 每天凌晨2点备份
0 2 * * * cd /opt/universal_recsys && ./tools/backup.sh ecommerce >> logs/backup.log 2>&1
```

---

### 恢复备份

```bash
# 查看可用备份
ls -lh /data/backup/universal_recsys/

# 解压备份
cd /data/backup/universal_recsys/
tar -xzf backup_20240728_020000.tar.gz

# 恢复模型
cd /opt/universal_recsys
mv saved_models/ecommerce saved_models/ecommerce_current
cp -r /data/backup/universal_recsys/20240728_020000/saved_models_ecommerce saved_models/ecommerce

# 重启服务
sudo systemctl restart recsys
```

---

## 📈 扩容建议

当QPS增长、单机无法承载时，需要考虑水平扩容。

### 垂直扩容（Scale Up）

最简单的扩容方式：升级单机配置

| 当前配置 | 建议配置 | 预估承载QPS |
|---------|---------|------------|
| 2核4GB | 4核8GB | ~200 QPS |
| 4核8GB | 8核16GB | ~500 QPS |
| 8核16GB | 16核32GB + GPU | ~2000+ QPS |

> 💡 注意：Python有GIL限制，垂直扩容CPU到一定程度后收益递减，需要水平扩容。

---

### 水平扩容（Scale Out）

#### 架构方案

```
                          ┌─────────────┐
                          │   Nginx     │ 负载均衡
                          └──────┬──────┘
                                 │
           ┌─────────────────────┼─────────────────────┐
           │                     │                     │
    ┌──────▼──────┐       ┌──────▼──────┐       ┌──────▼──────┐
    │  API节点1   │       │  API节点2   │       │  API节点3   │
    │  (recsys)   │       │  (recsys)   │       │  (recsys)   │
    └─────────────┘       └─────────────┘       └─────────────┘
```

#### 扩容步骤

1. **准备新服务器**：
   - 按照 [部署教程](deployment.md) 在新机器部署环境和代码
   - 拷贝模型文件到新节点
   - 启动API服务，确认正常

2. **配置Nginx负载均衡**：
   修改Nginx配置：
   ```nginx
   upstream recsys_backend {
       server 192.168.1.101:8000 weight=1;  # 节点1
       server 192.168.1.102:8000 weight=1;  # 节点2
       server 192.168.1.103:8000 weight=1;  # 节点3
       keepalive 64;
   }
   ```

3. **重载Nginx配置**：
   ```bash
   sudo nginx -t  # 测试配置
   sudo nginx -s reload
   ```

4. **验证流量分发**：
   - 查看各节点访问日志，确认流量均匀分布
   - 测试服务可用性

---

### 进一步优化（大规模场景）

当业务量达到十万级/百万级QPS时，需要更复杂的架构：

1. **召回和排序分离部署**：
   - 召回服务：内存密集，可独立扩容
   - 排序服务：计算密集（用GPU），独立扩容

2. **向量检索独立服务**：
   - DSSM向量检索用FAISS分布式集群
   - 或使用Milvus/Elasticsearch等专门的向量数据库

3. **特征服务化**：
   - 特征计算从推荐服务中剥离
   - 使用特征平台（如Feast）统一管理特征

4. **缓存层**：
   - 热门用户推荐结果缓存（Redis）
   - 物品特征缓存
   - 减少重复计算

5. **消息队列异步更新**：
   - 行为反馈通过Kafka异步上报
   - 模型增量更新异步执行
   - 不阻塞线上请求

---

## ✅ 日常运维检查清单

### 每日检查

- [ ] 服务健康检查：`curl /api/health`
- [ ] 查看错误日志，无新增ERROR
- [ ] CPU/内存/磁盘使用率正常
- [ ] P99延迟在正常范围
- [ ] 业务核心指标（CTR/CVR）无明显波动

### 每周检查

- [ ] 模型效果评估（离线AUC）
- [ ] 全量备份一次
- [ ] 清理过期日志
- [ ] 检查磁盘空间
- [ ] 检查安全更新

### 每月检查

- [ ] 全量重训模型
- [ ] 模型版本备份归档
- [ ] 容量规划评估（是否需要扩容）
- [ ] 灾备恢复演练
- [ ] 依赖安全漏洞扫描
