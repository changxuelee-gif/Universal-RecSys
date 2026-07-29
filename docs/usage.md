# 📖 使用指南

本文档详细介绍如何准备数据、训练模型、离线评估以及调用API接口。

---

## 📊 数据准备

### 数据目录结构

数据按场景组织在 `data/` 目录下，每个场景包含三个CSV文件：

```
data/
├── ecommerce/          # 电商场景
│   ├── users.csv       # 用户特征
│   ├── items.csv       # 物品（商品）特征
│   └── behaviors.csv   # 用户行为日志
├── news/               # 资讯场景
│   ├── users.csv
│   ├── items.csv
│   └── behaviors.csv
└── video/              # 短视频场景
    ├── users.csv
    ├── items.csv
    └── behaviors.csv
```

---

### 通用字段规范

#### users.csv（用户表）

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| `user_id` | string/int | 是 | 用户唯一标识 |
| `age` | int | 否 | 年龄 |
| `gender` | string | 否 | 性别：male/female/unknown |
| `city` | string | 否 | 城市 |
| `province` | string | 否 | 省份 |
| `register_days` | int | 否 | 注册天数 |
| `user_level` | string | 否 | 用户等级/会员等级 |
| `device` | string | 否 | 设备类型：ios/android/web |
| `*` | any | 否 | 其他自定义用户特征 |

示例：
```csv
user_id,age,gender,city,province,register_days,user_level,device
u00001,25,female,北京,北京,180,gold,ios
u00002,30,male,上海,上海,365,platinum,android
u00003,22,male,广州,广东,30,silver,web
```

---

#### items.csv（物品表）

不同场景的物品字段有所差异：

**电商场景（ecommerce）：**

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| `item_id` | string/int | 是 | 商品唯一标识 |
| `category` | string | 否 | 商品类目 |
| `brand` | string | 否 | 品牌 |
| `price` | float | 否 | 价格 |
| `shop_id` | string | 否 | 店铺ID |
| `sales` | int | 否 | 销量 |
| `rating` | float | 否 | 评分 |
| `tags` | string | 否 | 标签，逗号分隔，如"数码,手机,5G" |
| `publish_days` | int | 否 | 上架天数 |
| `*` | any | 否 | 其他自定义商品特征 |

**资讯场景（news）：**

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| `item_id` | string/int | 是 | 文章唯一标识 |
| `category` | string | 否 | 文章分类 |
| `author` | string | 否 | 作者 |
| `tags` | string | 否 | 关键词标签，逗号分隔 |
| `publish_days` | int | 否 | 发布天数 |
| `read_count` | int | 否 | 阅读数 |
| `like_count` | int | 否 | 点赞数 |
| `*` | any | 否 | 其他自定义文章特征 |

**短视频场景（video）：**

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| `item_id` | string/int | 是 | 视频唯一标识 |
| `category` | string | 否 | 视频分类 |
| `author` | string | 否 | 作者/UP主 |
| `tags` | string | 否 | 标签，逗号分隔 |
| `duration` | int | 否 | 时长（秒） |
| `publish_days` | int | 否 | 发布天数 |
| `play_count` | int | 否 | 播放量 |
| `*` | any | 否 | 其他自定义视频特征 |

items.csv示例（电商）：
```csv
item_id,category,brand,price,shop_id,sales,rating,tags,publish_days
i00001,手机,Apple,5999,s001,10000,4.8,数码,手机,5G,30
i00002,服装,Nike,599,s002,5000,4.5,运动,服饰,跑步,60
i00003,食品,三只松鼠,39,s003,20000,4.7,零食,坚果,15
```

---

#### behaviors.csv（行为日志表）

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| `user_id` | string/int | 是 | 用户ID |
| `item_id` | string/int | 是 | 物品ID |
| `behavior_type` | string | 是 | 行为类型：click/purchase/view/like/collect/share/comment |
| `timestamp` | int/string | 是 | 行为时间戳（秒级）或时间字符串 |
| `*` | any | 否 | 其他上下文特征（如位置、网络等） |

行为类型权重（用于训练）：

| 行为 | 权重 | 说明 |
|------|------|------|
| `purchase` | 5 | 购买（最高权重） |
| `collect` | 3 | 收藏 |
| `share` | 3 | 分享 |
| `like` | 2 | 点赞 |
| `comment` | 2 | 评论 |
| `add_cart` | 2 | 加购 |
| `click` | 1 | 点击 |
| `view` | 1 | 浏览 |

behaviors.csv示例：
```csv
user_id,item_id,behavior_type,timestamp
u00001,i00001,click,1720000000
u00001,i00001,add_cart,1720000100
u00001,i00001,purchase,1720000200
u00002,i00002,view,1720000500
u00002,i00002,like,1720000600
```

> 💡 **提示**：如果没有真实数据，可以使用项目内置的模拟数据生成器：
> ```bash
> python tools/generate_sim_data.py --scenario ecommerce --num_users 5000 --num_items 2000 --num_behaviors 50000
> ```

---

## 🏋️ 训练模型

### 命令行训练

使用 `tools/train.py` 进行一键训练：

```bash
# 基础训练（电商场景，默认参数）
python tools/train.py --scenario ecommerce

# 完整参数示例
python tools/train.py \
  --scenario ecommerce \
  --data_dir data/ecommerce \
  --model_dir saved_models/ecommerce \
  --epochs 20 \
  --batch_size 256 \
  --lr 0.001 \
  --embedding_dim 16 \
  --hidden_dims "256,128,64" \
  --dropout 0.2 \
  --recall_topk 100 \
  --dssm_tower_dim 64 \
  --device auto \
  --seed 42
```

### 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--scenario` | ecommerce | 场景：ecommerce/news/video |
| `--data_dir` | data/{scenario} | 数据目录 |
| `--model_dir` | saved_models/{scenario} | 模型保存目录 |
| `--epochs` | 10 | DeepFM训练轮数 |
| `--batch_size` | 256 | 批次大小 |
| `--lr` | 0.001 | 学习率 |
| `--embedding_dim` | 16 | Embedding维度 |
| `--hidden_dims` | 256,128,64 | DNN隐藏层维度，逗号分隔 |
| `--dropout` | 0.2 | Dropout比例 |
| `--recall_topk` | 100 | 召回候选集大小 |
| `--dssm_tower_dim` | 64 | DSSM塔输出维度 |
| `--device` | auto | 设备：auto/cuda/cpu |
| `--seed` | 42 | 随机种子 |

### 训练输出说明

训练过程中会输出以下信息：

```
============================================================
  开始训练流程 - 场景: ecommerce
============================================================
[1/6] 加载和预处理数据...
  - 用户数: 1000, 物品数: 500, 行为数: 10000
[2/6] 构建特征工程Pipeline...
  - 特征处理完成
[3/6] 训练召回模型...
  - UserCF训练完成
  - ItemCF训练完成
  - 热度召回构建完成
  - DSSM双塔训练中...
  - DSSM训练完成
  - 构建FAISS向量索引...
[4/6] 训练DeepFM精排模型...
Epoch 1/10 - train_loss: 0.5234 - val_auc: 0.7823
Epoch 2/10 - train_loss: 0.3456 - val_auc: 0.8654
...
Epoch 10/10 - train_loss: 0.1123 - val_auc: 0.9901
[5/6] 初始化冷启动策略...
[6/6] 保存所有模型和配置...
============================================================
  训练完成！模型已保存到: saved_models/ecommerce
============================================================
```

训练完成后模型保存结构：
```
saved_models/ecommerce/
├── feature_pipeline/    # 特征工程Pipeline
├── recall/              # 召回模型
├── dssm_index/          # DSSM向量索引
├── ranker/              # DeepFM精排模型
└── coldstart/           # 冷启动模型
```

---

## 📈 离线评估

### 执行评估

训练完成后，使用 `tools/evaluate.py` 进行离线评估：

```bash
# 默认评估（电商场景）
python tools/evaluate.py --scenario ecommerce

# 完整参数示例
python tools/evaluate.py \
  --scenario ecommerce \
  --model_dir saved_models/ecommerce \
  --data_dir data/ecommerce \
  --output_dir evaluation_output/ecommerce \
  --topk 10 \
  --device auto
```

### 评估参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--scenario` | ecommerce | 场景 |
| `--model_dir` | saved_models/{scenario} | 模型目录 |
| `--data_dir` | data/{scenario} | 数据目录 |
| `--output_dir` | evaluation_output/{scenario} | 评估报告输出目录 |
| `--topk` | 10 | 评估TopK指标（如NDCG@10） |
| `--device` | auto | 设备 |

### 评估报告解读

评估完成后会在输出目录生成以下文件：
- `{scenario}_metrics.json`：详细指标JSON
- `{scenario}_eval_report.md`：Markdown格式评估报告
- `roc_curve.png`：ROC曲线图
- `train_curves.png`：训练损失/AUC曲线
- `feature_importance.png`：特征重要性图
- `model_comparison.png`：不同召回策略对比
- `rec_cases.png`：推荐案例示例

核心指标说明：

| 指标 | 含义 | 好的标准 |
|------|------|---------|
| **AUC** | ROC曲线下面积，衡量排序能力 | > 0.8 良好，> 0.9 优秀 |
| **NDCG@K** | 归一化折损累计增益，TopK排序质量 | 越高越好 |
| **HR@K** | 命中率，TopK中是否有正样本 | > 0.5 良好 |
| **Precision@K** | 精确率，TopK中正样本比例 | 越高越好 |
| **Recall@K** | 召回率，正样本被推荐到TopK的比例 | 越高越好 |
| **Coverage** | 覆盖率，推荐物品占总物品的比例 | > 0.3 良好（避免信息茧房） |
| **Diversity** | 多样性，推荐列表内部物品相似度 | 越高越好 |

---

## 🌐 API 接口调用

服务启动后，可以通过 HTTP 请求调用API接口。

### 统一返回格式

所有接口统一返回JSON格式：

```json
{
  "code": 0,
  "message": "success",
  "data": { ... },
  "timestamp": 1720000000
}
```

错误码说明：
| code | 说明 |
|------|------|
| 0 | 成功 |
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |
| 503 | 模型未加载 |

---

### 1. 健康检查

**接口**：`GET /api/health`

**说明**：检查服务是否正常运行

**curl示例**：
```bash
curl http://localhost:8000/api/health
```

**Python示例**：
```python
import requests
resp = requests.get("http://localhost:8000/api/health")
print(resp.json())
```

**返回示例**：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "status": "ok",
    "scenario": "ecommerce",
    "model_loaded": true,
    "version": "1.0.0"
  },
  "timestamp": 1720000000
}
```

---

### 2. 单用户推荐

**接口**：`POST /api/recommend`

**说明**：为单个用户生成个性化推荐列表

**请求参数**：
```json
{
  "user_id": "u00001",
  "top_k": 10,
  "user_features": {},
  "candidate_items": [],
  "exclude_interacted": true
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| user_id | string | 是 | 用户ID |
| top_k | int | 否 | 返回推荐数量，默认10 |
| user_features | dict | 否 | 用户特征（新用户冷启动使用） |
| candidate_items | list | 否 | 指定候选物品集（默认从全库召回） |
| exclude_interacted | bool | 否 | 是否排除已交互物品，默认true |

**curl示例**：
```bash
curl -X POST http://localhost:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u00001", "top_k": 5}'
```

**Python示例**：
```python
import requests

resp = requests.post(
    "http://localhost:8000/api/recommend",
    json={"user_id": "u00001", "top_k": 5}
)
result = resp.json()
print(result)
```

**返回示例**：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "user_id": "u00001",
    "recommendations": [
      {
        "item_id": "i00023",
        "score": 0.9234,
        "reason": "基于您的兴趣推荐",
        "recall_source": "dssm"
      },
      {
        "item_id": "i00156",
        "score": 0.8756,
        "reason": "相似用户也喜欢",
        "recall_source": "user_cf"
      }
    ],
    "is_cold_start": false,
    "request_id": "req_xxx"
  },
  "timestamp": 1720000000
}
```

---

### 3. 批量推荐

**接口**：`POST /api/recommend/batch`

**说明**：批量为多个用户生成推荐，适合离线批量计算

**请求参数**：
```json
{
  "user_ids": ["u00001", "u00002", "u00003"],
  "top_k": 10,
  "exclude_interacted": true
}
```

**curl示例**：
```bash
curl -X POST http://localhost:8000/api/recommend/batch \
  -H "Content-Type: application/json" \
  -d '{"user_ids": ["u00001", "u00002"], "top_k": 5}'
```

**返回示例**：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "results": [
      {
        "user_id": "u00001",
        "recommendations": [ ... ]
      },
      {
        "user_id": "u00002",
        "recommendations": [ ... ]
      }
    ],
    "total": 2,
    "request_id": "req_xxx"
  }
}
```

---

### 4. 物品相似度推荐（看了又看/买了又买）

**接口**：`POST /api/similar`

**说明**：推荐与指定物品相似的物品，用于"相关推荐"、"看了又看"等场景

**请求参数**：
```json
{
  "item_id": "i00001",
  "top_k": 10,
  "user_id": null
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| item_id | string | 是 | 基准物品ID |
| top_k | int | 否 | 返回数量，默认10 |
| user_id | string | 否 | 用户ID（如果提供会做个性化重排） |

**curl示例**：
```bash
curl -X POST http://localhost:8000/api/similar \
  -H "Content-Type: application/json" \
  -d '{"item_id": "i00001", "top_k": 5}'
```

**返回示例**：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "item_id": "i00001",
    "similar_items": [
      {
        "item_id": "i00045",
        "score": 0.8923,
        "reason": "相似商品"
      }
    ],
    "request_id": "req_xxx"
  }
}
```

---

### 5. 热门榜单

**接口**：`GET /api/hot`

**说明**：获取热门物品榜单，新用户冷启动或首页兜底使用

**请求参数（Query参数）**：
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| category | string | 否 | 分类筛选 |
| top_k | int | 否 | 返回数量，默认20 |

**curl示例**：
```bash
# 全品类热门
curl "http://localhost:8000/api/hot?top_k=10"

# 指定分类热门
curl "http://localhost:8000/api/hot?category=手机&top_k=10"
```

**Python示例**：
```python
resp = requests.get("http://localhost:8000/api/hot", params={"category": "手机", "top_k": 10})
print(resp.json())
```

**返回示例**：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "hot_items": [
      {
        "item_id": "i00089",
        "score": 15234,
        "hot_score": 0.9876,
        "category": "手机"
      }
    ],
    "category": null,
    "request_id": "req_xxx"
  }
}
```

---

### 6. 用户行为反馈

**接口**：`POST /api/feedback`

**说明**：上报用户行为反馈，用于冷启动Bandit学习和模型在线更新

**请求参数**：
```json
{
  "user_id": "u00001",
  "item_id": "i00023",
  "behavior_type": "click",
  "context": {},
  "timestamp": 1720000000
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| user_id | string | 是 | 用户ID |
| item_id | string | 是 | 物品ID |
| behavior_type | string | 是 | 行为类型：click/view/like/purchase等 |
| context | dict | 否 | 上下文信息 |
| timestamp | int | 否 | 时间戳，默认当前时间 |

**curl示例**：
```bash
curl -X POST http://localhost:8000/api/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "u00001",
    "item_id": "i00023",
    "behavior_type": "click"
  }'
```

**返回示例**：
```json
{
  "code": 0,
  "message": "feedback received",
  "data": {
    "status": "ok"
  }
}
```

---

## 🎯 单用户推荐演示

使用Python完整演示单用户推荐流程：

```python
import requests

BASE_URL = "http://localhost:8000"

# 1. 检查服务健康
health = requests.get(f"{BASE_URL}/api/health").json()
print("服务状态:", health["data"]["status"])

# 2. 获取热门榜单
hot = requests.get(f"{BASE_URL}/api/hot", params={"top_k": 3}).json()
print("\n热门商品Top3:")
for item in hot["data"]["hot_items"]:
    print(f"  - {item['item_id']}: 热度={item['hot_score']:.4f}")

# 3. 为老用户推荐
user_id = "u00001"
rec = requests.post(
    f"{BASE_URL}/api/recommend",
    json={"user_id": user_id, "top_k": 5}
).json()

print(f"\n用户 {user_id} 的个性化推荐:")
for i, item in enumerate(rec["data"]["recommendations"], 1):
    print(f"  {i}. {item['item_id']}: 分数={item['score']:.4f}, 来源={item['recall_source']}")

# 4. 相关商品推荐
item_id = "i00001"
similar = requests.post(
    f"{BASE_URL}/api/similar",
    json={"item_id": item_id, "top_k": 3}
).json()

print(f"\n商品 {item_id} 的相似推荐:")
for item in similar["data"]["similar_items"]:
    print(f"  - {item['item_id']}: 相似度={item['score']:.4f}")

# 5. 模拟用户点击反馈
requests.post(
    f"{BASE_URL}/api/feedback",
    json={
        "user_id": user_id,
        "item_id": rec["data"]["recommendations"][0]["item_id"],
        "behavior_type": "click"
    }
)
print("\n已上报点击反馈")

# 6. 新用户冷启动推荐
new_user_rec = requests.post(
    f"{BASE_URL}/api/recommend",
    json={
        "user_id": "new_user_001",
        "top_k": 5,
        "user_features": {
            "age": 28,
            "gender": "female",
            "city": "北京"
        }
    }
).json()

print(f"\n新用户冷启动推荐 (is_cold_start={new_user_rec['data']['is_cold_start']}):")
for item in new_user_rec["data"]["recommendations"]:
    print(f"  - {item['item_id']}: 分数={item['score']:.4f}")
```

---

## 🔧 二次开发指南概览

如需进行二次开发（新增场景、新增算法等），请参考：
- **[迭代拓展指南](extension.md)**：详细介绍如何新增场景、召回策略、排序模型、特征、评估指标等
- **[系统架构与算法原理](architecture.md)**：深入了解各模块架构和算法原理
- **[运维手册](operations.md)**：生产环境运维、监控、故障排查
