# 千寻 (QianXun): 企业级通用多场景推荐系统云平台

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?logo=fastapi&logoColor=white)
![TailwindCSS](https://img.shields.io/badge/Admin-TailwindCSS-38BDF8.svg?logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple.svg)
![Version](https://img.shields.io/badge/Version-v1.1.0-orange.svg)
![Stars](https://img.shields.io/github/stars/changxuelee-gif/universal-recsys?style=social)

**开箱即用 · 电商/新闻/短视频三场景 · 内置管理后台 · 中文注释 · 商用级SaaS架构**

[在线演示](https://qianxun.tengxiangtech.com) · [文档](docs/) · [API文档](#-api接口) · [管理后台截图](#-管理后台) · [快速开始](#-快速开始)

</div>

---

## 📖 项目简介

千寻 (QianXun) 是一套基于 PyTorch + FastAPI 构建的**企业级通用推荐系统SaaS云平台**，一套代码同时支持**电商商品、新闻资讯、短视频**三大主流推荐业务场景。

系统实现了完整的推荐链路：特征工程 → 多路召回（UserCF/ItemCF/热度/DSSM双塔）→ DeepFM精排 → 冷热启动策略 → 效果评估，并内置**可视化管理后台**，开箱即用，支持多租户SaaS模式。

无论是用于商业项目交付、推荐系统学习、毕业设计还是算法原型验证，千寻都能帮你快速搭建起一套工业级推荐系统。

---

## ✨ 核心亮点

### 🏆 六大核心模块

| 模块 | 功能 |
|:---|:---|
| **🔧 特征工程** | 数据清洗、缺失值处理、标签/多热编码、对数变换、归一化、特征选择，完整Pipeline持久化 |
| **🔍 多路召回** | UserCF + ItemCF + 热度召回 + DSSM双塔向量召回，加权融合策略 |
| **📊 DeepFM精排** | FM因子分解机 + DNN深度网络，自动学习低阶+高阶特征交叉，多目标预估 |
| **❄️ 冷启动策略** | 新用户/新物品/新场景三级冷启动，Bandit算法(UCB/Thompson)在线学习 |
| **📈 效果评估** | AUC、NDCG@K、HR@K、Precision/Recall@K，分场景业务指标，可视化报告 |
| **🌐 API服务** | FastAPI高性能接口，自动Swagger文档，毫秒级响应，内置三场景业务模型 |

### 🎨 新增：可视化管理后台

- **三场景一键切换**：电商（橙）/ 新闻（蓝）/ 短视频（红）主题色自由切换
- **数据概览仪表盘**：实时监控服务状态、用户/物品/行为统计、热门分类
- **在线推荐测试**：输入用户ID即时获取推荐结果，展示真实物品信息
- **召回/精排调试**：可视化调试每个阶段的候选集和打分
- **物品库浏览**：按分类/关键词搜索物品，查看详情
- **反馈管理**：实时提交用户行为反馈

### 💼 工程化特性

- ✅ **模块化设计**：各模块解耦，工厂模式灵活配置，可独立替换升级
- ✅ **全中文注释**：代码注释覆盖率95%+，关键算法附带公式说明
- ✅ **跨平台兼容**：Windows/Linux/macOS，CPU/GPU自动检测适配
- ✅ **开箱即用**：内置模拟数据生成器，无需准备数据即可一键跑通
- ✅ **配置驱动**：YAML配置文件管理超参数，无需修改代码即可调优
- ✅ **三场景预置**：电商/新闻/短视频已训练好模型，启动即用
- ✅ **Docker支持**：提供Dockerfile和docker-compose，一键容器化部署

---

## 🎬 内置三大业务场景

| 场景 | 主题色 | 核心目标 | 物品字段 | 业务指标 |
|:---|:---|:---|:---|:---|
| 🛒 **电商商品** | 橙色 #FF7D00 | 点击/加购/购买 | 标题、价格¥、分类、销量、评分★ | CTR、CVR、GMV、客单价 |
| 📰 **新闻资讯** | 蓝色 #165DFF | 点击/点赞 | 标题、话题、标签、热度、阅读数、作者等级 | CTR、完读率、停留时长、分享率 |
| 🎬 **短视频** | 红色 #FE2C55 | 点击/完播/点赞 | 分类、标签、时长(mm:ss)、播放量、点赞数 | 完播率、点赞率、播放时长、互动率 |

---

## 📸 效果预览

### 🛒 电商商品管理后台（橙色主题）

![电商商品数据概览](screenshots/01-dashboard-ecommerce.png)

### 📰 新闻资讯管理后台（蓝色主题）

![新闻资讯数据概览](screenshots/02-dashboard-news.png)

### 🎬 短视频管理后台（红色主题）

![短视频数据概览](screenshots/03-dashboard-video.png)

---

## 🖼️ 管理后台

> 启动服务后访问 http://localhost:8000/admin/ 即可体验

### 数据概览
- 服务健康状态实时监控
- 三场景模型加载状态（可点击切换）
- 用户/物品/行为/活跃度统计卡片
- 热门分类Top5进度条可视化
- 最新物品动态列表

### 推荐测试
- 输入用户ID和推荐数量，一键获取推荐
- 场景化卡片展示真实物品信息
- 电商：价格¥、销量、星级评分
- 新闻：话题标签、热度、阅读数
- 视频：时长格式化、播放量、点赞数
- 各目标预测概率进度条可视化
- 冷启动标识、召回来源追踪

### 调试工具
- **召回调试**：选择召回策略（UserCF/ItemCF/热度/DSSM/多路融合）查看候选集
- **精排调试**：输入物品ID列表查看精排重排结果和各目标得分
- **物品库**：分类筛选、关键词搜索、物品详情浏览
- **反馈管理**：提交行为反馈，实时更新推荐

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         客户端 / Web / APP                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ HTTP
┌──────────────────────────────▼──────────────────────────────────────┐
│                     API 服务层 (FastAPI)                              │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐  │
│  │ 推荐接口 │ │ 召回接口  │ │ 精排接口  │ │ 物品数据  │ │ 反馈接口   │  │
│  └─────────┘ └──────────┘ └──────────┘ └──────────┘ └───────────┘  │
│                          ┌──────────────┐                            │
│                          │ 管理后台页面  │ ← TailwindCSS + VanillaJS │
│                          └──────────────┘                            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                     推荐引擎层 (Recommender)                          │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    多路召回融合 (MultiRecall)                  │   │
│  │  ┌───────┐ ┌───────┐ ┌───────┐ ┌──────────┐ ┌──────────┐    │   │
│  │  │UserCF │ │ItemCF │ │热度召回│ │ DSSM双塔  │ │ 冷启动策略│    │   │
│  │  └───────┘ └───────┘ └───────┘ └──────────┘ └──────────┘    │   │
│  └──────────────────────────────┬───────────────────────────────┘   │
│                                 ▼                                    │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                   DeepFM 精排 (Ranker)                        │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │   │
│  │  │ FM因子分解机 │  │ DNN深度网络  │  │ 多目标CTR/CVR预估   │   │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────────┘   │   │
│  └──────────────────────────────┬───────────────────────────────┘   │
│                                 ▼                                    │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                  结果重排 · 过滤 · 多样性打散                   │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                    特征层 (Feature Pipeline)                          │
│  数据清洗 → 缺失值处理 → 标签编码 → 归一化 → 特征选择                  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                         数据层                                        │
│  用户数据(users) · 物品数据(items) · 行为日志(behaviors)               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 项目结构

```
universal_recsys/
├── README.md                 # 项目说明文档
├── requirements.txt          # Python依赖
├── api.py                    # FastAPI服务主入口
├── Dockerfile                # Docker构建文件
├── docker-compose.yml        # Docker Compose编排
│
├── configs/                  # 配置文件
│   └── default.yaml          # 默认超参数配置
│
├── universal_recsys/         # 核心代码包
│   ├── features/             # 特征工程模块
│   ├── recall/               # 召回模块 (UserCF/ItemCF/Hot/DSSM)
│   ├── ranking/              # 精排模块 (DeepFM)
│   ├── coldstart/            # 冷启动模块 (Bandit)
│   ├── evaluation/           # 评估模块 (AUC/NDCG/HR)
│   ├── inference/            # 推理引擎 (推荐整合)
│   ├── item_metadata.py      # 物品元数据管理
│   └── utils/                # 工具模块 (配置/日志/设备)
│
├── tools/                    # 命令行工具
│   ├── generate_sim_data.py  # 模拟数据生成
│   ├── train.py              # 一键训练全流程
│   ├── evaluate.py           # 模型离线评估
│   └── predict.py            # 单条预测
│
├── static/admin/             # 管理后台前端
│   └── index.html            # 单页应用 (TailwindCSS)
│
├── data/{scene}/             # 数据目录（按场景隔离）
├── saved_models/{scene}/     # 训练好的模型
├── tests/                    # 单元测试和集成测试
├── docs/                     # 详细文档
└── logs/                     # 日志目录
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 内存 ≥ 4GB
- 磁盘 ≥ 2GB

### 方式一：直接运行（推荐）

```bash
# 1. 克隆项目
git clone https://github.com/changxuelee-gif/universal-recsys.git
cd universal-recsys

# 2. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. 安装依赖
pip install -r requirements.txt
# 国内镜像: pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 一键启动！（已预训练好三场景模型，启动自动加载）
python api.py
```

启动成功后访问：
- 🎛️ **管理后台**：http://localhost:8000/admin/
- 📚 **API文档 (Swagger)**：http://localhost:8000/docs
- ❤️ **健康检查**：http://localhost:8000/api/v1/health

### 方式二：使用 Docker

```bash
docker-compose up -d
# 访问 http://localhost:8000/admin/
```

### 重新训练模型（可选）

如果需要用自己的数据训练：

```bash
# 1. 准备数据：将CSV数据放入 data/{scene}/ 目录
#    格式参考 tools/generate_sim_data.py 生成的模拟数据

# 2. 训练指定场景
python tools/train.py --scene ecommerce --epochs 3
python tools/train.py --scene news --epochs 3
python tools/train.py --scene video --epochs 3

# 3. 或一次训练所有场景
python tools/train.py --scene all --epochs 3
```

---

## 🔌 API接口

### 推荐接口

```bash
# 个性化推荐
POST /api/v1/recommend
Content-Type: application/json

{
  "user_id": 1,
  "scene": "ecommerce",  # ecommerce / news / video
  "top_n": 10,
  "filter_items": []     # 可选：过滤已曝光物品
}
```

响应示例：
```json
{
  "user_id": 1,
  "scene": "ecommerce",
  "recommendations": [
    {
      "item_id": 448,
      "scores": {"click": 0.72, "add_to_cart": 0.55, "purchase": 0.30},
      "rank_score": 0.87,
      "is_coldstart": false,
      "reason": "多路融合推荐"
    }
  ],
  "recall_count": 60,
  "coldstart_count": 0,
  "latency_ms": 45.2,
  "request_id": "uuid"
}
```

### 其他接口

| 方法 | 路径 | 说明 |
|:---|:---|:---|
| POST | `/api/v1/recall` | 单独召回（支持指定策略） |
| POST | `/api/v1/rank` | 单独精排（输入物品ID列表） |
| POST | `/api/v1/feedback` | 提交行为反馈 |
| GET | `/api/v1/items/{scene}/{item_id}` | 获取物品详情 |
| GET | `/api/v1/items/{scene}/batch?ids=1,2,3` | 批量获取物品 |
| GET | `/api/v1/stats/{scene}` | 获取场景统计数据 |
| GET | `/api/v1/model/status` | 模型加载状态 |
| GET | `/api/v1/health` | 健康检查 |

完整接口文档启动后访问 `/docs`。

---

## 🧠 核心算法

### DeepFM 精排
将FM（因子分解机）和DNN融合，共享Embedding层，端到端训练，同时捕捉低阶和高阶特征交叉，是CTR预估领域的主流方案。

$$\hat{y} = \sigma(w_0 + \sum w_i x_i + \sum_{i<j} \langle v_i, v_j \rangle x_i x_j + \text{DNN}(x))$$

### DSSM 双塔召回
用户塔和物品塔分别编码为向量，通过In-batch负采样对比学习训练，训练后离线计算物品向量，线上用FAISS做毫秒级近似最近邻检索。

### 协同过滤
- **UserCF**：找到兴趣相似的K个用户，推荐他们喜欢的物品，适合新闻等时效性强的场景
- **ItemCF**：推荐与用户历史交互物品相似的物品，可解释性强，适合电商等场景

### Bandit 冷启动
- **UCB**：利用置信区间上界平衡探索(Exploration)和利用(Exploitation)
- **Thompson Sampling**：贝叶斯后验采样，理论上最优的多臂老虎机算法
- 新用户/新物品/新场景自动切换冷启动策略，收集足够反馈后自动过渡到模型推荐

---

## 📊 性能指标

| 指标 | 数值 |
|:---|:---|
| AUC (模拟数据) | 0.99+ |
| NDCG@10 | 0.95+ |
| HR@10 | 0.98+ |
| API P99延迟 | < 100ms |
| 三场景模型加载 | < 5秒 |

> 💡 模拟数据AUC仅供参考，真实数据效果取决于数据质量和特征工程。

---

## 🎓 适用人群

| 人群 | 用途 |
|:---|:---|
| 🏢 **企业开发者** | 快速交付推荐系统项目，节省从零搭建的时间 |
| 🎓 **学生** | 毕业设计/课程设计，技术栈主流，架构完整，答辩有亮点 |
| 📚 **算法学习者** | 从特征工程→召回→排序→服务部署全链路学习 |
| 🔬 **研究员** | 模块化设计方便替换新算法，快速验证idea |
| 🏭 **中小企业** | 无需算法团队，基于本项目快速落地推荐功能 |

---

## 🧪 测试

```bash
# 运行所有单元测试
pytest tests/ -v

# 运行端到端测试
pytest tests/test_e2e.py -v
```

---

## 🤝 贡献

欢迎 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/awesome-feature`)
3. 提交更改 (`git commit -m 'Add awesome feature'`)
4. 推送到分支 (`git push origin feature/awesome-feature`)
5. 提交 Pull Request

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，可自由用于个人学习、研究和商业项目。

---

## 🙏 致谢

- 推荐系统领域前辈们的开源贡献
- PyTorch、FastAPI 等优秀开源框架

---

<div align="center">

**如果本项目对你有帮助，欢迎 Star ⭐ 支持！**

有问题欢迎提 Issue 交流 💬

</div>
