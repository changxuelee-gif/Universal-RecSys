# 🚀 迭代拓展指南

本文档介绍如何对推荐系统进行二次开发，包括新增业务场景、新增召回策略、新增排序模型、新增特征类型、新增评估指标等。

---

## 🎬 新增业务场景

当前系统预置了电商（ecommerce）、资讯（news）、短视频（video）三个场景，你可以轻松新增其他场景（如音乐、直播、小说、社交等）。

### 新增场景步骤

#### 步骤1：在配置中注册场景

在场景配置中添加新场景定义，主要包括：
- 场景名称标识
- 用户特征列表
- 物品特征列表
- 行为类型及权重
- 专属评估指标

#### 步骤2：创建场景专属指标类（可选）

如果需要场景专属的业务指标，在 `universal_recsys/evaluation/` 下创建新文件：

```python
# universal_recsys/evaluation/music_metrics.py
from .base_metrics import BaseScenarioMetrics

class MusicMetrics(BaseScenarioMetrics):
    """音乐场景专属指标"""
    
    def __init__(self):
        super().__init__()
        self.scenario = "music"
    
    def calculate_scenario_metrics(self, predictions, labels, items_df=None):
        """计算音乐场景专属指标"""
        metrics = {}
        
        # 示例：完播率、收藏率、分享率等
        # metrics['complete_play_rate'] = ...
        # metrics['collect_rate'] = ...
        
        return metrics
```

#### 步骤3：准备场景数据

在 `data/{scenario}/` 目录下准备三个CSV文件：
- `users.csv`：用户特征
- `items.csv`：物品特征
- `behaviors.csv`：行为日志

字段规范参考 [使用指南-数据准备](usage.md#数据准备)。

#### 步骤4：训练和启动服务

```bash
# 训练新场景模型
python tools/train.py --scenario music

# 启动新场景服务
python api.py --scenario music
```

#### 步骤5：注册场景（代码修改点汇总）

需要修改/新增的文件：
1. `configs/default.yaml`：添加新场景配置
2. `universal_recsys/evaluation/{scenario}_metrics.py`：场景专属指标（可选）
3. `universal_recsys/evaluation/__init__.py`：注册新指标类
4. （可选）特征模板：如果场景特征差异大，可自定义特征构建逻辑

---

## 🔍 新增召回策略

系统预置了UserCF、ItemCF、热度召回、DSSM双塔四种召回策略，你可以新增其他召回算法（如YouTubeDNN、GraphSAGE、SSR等）。

### 召回基类说明

所有召回策略继承自 `BaseRecall` 基类（`universal_recsys/recall/base_recall.py`），需要实现以下核心方法：

```python
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple

class BaseRecall(ABC):
    """召回基类"""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def train(self, user_df, item_df, behavior_df):
        """训练召回模型"""
        pass
    
    @abstractmethod
    def recall(self, user_id: str, top_k: int = 100, **kwargs) -> List[Tuple[str, float]]:
        """为用户召回候选物品"""
        pass
    
    def save(self, path: str):
        """保存模型"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> 'BaseRecall':
        """加载模型"""
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)
```

### 新增召回示例：YouTubeDNN召回

以新增YouTubeDNN召回为例：

#### 步骤1：创建召回类文件

新建 `universal_recsys/recall/youtube_dnn.py`：

```python
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Dict
from .base_recall import BaseRecall

class YouTubeDNNTower(nn.Module):
    """YouTubeDNN用户塔"""
    def __init__(self, user_feature_dims: Dict[str, int], embedding_dim: int = 64, hidden_dims: List[int] = [256, 128]):
        super().__init__()
        # 用户特征Embedding层
        self.embeddings = nn.ModuleDict()
        input_dim = 0
        for feat, vocab_size in user_feature_dims.items():
            self.embeddings[feat] = nn.Embedding(vocab_size, embedding_dim)
            input_dim += embedding_dim
        
        # MLP层
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, embedding_dim))
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        emb_list = []
        for feat, tensor in user_features.items():
            emb_list.append(self.embeddings[feat](tensor))
        x = torch.cat(emb_list, dim=-1)
        return self.mlp(x)


class YouTubeDNNRecall(BaseRecall):
    """YouTubeDNN召回"""
    
    def __init__(self, embedding_dim: int = 64, hidden_dims: List[int] = [256, 128]):
        super().__init__(name="youtube_dnn")
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        self.user_tower = None
        self.item_embeddings = None
        self.item_id_map = {}
        self.user_encoder = None
    
    def train(self, user_df, item_df, behavior_df, epochs: int = 10, lr: float = 0.001, batch_size: int = 256):
        """训练YouTubeDNN模型"""
        # 1. 特征编码
        # 2. 构建用户塔和物品向量
        # 3. 训练（多分类，每个物品是一个类）
        # 4. 离线计算所有物品向量
        # 5. 构建检索索引（可选，使用FAISS）
        # 具体实现参考dssm.py
        pass
    
    def recall(self, user_id: str, top_k: int = 100, **kwargs) -> List[Tuple[str, float]]:
        """召回候选"""
        # 1. 获取用户特征
        # 2. 过用户塔得到用户向量
        # 3. 检索最近邻物品
        # 4. 返回 [(item_id, score), ...]
        pass
    
    def save(self, path: str):
        """保存模型"""
        import pickle
        import torch
        torch.save(self.user_tower.state_dict(), f"{path}/youtube_dnn_user_tower.pth")
        np.save(f"{path}/item_embeddings.npy", self.item_embeddings)
        with open(f"{path}/youtube_dnn_meta.pkl", 'wb') as f:
            pickle.dump({
                'item_id_map': self.item_id_map,
                'embedding_dim': self.embedding_dim,
                'hidden_dims': self.hidden_dims
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'YouTubeDNNRecall':
        """加载模型"""
        import pickle
        import torch
        import numpy as np
        instance = cls()
        with open(f"{path}/youtube_dnn_meta.pkl", 'rb') as f:
            meta = pickle.load(f)
        instance.item_id_map = meta['item_id_map']
        instance.embedding_dim = meta['embedding_dim']
        instance.hidden_dims = meta['hidden_dims']
        # 加载模型权重
        # instance.user_tower = YouTubeDNNTower(...)
        # instance.user_tower.load_state_dict(torch.load(...))
        instance.item_embeddings = np.load(f"{path}/item_embeddings.npy")
        return instance
```

#### 步骤2：在召回工厂中注册

修改 `universal_recsys/recall/recall_factory.py`，导入新召回类并在工厂方法中添加：

```python
from .youtube_dnn import YouTubeDNNRecall

class RecallFactory:
    @staticmethod
    def create_recall(recall_type: str, **kwargs) -> BaseRecall:
        if recall_type == "user_cf":
            return UserCFRecall(**kwargs)
        elif recall_type == "item_cf":
            return ItemCFRecall(**kwargs)
        elif recall_type == "hot":
            return HotRecall(**kwargs)
        elif recall_type == "dssm":
            return DSSMRecall(**kwargs)
        elif recall_type == "youtube_dnn":  # 新增
            return YouTubeDNNRecall(**kwargs)
        else:
            raise ValueError(f"Unknown recall type: {recall_type}")
```

#### 步骤3：在多路召回配置中添加

修改配置或 `multi_recall.py`，将新召回加入多路融合：

```python
# 在 MultiRecall 初始化中添加
self.recalls = [
    RecallFactory.create_recall("user_cf"),
    RecallFactory.create_recall("item_cf"),
    RecallFactory.create_recall("hot"),
    RecallFactory.create_recall("dssm"),
    RecallFactory.create_recall("youtube_dnn"),  # 新增
]
# 配置各路召回权重
self.weights = {
    "user_cf": 0.2,
    "item_cf": 0.2,
    "hot": 0.1,
    "dssm": 0.3,
    "youtube_dnn": 0.2,  # 新增
}
```

---

## 📊 新增排序模型

当前使用DeepFM作为精排模型，你可以新增其他排序模型（如Wide&Deep、DIN、DCN、xDeepFM等）。

### 排序基类说明

排序模型需要实现训练、预测、保存、加载接口。可以参考 `universal_recsys/ranking/deepfm.py` 的实现。

### 新增排序模型示例：Wide&Deep

#### 步骤1：创建模型文件

新建 `universal_recsys/ranking/wide_deep.py`：

```python
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List

class Wide(nn.Module):
    """Wide部分：一阶特征交叉"""
    def __init__(self, wide_feature_dims: int):
        super().__init__()
        self.linear = nn.Linear(wide_feature_dims, 1)
    
    def forward(self, x_wide: torch.Tensor) -> torch.Tensor:
        return self.linear(x_wide)


class Deep(nn.Module):
    """Deep部分：DNN高阶交叉"""
    def __init__(self, deep_input_dim: int, hidden_dims: List[int] = [256, 128], dropout: float = 0.2):
        super().__init__()
        layers = []
        input_dim = deep_input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x_deep: torch.Tensor) -> torch.Tensor:
        return self.mlp(x_deep)


class WideDeep(nn.Module):
    """Wide&Deep模型"""
    def __init__(self, num_features: Dict[str, int], embedding_dim: int = 16, 
                 hidden_dims: List[int] = [256, 128], dropout: float = 0.2):
        super().__init__()
        
        # Embedding层
        self.embeddings = nn.ModuleDict()
        for feat, vocab_size in num_features['sparse_features'].items():
            self.embeddings[feat] = nn.Embedding(vocab_size, embedding_dim)
        
        # Wide部分输入维度（离散特征one-hot + 连续特征）
        wide_dim = sum(num_features['sparse_features'].values()) + num_features['dense_features']
        self.wide = Wide(wide_dim)
        
        # Deep部分输入维度
        deep_dim = len(num_features['sparse_features']) * embedding_dim + num_features['dense_features']
        self.deep = Deep(deep_dim, hidden_dims, dropout)
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, sparse_features: Dict[str, torch.Tensor], dense_features: torch.Tensor) -> torch.Tensor:
        # Wide部分
        # 实际实现中需要构造one-hot等
        # 这里是简化版
        
        # Deep部分：拼接Embedding和连续特征
        emb_list = []
        for feat, tensor in sparse_features.items():
            emb_list.append(self.embeddings[feat](tensor))
        deep_input = torch.cat(emb_list + [dense_features], dim=-1)
        
        wide_out = self.wide(...)  # 需要构造wide输入
        deep_out = self.deep(deep_input)
        
        output = self.sigmoid(wide_out + deep_out)
        return output.squeeze(-1)
```

#### 步骤2：创建对应的Trainer和Predictor（可选）

参考 `ranker_trainer.py` 和 `ranker_predictor.py`，为新模型创建训练器和预测器，或修改现有代码支持多模型切换。

#### 步骤3：在配置中添加模型选择

在 `configs/default.yaml` 中添加模型配置项：

```yaml
ranking:
  model_type: "deepfm"  # 可选: deepfm, wide_deep, din, dcn
  embedding_dim: 16
  hidden_dims: [256, 128, 64]
  dropout: 0.2
```

在训练代码中根据配置选择模型：
```python
if config['ranking']['model_type'] == 'deepfm':
    model = DeepFM(...)
elif config['ranking']['model_type'] == 'wide_deep':
    model = WideDeep(...)
```

---

## 🧩 新增特征类型

系统的特征工程模块位于 `universal_recsys/features/`，支持灵活扩展新特征。

### 特征工程架构

```
feature_builder.py (总入口)
├── data_cleaner.py     # 数据清洗
├── missing_handler.py  # 缺失值处理
├── feature_encoder.py  # 特征编码（标签编码、多热编码）
├── feature_normalizer.py # 归一化
├── feature_selector.py # 特征选择
├── user_features.py    # 用户特征构造
├── item_features.py    # 物品特征构造
└── context_features.py # 上下文特征构造
```

### 新增特征示例：用户行为序列特征

以添加用户最近N次点击物品序列特征为例：

#### 步骤1：在特征构建器中添加新特征

修改 `universal_recsys/features/user_features.py`：

```python
import pandas as pd
import numpy as np
from collections import defaultdict

def build_user_sequence_features(behavior_df: pd.DataFrame, seq_len: int = 10) -> pd.DataFrame:
    """构建用户行为序列特征"""
    # 按用户和时间排序
    behavior_df = behavior_df.sort_values(['user_id', 'timestamp'])
    
    user_seqs = defaultdict(list)
    for _, row in behavior_df.iterrows():
        uid = row['user_id']
        iid = row['item_id']
        user_seqs[uid].append(iid)
    
    # 取最近seq_len个
    seq_features = {}
    for uid, seq in user_seqs.items():
        # 截断/填充到固定长度
        recent = seq[-seq_len:]
        if len(recent) < seq_len:
            recent = [0] * (seq_len - len(recent)) + recent
        seq_features[uid] = {f'click_seq_{i}': recent[i] for i in range(seq_len)}
    
    return pd.DataFrame.from_dict(seq_features, orient='index').reset_index().rename(columns={'index': 'user_id'})
```

#### 步骤2：在FeaturePipeline中集成

修改 `feature_builder.py`，在构建用户特征时调用新函数：

```python
from .user_features import build_user_sequence_features  # 新增

class FeatureBuilder:
    def build_features(self, user_df, item_df, behavior_df):
        # ... 现有特征构建逻辑 ...
        
        # 新增：序列特征
        user_seq_feats = build_user_sequence_features(behavior_df, seq_len=10)
        user_df = user_df.merge(user_seq_feats, on='user_id', how='left')
        
        # ... 后续编码、归一化 ...
```

#### 步骤3：如果是序列特征，模型需要对应支持

序列特征通常用于DIN/DIEN等带注意力机制的模型，DeepFM默认不处理变长序列，如需使用序列特征：
- 简单方案：作为普通类别特征（如上例，每个位置一个特征）
- 进阶方案：使用DIN模型，加入Attention层处理序列

---

## 📈 新增评估指标

### 新增自定义指标

在 `universal_recsys/evaluation/ranking_metrics.py`（基础排序指标）或对应场景指标文件中添加新指标。

示例：添加MAP（Mean Average Precision）指标：

```python
# 在 ranking_metrics.py 中添加
import numpy as np
from typing import List

def mean_average_precision(predicted: List[List[str]], ground_truth: List[List[str]], k: int = 10) -> float:
    """
    计算MAP@K
    predicted: 每个用户的推荐列表 [[item1, item2, ...], ...]
    ground_truth: 每个用户的正样本列表 [[item_a, item_b, ...], ...]
    """
    aps = []
    for pred, gt in zip(predicted, ground_truth):
        if len(gt) == 0:
            continue
        pred_k = pred[:k]
        hits = 0
        sum_precisions = 0
        for i, item in enumerate(pred_k):
            if item in gt:
                hits += 1
                sum_precisions += hits / (i + 1)
        ap = sum_precisions / min(len(gt), k)
        aps.append(ap)
    return np.mean(aps) if aps else 0.0
```

然后在 `evaluator.py` 中调用并加入报告：

```python
from .ranking_metrics import mean_average_precision  # 新增

class Evaluator:
    def evaluate(self, recommender, test_data):
        # ... 现有指标计算 ...
        
        # 新增MAP
        map_score = mean_average_precision(pred_lists, gt_lists, k=10)
        metrics['MAP@10'] = map_score
        
        return metrics
```

---

## 📝 代码规范

为了保持代码可维护性，请遵循以下规范。

### 注释规范

```python
# 1. 文件头部：说明模块功能
"""
DSSM双塔召回模型
实现基于双塔结构的深度语义匹配召回，支持In-batch负采样训练
"""

# 2. 类注释：说明类用途、核心方法
class DSSMRecall(BaseRecall):
    """
    DSSM双塔召回模型
    
    分别构建用户塔和物品塔，将用户和物品映射到同一向量空间，
    通过向量内积计算相似度，训练采用In-batch负采样对比学习。
    
    Attributes:
        embedding_dim: 向量维度
        user_tower: 用户塔网络
        item_tower: 物品塔网络
    """
    
    # 3. 方法注释：说明功能、参数、返回值
    def train(self, user_df, item_df, behavior_df, epochs=10, lr=0.001):
        """
        训练DSSM模型
        
        Args:
            user_df: 用户特征DataFrame，需包含user_id
            item_df: 物品特征DataFrame，需包含item_id
            behavior_df: 行为日志DataFrame
            epochs: 训练轮数
            lr: 学习率
            
        Returns:
            self: 训练好的模型实例
        """
        pass
```

### 模块规范

```
新增模块/文件时：
1. 继承基类（如BaseRecall、BaseColdStart），保持接口一致
2. 实现save/load方法，确保模型可持久化
3. 与现有模块的输入输出格式保持一致
4. 在工厂类中注册新增实现
5. 添加__init__.py导出
```

### Git提交规范

使用Conventional Commits规范：

```
feat: 新增YouTubeDNN召回策略
fix: 修复DeepFM多GPU训练时的设备问题
docs: 更新部署文档
refactor: 重构特征工程Pipeline
test: 添加冷启动单元测试
chore: 升级依赖版本
```

---

## ✅ 二次开发检查清单

新增功能后，请检查：

- [ ] 代码注释完整（类、方法、关键逻辑）
- [ ] 模型可正确保存和加载
- [ ] 不破坏现有功能（全链路跑通）
- [ ] 新增模块在工厂中正确注册
- [ ] 配置文件添加对应配置项
- [ ] 离线评估能正常运行
- [ ] API服务可正常启动并调用
- [ ] （可选）添加单元测试
- [ ] （可选）更新文档

---

## 💡 进阶扩展方向

除了上述基础扩展，还可以考虑以下进阶方向：

### 1. 特征平台化
- 特征服务化，线上线下特征一致性
- 特征版本管理
- 实时特征（Flink计算用户实时行为）

### 2. 在线学习
- 实时收集反馈，在线更新模型
- FTRL等在线学习算法
- 模型热更新，无需重启服务

### 3. 重排层
- MMR多样性重排
- 业务规则干预（如保量、去重、拉黑）
- 上下文感知重排（时间、位置、场景）

### 4. 多目标排序
- 同时预测CTR、CVR、停留时长等多目标
- MMoE/PLE等多任务模型
- 多目标加权融合

### 5. 图神经网络召回
- PinSAGE、GraphSAGE等图召回
- 利用用户-物品交互图捕捉高阶协同信号
- 需要构建图数据库或邻接矩阵

### 6. 强化学习推荐
- 用强化学习优化长期收益（如留存、LTV）
- 列表级推荐优化
- 在线探索利用平衡
