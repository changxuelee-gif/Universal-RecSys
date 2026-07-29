# 📦 安装教程

本文档详细介绍如何在不同操作系统上安装和配置商业化通用推荐系统的运行环境。

---

## 📋 环境要求

### 硬件要求

| 配置项 | 最低配置 | 推荐配置 | 生产环境 |
|--------|---------|---------|---------|
| **CPU** | 任意现代双核CPU | 4核及以上 | 8核及以上 |
| **内存** | 4GB RAM | 8GB RAM | 16GB+ RAM |
| **GPU** | 无需GPU | NVIDIA GPU（4GB显存） | NVIDIA GPU（8GB+显存） |
| **磁盘** | 2GB可用空间 | 5GB可用空间 | 20GB+ SSD |
| **网络** | 需要联网下载依赖 | 稳定网络连接 | 高速网络连接 |

### 软件要求

| 软件 | 版本要求 | 说明 |
|------|---------|------|
| **Python** | 3.8 ~ 3.11 | 推荐3.9或3.10版本 |
| **pip** | 21.0+ | Python包管理器 |
| **操作系统** | Windows 10+/Linux/macOS | 64位操作系统 |
| **CUDA**（可选） | 11.3 ~ 12.1 | GPU加速需要 |

---

## 🪟 Windows 安装步骤

### 第一步：安装 Python

1. **下载 Python**
   - 访问 Python 官网：https://www.python.org/downloads/
   - 下载 Python 3.9 或 3.10 版本（64位）
   - 推荐下载：`Windows installer (64-bit)`

2. **安装 Python**
   - 运行安装程序
   - ⚠️ **重要**：勾选 "Add Python to PATH" 选项
   - 选择 "Install Now" 进行默认安装
   - 或选择 "Customize installation" 自定义安装路径

3. **验证安装**
   打开命令提示符（CMD）或 PowerShell，执行：
   ```bash
   python --version
   pip --version
   ```
   显示版本号即表示安装成功。

---

### 第二步：创建虚拟环境（推荐）

```bash
# 创建项目目录（如果还没有）
mkdir universal_recsys
cd universal_recsys

# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# CMD:
venv\Scripts\activate.bat

# PowerShell:
venv\Scripts\Activate.ps1

# 激活成功后，命令行前面会出现 (venv) 标识
```

> 💡 **PowerShell 执行策略问题**：
> 如果提示无法加载文件，执行以下命令（管理员权限）：
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

### 第三步：安装项目依赖

```bash
# 升级 pip
python -m pip install --upgrade pip

# 使用国内镜像源安装依赖（推荐，速度快）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 如果清华源有问题，也可以使用其他源：
# 阿里云：-i https://mirrors.aliyun.com/pypi/simple/
# 中科大：-i https://pypi.mirrors.ustc.edu.cn/simple/
```

---

## 🐧 Linux/macOS 安装步骤

### 第一步：检查 Python 版本

```bash
# 检查 Python 版本
python3 --version

# 如果没有 Python 3.8+，需要先安装
# Ubuntu/Debian:
sudo apt update
sudo apt install python3 python3-pip python3-venv

# CentOS/RHEL:
sudo yum install python3 python3-pip

# macOS (Homebrew):
brew install python@3.10
```

---

### 第二步：创建虚拟环境

```bash
# 进入项目目录
cd universal_recsys

# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate

# 激活成功后，命令行前面会出现 (venv) 标识
```

---

### 第三步：安装依赖

```bash
# 升级 pip
pip install --upgrade pip

# 安装依赖（国内镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 🚀 GPU 版本 PyTorch 安装（可选）

如果你有 NVIDIA 显卡并希望使用 GPU 加速训练和推理，请按照以下步骤安装 CUDA 版本的 PyTorch。

### 检查 CUDA 环境

```bash
# 检查是否有 NVIDIA 显卡
nvidia-smi

# 如果显示显卡信息和 CUDA 版本，说明驱动已安装
# 查看 CUDA Version 那一栏的版本号
```

### PyTorch 与 CUDA 版本对应

| PyTorch 版本 | 支持 CUDA 版本 |
|-------------|---------------|
| 2.0.x | 11.7, 11.8 |
| 2.1.x | 11.8, 12.1 |
| 2.2.x | 11.8, 12.1 |
| 2.3.x+ | 11.8, 12.1, 12.4 |

### 安装 GPU 版本 PyTorch

首先卸载 CPU 版本（如果已安装）：
```bash
pip uninstall torch torchvision torchaudio -y
```

然后安装对应 CUDA 版本：

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 验证 GPU 是否可用

安装完成后，执行以下命令验证：
```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU数量: {torch.cuda.device_count()}'); print(f'GPU名称: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"无\"}')"
```

如果输出 `CUDA可用: True`，说明 GPU 版本安装成功。

---

## 📦 核心依赖说明

项目 `requirements.txt` 中包含以下核心依赖：

| 包名 | 版本 | 功能说明 |
|------|------|---------|
| **torch** | >=2.0.0 | PyTorch 深度学习框架，模型训练与推理 |
| **numpy** | >=1.21.0 | 数值计算库，矩阵运算 |
| **pandas** | >=1.4.0 | 数据处理库，CSV读写、数据分析 |
| **scikit-learn** | >=1.0.0 | 机器学习工具库，特征编码、评估指标 |
| **fastapi** | >=0.100.0 | 高性能 Web 框架，API 服务 |
| **uvicorn** | >=0.23.0 | ASGI 服务器，运行 FastAPI 应用 |
| **pydantic** | >=2.0.0 | 数据验证库，请求参数校验 |
| **python-multipart** | >=0.0.6 | 表单数据解析 |
| **pyyaml** | >=6.0 | YAML 配置文件解析 |
| **matplotlib** | >=3.5.0 | 绘图库，可视化评估报告 |
| **seaborn** | >=0.12.0 | 统计可视化库 |
| **tqdm** | >=4.64.0 | 进度条显示 |
| **loguru** | >=0.7.0 | 增强日志库 |
| **faiss-cpu** | >=1.7.4 | 向量相似检索库（DSSM召回用） |

> 💡 **注意**：`faiss-cpu` 是 CPU 版本，如果需要 GPU 版本的 FAISS，可以安装 `faiss-gpu`（仅支持 Linux）。

---

## ❓ 常见安装问题 FAQ

### 问题1：pip 安装下载速度很慢

**问题描述**：执行 `pip install` 时下载速度只有几 KB/s，长时间卡在下载阶段。

**解决方案**：使用国内镜像源：

```bash
# 临时使用清华源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 永久配置默认镜像源（推荐）
# Windows:
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Linux/Mac:
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

---

### 问题2：PyTorch 安装失败或安装后是 CPU 版本

**问题描述**：`pip install torch` 后无法使用 GPU，或者安装过程报错。

**解决方案**：

1. **确认 CUDA 版本**：
   ```bash
   nvidia-smi
   ```

2. **使用官方命令安装**：访问 https://pytorch.org/ ，选择对应版本复制安装命令。

3. **国内网络安装慢**：使用国内镜像的 PyTorch 源：
   ```bash
   # CUDA 11.8（清华镜像）
   pip install torch torchvision torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```
   ⚠️ 注意：国内镜像的 torch 可能是 CPU 版本，GPU 版本建议使用官方 --index-url 参数。

4. **conda 安装（推荐有 Anaconda 的用户）**：
   ```bash
   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
   ```

---

### 问题3：faiss-cpu 安装失败（Windows）

**问题描述**：Windows 下 `pip install faiss-cpu` 报错，编译失败。

**解决方案**：

方案一：使用 conda 安装（推荐）：
```bash
conda install -c conda-forge faiss-cpu
```

方案二：安装预编译的 wheel 包：
```bash
# 访问 https://www.lfd.uci.edu/~gohlke/pythonlibs/#faiss
# 下载对应 Python 版本的 whl 文件，然后本地安装
pip install faiss_cpu-1.7.4-cp310-cp310-win_amd64.whl
```

方案三：先安装 Microsoft Visual C++ Build Tools：
1. 下载：https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. 安装时勾选"使用 C++ 的桌面开发"
3. 重新执行 `pip install faiss-cpu`

---

### 问题4：faiss-cpu 安装失败（Linux）

**问题描述**：Ubuntu/CentOS 下安装 faiss 报错。

**解决方案**：

```bash
# Ubuntu/Debian 先安装依赖：
sudo apt update
sudo apt install -y libopenblas-dev g++ python3-dev
pip install faiss-cpu

# CentOS/RHEL:
sudo yum install -y openblas-devel gcc-c++ python3-devel
pip install faiss-cpu
```

---

### 问题5：内存不足（MemoryError）

**问题描述**：安装依赖或训练时提示 MemoryError。

**解决方案**：

1. **增加虚拟内存（Windows）**：
   - 右键"此电脑" → 属性 → 高级系统设置 → 性能 → 设置 → 高级 → 虚拟内存
   - 取消"自动管理"，手动设置较大的虚拟内存（建议8GB+）

2. **Linux 增加 swap**：
   ```bash
   sudo fallocate -l 8G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

3. **训练时减小 batch_size**：
   ```bash
   python tools/train.py --batch_size 128
   ```

---

### 问题6：Permission denied 权限错误

**问题描述**：安装时提示权限不足。

**解决方案**：

```bash
# Linux/Mac 不要用 sudo pip install，会破坏系统 Python 环境
# 正确做法：使用虚拟环境，或者加 --user 参数
pip install --user -r requirements.txt
```

---

### 问题7：Python 版本不兼容

**问题描述**：提示某些包不支持当前 Python 版本。

**解决方案**：
- 推荐使用 Python 3.9 或 3.10，兼容性最好
- Python 3.12+ 可能部分依赖还未适配，建议降级
- 使用 conda 管理多版本 Python：
  ```bash
  conda create -n recsys python=3.10
  conda activate recsys
  ```

---

### 问题8：虚拟环境激活后 pip 还是系统的

**问题描述**：激活虚拟环境后，`which pip`（Linux/Mac）或 `where pip`（Windows）显示的是系统路径。

**解决方案**：

```bash
# 确保虚拟环境已激活（命令行有 (venv) 前缀）
# 使用 python -m pip 确保使用的是虚拟环境的 pip
python -m pip install -r requirements.txt

# 验证 pip 路径
# Linux/Mac:
which pip
# Windows:
where pip
# 应该指向 venv 目录下的 pip
```

---

## ✅ 安装验证

安装完成后，执行以下命令验证所有依赖是否正确安装：

```bash
python -c "
import torch
import numpy as np
import pandas as pd
import sklearn
import fastapi
import uvicorn
import yaml
import matplotlib
import tqdm
import loguru
import faiss

print('=' * 50)
print('✅ 所有依赖安装成功！')
print('=' * 50)
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
print(f'NumPy版本: {np.__version__}')
print(f'Pandas版本: {pd.__version__}')
print(f'scikit-learn版本: {sklearn.__version__}')
print(f'FastAPI版本: {fastapi.__version__}')
print('=' * 50)
"
```

如果所有包都能成功导入且没有报错，说明环境安装完成。接下来可以按照 [README.md](../README.md) 的快速开始部分，生成模拟数据并训练模型了。

---

## 📞 进一步帮助

如果以上 FAQ 没有解决你的问题，请：
1. 检查 Python 版本和 pip 版本是否符合要求
2. 确认操作系统是 64 位
3. 尝试使用虚拟环境全新安装
4. 查看 [常见问题FAQ](faq.md) 获取更多帮助
