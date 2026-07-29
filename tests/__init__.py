"""测试包

Universal RecSys 推荐系统完整测试套件
包含：单元测试、集成测试、端到端测试
"""
import sys
from pathlib import Path

# 将项目根目录添加到sys.path，确保可导入universal_recsys包
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
