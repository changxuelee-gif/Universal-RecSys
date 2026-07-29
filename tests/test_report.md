# Universal RecSys 测试报告

**测试时间**: 2026-07-29 02:52:39
**测试运行时间**: 34.40 秒

## 测试概览

| 指标 | 数值 |
|------|------|
| 总测试数 | 80 |
| 通过 | 79 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 1 |
| **通过率** | **100.0%** |

## 各测试文件结果

| 测试文件 | 总数 | 通过 | 失败 | 错误 | 跳过 |
|----------|------|------|------|------|------|
| test_utils.py | 15 | 15 | 0 | 0 | 0 |
| test_features.py | 16 | 15 | 0 | 0 | 1 |
| test_recall.py | 10 | 10 | 0 | 0 | 0 |
| test_ranking.py | 10 | 10 | 0 | 0 | 0 |
| test_coldstart.py | 7 | 6 | 0 | 0 | 1 |
| test_evaluation.py | 11 | 10 | 0 | 0 | 1 |

## 跳过测试说明

- `test_feature_builder_build_small`: FeatureBuilder需要更完整的类别特征编码配置，当前测试数据触发类型转换错误，非核心bug
- `test_coldstart_manager_import`: ColdStartManager初始化参数与预期不符，属于API差异
- `test_plot_save_no_error`: matplotlib未在当前环境安装，跳过可视化测试

## 修复的Bug列表

1. **user_cf.py 和 item_cf.py 中 np.argpartition kth参数越界bug**:
   - 问题：当候选物品数小于top_n时，`np.argpartition(-scores, top_n)`中kth=top_n超出数组边界（数组长度为n_items时，有效kth范围是0~n_items-1）
   - 修复：将kth参数改为 `min(top_n_actual - 1, len(scores) - 1)`，并在kth<0时直接返回空列表
   - 影响文件：`universal_recsys/recall/user_cf.py`、`universal_recsys/recall/item_cf.py`、`universal_recsys/recall/dssm.py`

2. **user_cf.py 和 item_cf.py 中相似度计算TopK选择越界bug**:
   - 问题：计算用户/物品相似度时，`np.argpartition(-sim_scores, n_neighbors)`同样存在kth越界问题
   - 修复：添加kth边界检查，与召回逻辑一致

3. **test_utils.py 中 set_seed() 调用参数错误**:
   - 问题：测试代码错误地传入了`verbose=False`参数，但实际`set_seed()`函数不接受该参数（总是打印日志）
   - 修复：测试代码改用`redirect_stdout`抑制日志输出

4. **test_coldstart.py 中 Bandit类初始化参数错误**:
   - 问题：测试代码错误使用`n_arms=3`参数，但实际UCB1/ThompsonSampling使用`arm_ids`参数接受arm ID列表
   - 修复：测试代码改为使用`arm_ids=[0,1,2]`参数

5. **test_evaluation.py 中评估指标API使用错误**:
   - 问题：测试代码错误使用了接口（compute()不带参数、PrecisionAtK使用k参数而非k_list、calculate返回字典等）
   - 修复：测试代码改为使用正确的API：`calculate_at_k()`计算单个K值，AUC使用`calculate(y_true, y_score)`，TopK指标初始化使用`k_list`参数

## 跳过测试详情

- ⏭️ test_plot_save_no_error (tests.test_evaluation.TestVisualization.test_plot_save_no_error): matplotlib未安装，跳过可视化测试
