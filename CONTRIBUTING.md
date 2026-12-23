# 参与开发

遇到异常输出时，可以从复现一次短片段开始。用几帧可分享的数据说明问题，通常比提供整段视频更方便定位。

## 报告问题

在 [Issues](https://github.com/LevinJustus/rail-surface-motion-research/issues) 描述预期现象和实际输出。以下信息能帮助其他开发者复现。

- 使用的版本、Python 或 MATLAB 版本、运行命令。
- 出现问题的帧号、输入形状和数值范围、相关分支的输出。
- 配准异常可以附上相邻帧位移以及是否出现 NaN。融合异常可以附上同一位置的 S、U、A 概率。

最小示例可以从 [demo_inputs](tools/run_fusion_comparison.py) 修改位移、遮挡或概率开始。实拍片段请先确认分享权限，并去掉定位、人员和设备标识等信息。

## 提交改动

1. Fork 仓库，为一个明确的问题创建分支。修改前先记录能复现问题的输入。
2. 按[使用指南](docs/START_HERE.md)安装依赖，在同一输入上比较修改前后的行为。
3. 在 Pull Request 中简述问题、实现选择和验证方式。更新接口时，请同步调整示例和输入输出说明。

### 检查三帧融合

```bash
python tools/run_fusion_comparison.py --demo --output runs/pr_demo.npz
```

```python
import numpy as np

with np.load("runs/pr_demo.npz") as r:
    for key in ("S", "U", "A", "B", "v4"):
        p = r[key]
        assert p.shape == (3, 256, 256)
        assert np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
        np.testing.assert_array_equal(p[0], r["S"][0])
    assert np.isnan(r["displacement_xy"][0]).all()
    np.testing.assert_allclose(r["displacement_xy"][1:], [[4, 0], [4, 0]], atol=0.01)
```

如果改动涉及运动反馈原型，可以额外运行[行为检查](docs/START_HERE.md#安装与运行示例)。修改融合规则时，固定输入概率与位移，分别记录挽回的漏检和新增的误报。只修改配准时，保留相同的融合规则。

## 项目导航

- [统一入口](tools/run_fusion_comparison.py)负责输入检查、时间窗口和五组输出。
- [配准与融合](python/rail_motion_v3.py)负责估计位移、反向采样和融合。
- [条件纠错](python/rail_motion_conditional_v4.py)负责局部证据核验。
- [数据与复现](docs/PUBLICATION_POLICY.md)说明数据来源、划分与分析方法。第三方材料适用各自的[授权条款](THIRD_PARTY_NOTICES.md)。
