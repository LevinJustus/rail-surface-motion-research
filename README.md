# Rail Surface Motion

**v1.0.0** · [MIT](LICENSE) · [使用指南](docs/START_HERE.md) · [参与开发](CONTRIBUTING.md) · [更新记录](CHANGELOG.md)

把连续的轨面图像和逐帧分割概率交给 Rail Surface Motion，就能比较同一位置在运动对齐前后的预测。项目用最近三帧的原始概率做融合，适合给已有的分割模型加上时序处理，或单独测试配准和融合策略。

## 跑一个三帧示例

示例中的目标每帧向右移动 4 个像素，第三帧的分割响应突然变弱。用 Python 3.12 和内置数据即可复现。

```bash
git clone https://github.com/LevinJustus/rail-surface-motion-research.git
cd rail-surface-motion-research
python -m pip install -r requirements-conditional.txt
python tools/run_fusion_comparison.py --demo --output runs/fusion_demo.npz
```

在仓库根目录运行下面的 Python 代码，查看估计位移和最后一帧的前景面积。

```python
import numpy as np

with np.load("runs/fusion_demo.npz") as result:
    print(result["displacement_xy"][1:].round(2))
    for key in ("S", "U", "A"):
        mask = result[key][-1] >= result["threshold"]
        print(key, mask.sum())
```

两次估计位移都接近 `(4, 0)`。这个人工示例中，单帧 **S** 得到 0 个前景像素，直接平均 **U** 得到 336 个，对齐后平均 **A** 得到 448 个。区别来自历史预测能否落在目标移动后的位置。

## 接入自己的分割模型

将一个连续片段保存为 `clip.npz`，包含两个按时间排列、逐像素对应的数组。

| 数组 | 形状 | 内容 |
| --- | --- | --- |
| `rgb` | `(T, 256, 256, 3)` | `uint8`，RGB 顺序 |
| `raw_probability` | `(T, 256, 256)` | 浮点数，每帧独立预测的前景概率，范围 0 到 1 |

```bash
python tools/run_fusion_comparison.py --input clip.npz --output runs/clip_fusion.npz
```

[打包输入、读取掩膜和排查常见问题](docs/START_HERE.md) · [在 Python 中调用 compare](docs/START_HERE.md#在-python-中调用-compare)

## 选择融合方式

![轨面帧与原始概率在三帧窗口内的处理流程](docs/figures/method-overview.png)

- **S / U / A** 分别输出单帧、零位移等权和对齐等权的概率。比较 U 与 A 可以单独看出运动对齐的影响。
- **B / v4** 共用 A 的位移估计。B 降低冲突历史的权重，v4 结合局部图像和当前前景响应判断何时引入历史。

每次调用处理一个连续片段，窗口最多使用前两帧。后续融合始终读取原始概率，避免把一次纠错重复当作新观测。

## 继续探索

| 目标 | 入口 |
| --- | --- |
| 修改配准或融合逻辑 | [对照入口](tools/run_fusion_comparison.py) · [位移估计与融合](python/rail_motion_v3.py) · [条件纠错](python/rail_motion_conditional_v4.py) |
| 训练小型 U-Net 或 MobileNetV2–DeepLabv3+ | [数据准备](docs/PUBLICATION_POLICY.md) · [MATLAB 训练](docs/START_HERE.md#训练分割基线) |
| 查看方法在不同场景的表现 | [受控序列](docs/heldout_motion_sampling_results.md) · [准确对齐](docs/heldout_exact_alignment_results.md) · [实拍片段](docs/real_video_development.md) · [研究索引](docs/PROGRESS.md) |

欢迎通过 [Issue](https://github.com/LevinJustus/rail-surface-motion-research/issues) 分享失败案例、接入经验和改进建议。提交代码可参考[贡献指南](CONTRIBUTING.md)。

自有代码与文档采用 [MIT 许可证](LICENSE)。数据、标注、权重和软件的使用条件见[第三方声明](THIRD_PARTY_NOTICES.md)。
