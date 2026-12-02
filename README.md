# MicroDuck Simulation Lab

在 Isaac Lab 和 Newton 中训练、评估并回放 MicroDuck 双足机器人的运动策略。使用浏览器实时键盘控制，支持走路、跑步、停车、原地左右转和 Happy 动作。整个项目在 WSL2 与单张 RTX 5080 上完成，验证范围是仿真。

[走路基线视频](demo/walking-baseline.mp4) · [Happy 视频](demo/happy.mp4) · [运动验证报告](reports/locomotion-validation.json)

## 启动仿真

需要支持 CUDA 的 NVIDIA 显卡、Git、`uv` 与 Python 3.12。命令在 Linux 或 Windows 的 WSL2 Ubuntu 中运行。下面固定了用于验证的 Isaac Lab 版本。

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout --detach 3e7e6137089d1db8823f3011941ab1ee73cc9954

bash run.sh setup
bash run.sh browser
```

已有同版本 Isaac Lab 时，可以先 `export ISAACLAB_DIR=/path/to/IsaacLab`。启动后用浏览器打开 [localhost:8765](http://localhost:8765)，点击画面获取键盘焦点。

| 按键 | 操作 |
|---|---|
| `1` / `2` | 走路档 / 跑步档 |
| `W` | 按住前进 |
| `A` / `D` | 左转 / 右转 |
| `S` 或松开移动键 | 停车 |
| `H` | 刹停，站稳后演出 Happy，再恢复键盘控制 |

`bash run.sh browser --demo` 自动演示运动，`bash run.sh check` 运行无窗口验证。浏览器在 50 Hz 姿态之间插值绘制，物理接触由 Newton 计算。Happy 是预训练 Actor 跟踪头颈目标，加上双腿关键帧偏移的贴地动作。

发布前复测的 24 组仿真均完成了走、停、转、跑的整套流程。跑档平均前向速度为 0.632 m/s，跑后刹停阶段的最慢收敛案例在统计窗口内仍有 0.076 m/s 的平均移动速度，超过 0.05 m/s 的验收阈值。 [复测报告](reports/locomotion-retest.json)

## PPO 训练与推理

训练时，Actor 读取 61 维观测，其中包括目标前向速度、侧向速度和偏航转速。Actor 每拍采样 14 个关节动作，仿真执行后返回奖励。Critic 使用 76 维观测估计未来回报，其中额外包含实际身体线速度和双脚接触相关信息。PPO 按一批轨迹中的奖励计算优势，更新 Actor 和 Critic，再收集下一批。

V4 从已有运动策略继续训练，将前向速度目标范围扩到 0.30–0.70 m/s，在摆腿后期和触地时为双脚前伸提供反馈，并保留零速度站立样本。训练配置采用 768 个环境、每环境每轮 24 个控制步。可以用自己的 Isaac Lab `.pt` 检查点续训，或省略最后两个参数从头训练。

```bash
bash run.sh train --checkpoint /absolute/path/to/model.pt --no-resume_optimizer_state
```

最终推理每 20 ms 读取实时状态和目标，由 Actor 输出 14 个关节位置偏移。走、停、转使用 Pollen Robotics 的 `velstand.onnx`，直线跑档使用本项目训练的 `forward_v4.onnx`。两档切换时短暂混合输出，直行时根据航向和横向偏移调整转速指令。

- [训练任务和落脚奖励](scripts/microduck_project_task.py)
- [运动控制、策略切换和 Happy 调度](scripts/play_microduck_locomotion.py)
- [ONNX 推理和输入输出形状检查](scripts/onnx_policy.py)
- [Happy 关键帧](emotions/happy.json)
- [模型版本和 SHA-256](policies/locomotion.json)
- [PPO 真实采样示例](reports/ppo-rollout-sample.json)，包括观测、动作、单步奖励、Critic 估值、回报目标和优势

## 上游来源

- 机器人仿真任务和 Happy 所用预训练 Actor 来自 NVIDIA Isaac Lab。代码与资产的授权见上游。 [Isaac Lab](https://github.com/isaac-sim/IsaacLab/tree/3e7e6137089d1db8823f3011941ab1ee73cc9954) · [NVIDIA MicroDuck 教程](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real)
- `velstand.onnx` 来自 Pollen Robotics。安装命令从固定版本下载并校验它。 [Pollen Robotics 模型卡](https://huggingface.co/pollen-robotics/microduck-policies)
- 浏览器渲染使用 Three.js，随仓库提供 MIT 许可文本。 [Three.js 许可](web/vendor/LICENSE)
