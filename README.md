# RUA-Sim

面向 Robot-Use Agent 的 MuJoCo 抓放环境，提供 SCARA 和 Panda 工具协议、状态快照、接触物理、离屏 RGB-D、活动区域和 RUA 批量 rollout。当前版本为 v0.3.0。

## 快速开始

```bash
python -m pip install -e ".[test]"
rua-sim demo --seed 7
rua-sim panda-demo --seed 7
rua-sim gpu-check
```

只需要物理状态时不创建图形上下文。Linux 无窗口渲染可设置 `MUJOCO_GL=egl`。模型、快照和任务队列接口可在常驻进程中复用。

## GPU 基准

单卡服务器实测使用 NVIDIA RTX 4090 24 GB、驱动 CUDA 12.8、PyTorch 2.6.0+cu124、MuJoCo 3.17.0、MuJoCo Warp 3.17.0 和 Warp 1.15.0。命令如下。

```bash
rua-sim bench-gpu --steps 500 --validation-steps 500 --batches 1 8 32 128 512
```

测试在相同 Panda 几何模型上比较串行 CPU 和 CUDA Graph replay。首轮 Warp JIT 编译不计入稳态计时。

| 并行环境 | CPU steps/s | GPU steps/s | 加速比 |
|:--:|--:|--:|--:|
| 1 | 12,481 | 2,241 | 0.18x |
| 8 | 12,372 | 18,037 | 1.46x |
| 32 | 12,404 | 66,197 | 5.34x |
| 128 | 10,651 | 229,961 | 21.59x |
| 512 | 9,897 | 721,735 | 72.93x |

500 步 CPU/GPU 轨迹一致性校验的最大绝对误差为 qpos 4.0e-8、qvel 2.4e-6，末步误差为 qpos 2.6e-8、qvel 1.5e-6。

单环境 GPU 会被启动和同步开销拖慢，吞吐增益来自足够大的批量和 CUDA Graph replay。结果文件见 `results/gpu-benchmark-4090.json`，实现见 `rua_sim/gpu_benchmark.py`。

## 兼容性和评测边界

本次服务器驱动为 CUDA 12.8，因此使用 Warp 1.15.0。Warp 1.20.1 需要 CUDA 13。MuJoCo Warp 3.17 不支持 MuJoCo sleep 注释，GPU 基准移除了相同 Panda 场景的 sleep 元数据。GPU 相机渲染、多 GPU 和完整抓放成功率尚未纳入本次 GPU 结果。

72.93x 是这次 512 环境物理步测试的结果，不能外推为所有任务都能达到 100x。生产训练需要保持环境批量、设备常驻和图捕获，避免逐步 Python 调用。

## 代码入口

- `rua_sim/env.py` 提供工具执行、奖励、重置和快照。
- `rua_sim/panda_scene.py` 提供自包含 Panda primitive 场景。
- `rua_sim/camera.py` 提供按需相机和静态层缓存。
- `rua_sim/branch.py`、`active.py`、`scheduler.py` 提供 v0.3 批处理层。
- `rua_sim/gpu_benchmark.py` 提供 MuJoCo Warp 单卡基准。
- `tests/` 提供正确性和线程隔离测试。
