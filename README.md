# RUA-Sim

> 项目主页：[RUA-Sim · Agentic RL 仿真与推理加速](https://pm1255.github.io/rua-sim/)

主页汇总了 RL 训练链路、轨迹转换、replay buffer、双模式推理、score-centering、仿真器优化，以及当前的 LIBERO 和 Fast-RUA 实测结果。

一个面向 Robot-Use Agent 的 MuJoCo 桌面抓放环境。SCARA 机械臂使用位置伺服、平行双指与真实的接触求解搬运方块。训练进程可复用模型、初始物理状态和离屏相机。只需要状态时，不创建图形上下文。

当前版本是 **v0.3.0**。它在保留 v0.1 SCARA API 和 v0.2 Panda-compatible 7-DOF 环境的同时，加入了面向 RUA 批量执行的 CPU 参考层。Panda 的关节顺序和关节范围遵循公开的 Franka Panda MJCF，碰撞和视觉使用自包含的 primitive 几何体，因此不需要下载网格资产。需要官方高保真外观时，可以把 `rua_sim/panda_scene.py` 的 primitive asset 替换成 MuJoCo Menagerie 的 Panda 资产，先保持关节、质量、碰撞过滤和相机协议不变。

| 抓取 | 抬升 | 放置 |
|:---:|:---:|:---:|
| ![夹住橙色方块](results/demo/step-04.png) | ![双指抬升](results/demo/step-06.png) | ![松开放到目标区](results/demo/step-12.png) |

## 运行第一局

当前工作区已经安装在独立的 `.venv` 中。在本目录下运行前两条命令无需显示器，后两条需要离屏 OpenGL。

```bash
.venv/bin/rua-sim demo --seed 7
.venv/bin/rua-sim panda-demo --seed 7
.venv/bin/rua-sim bench --trials 32 --workers 4 --repeats 21
.venv/bin/rua-sim demo --images results/my-run --camera front --mode full
.venv/bin/rua-sim bench-rgb --repeats 21
.venv/bin/rua-sim bench-panda --trials 32 --workers 4 --repeats 21
.venv/bin/rua-sim bench-panda-rgb --repeats 21
.venv/bin/rua-sim bench-v3 --trials 8 --workers 4 --branches 8 --repeats 15
.venv/bin/rua-sim gpu-check
.venv/bin/rua-sim bench-gpu --steps 500 --batches 1 8 32 128 512
```

换机器时推荐 Python 3.12。使用 uv 可执行 `uv sync --python 3.12 --locked --extra test`，或者在独立虚拟环境中用 `python -m pip install -e ".[test]"`。Linux 上如需无窗口 GPU 渲染，先确认 EGL 可用，再在启动 Python 前设置 `MUJOCO_GL=egl`。macOS 使用本机离屏图形服务。无可用图形上下文时，仍能使用全部物理、快照和任务队列 API。

## 接入智能体

```python
from rua_sim import Workcell

with Workcell(seed=5) as env:
    # state() 和 execute() 仅返回机器人状态。坐标以米为单位，时间以秒为单位。
    root = env.snapshot()
    state = env.execute({"tool": "move_to", "x": -0.11, "y": -0.06, "z": 0.11})
    view = env.observe("front", mode="layered", depth=True)
    print(view["rgb"].shape, view["depth"].shape, state["tcp"])
    env.restore(root)
    env.reset(seed=6)
```

固定机位可以在策略开始前预取静态背景。预取只填充缓存，不向策略返回
观测，也不会改变碰撞或物理状态。

```python
with PandaWorkcell(seed=7) as env:
    env.prefetch_cameras(("front", "top"))
    view = env.observe("front", mode="layered", depth=True)
```

Panda v0.2 使用相同的工具协议，具身模型可以按需切换本体。

```python
from rua_sim import PandaWorkcell, panda_pick_and_place

with PandaWorkcell(seed=7) as env:
    observation = env.observe("front", mode="layered", depth=True)
    for action in panda_pick_and_place(env):
        observation = env.execute(action)
    print(env.metrics()["success"], env.metrics()["distance"])
```

Panda 当前是自包含的 primitive 版本，重点是关节控制、接触和 RUA 速度测试。它不是官方 Panda mesh 的外观复刻。官方 mesh 资产需要单独遵循 Menagerie 目录的许可证和资产分发方式。

## v0.2 本机结果和单卡 GPU 验证

本机是 Apple Silicon，没有 CUDA。CPU 版本可以在本机完成 v0.2 的功能、接触质量和加载性能验证，不需要 GPU。Panda 的 8 个随机抓放测试全部成功，默认场景的脚本末端目标距离为 22.5 mm 以内。加载、重置和队列性能见 [Panda 基准](results/panda-benchmark.json)。

| Panda v0.2 指标 | Apple Silicon 实测 |
|---|---:|
| XML 编译 / MJB 加载 | 0.547 / 0.207 ms |
| 复用模型创建环境 | 3.70 ms |
| 环境重置 | 0.0227 ms |
| 纯物理，唤醒 + Python 单步 | 79.90 ms/局 |
| 纯物理，休眠 + 原生多步 | 27.34 ms/局 |
| CPU 物理加速 | 2.92× |
| 2 线程连续队列 | 63.37 局/s |
| 384×288 Panda 首次 RGB | 102.50 ms |
| 384×288 Panda 分层 RGB-D，预热后 | 1.54 ms |

单卡 RTX 4090 已完成 MuJoCo Warp 3.17.0 的轨迹一致性和 CUDA Graph 批量物理验证。GPU 不是 v0.2 正确性测试的前置条件。当前结果只代表无 sleep 标注的 Panda 参考场景，GPU 版本仍需补齐相机批量渲染和多卡扩展后再作为默认训练路径。

这台服务器的驱动提供 CUDA 12.8，因此使用 `mujoco-warp==3.17.0` 和 `warp-lang==1.15.0`。更高版本的 Warp 可能要求 CUDA 13 驱动。

| 并行 world 数 | CPU steps/s | GPU steps/s | GPU/CPU |
|---:|---:|---:|---:|
| 1 | 12,481 | 2,241 | 0.18× |
| 8 | 12,372 | 18,037 | 1.46× |
| 32 | 12,404 | 66,197 | 5.34× |
| 128 | 10,651 | 229,961 | **21.59×** |
| 512 | 9,897 | 721,735 | **72.93×** |

单环境 GPU 受 kernel launch 和同步成本影响会慢于 CPU。RUA 需要同时运行大量候选轨迹时，CUDA Graph 批量执行才有明显收益。GPU 计时不包含首次 kernel JIT 编译，500 步轨迹校验的最大绝对误差为 `qpos 4.0e-8`、`qvel 2.4e-6`，末步误差为 `qpos 2.6e-8`、`qvel 1.5e-6`。原始数据见 [单卡 4090 GPU 基准](results/gpu-benchmark-4090.json)。

静态背景配置在相同 4090 上把模型从 `nq=100,nv=87` 降到 `nq=16,nv=15`。512 个 world 时，GPU 吞吐从完整背景的 `742,710 steps/s` 提升到 `1,175,446 steps/s`。这两个数字对应不同的物理模型，比较时应分别和各自的 CPU 基线配对。原始数据见 [完整背景 GPU 基准](results/gpu-benchmark-4090-full.json) 和 [静态背景 GPU 基准](results/gpu-benchmark-4090-background_static.json)。

## v0.3 批量执行层

### RUA action chunk 和轨迹回放

本次更新增加了三个执行入口，用来把策略、控制器、物理和渲染频率分开。
`control_hz` 默认是 100，模型物理步长仍然是 0.002 秒。设为 50 时，每个
控制目标保持 10 个物理子步，设为 25 时保持 20 个物理子步。这个参数改变
控制器更新频率，正式评测前需要重新验证轨迹和成功率。

```python
import numpy as np
from rua_sim import PandaWorkcell

with PandaWorkcell(control_hz=100) as env:
    # 预插值的 [time, 7 joints + gripper gap] action chunk
    chunk = np.asarray([[*env.command[:7], env.command[7]]])
    env.execute_joint_chunk(chunk, physics=True)

    # RUA 已经输出完整轨迹时，只更新 qpos 和派生状态，不做 mj_step
    env.playback_qpos(chunk, dt=0.01, render_every=2)
```

`PandaWorkcell.execute_joint_chunk` 直接接受 `[T, 7]` 或 `[T, 8]` 的预插值
关节目标。动态路径每个目标推进一批物理子步，运动学路径设置 qpos 后只调用
一次 `mj_forward`。`Workcell.execute_task_chunk` 接受 `[T, 4]` 的 SCARA
`x, y, z, gap` 轨迹。两种工作单元都支持 `execute_chunk`，它会在整个工具
动作块结束后才复制一次状态。

运动学回放不执行碰撞、摩擦、约束或物体接触，因此适合 RUA 轨迹的视觉回放
和数据生成。需要接触反馈或 LIBERO 成功率时使用动态路径。每个环境都提供
`profile()`，可读取 `control_updates`、`physics_steps`、`forward_calls` 和
`kinematic_samples`，用来确认优化是否真正减少了底层调用。

v0.3 把一次 RUA rollout 拆成四个可替换组件。它们都能在 CPU 上运行，接口为后续 GPU 后端保留了相同的状态边界。

| 组件 | 入口 | 当前职责 |
|---|---|---|
| 分支状态批处理 | `BranchBatch` | 共享一个只读 `MjModel`，把完整 `MjData` 快照复制到多个独立分支，保留接触、休眠和求解器状态 |
| 活动区域 | `ActiveRegion`、`ActiveSet` | 根据 TCP、目标和轨迹点建立保守 AABB，返回相关 geom/body id，供选择性渲染和后续碰撞裁剪使用 |
| 连续调度 | `ContinuousRolloutScheduler` | 工作线程有空就接下一局，记录排队等待与物理执行时间，避免固定批次的同步屏障 |
| 性能追踪 | `TraceCollector` | 以阶段名聚合 `queue_wait`、`rollout`、渲染和策略等待时间，输出 JSON 友好的统计 |

```python
import mujoco as mj
from rua_sim import ActiveSet, BranchBatch, ContinuousRolloutScheduler, PandaWorkcell

with PandaWorkcell(seed=7) as env:
    points = [env.data.site("tcp").xpos, env.data.qpos[9:12], [0.52, -0.15, 0.025]]
    active = ActiveSet.from_points(env.model, env.data, points, margin=0.08)

    branches = BranchBatch(env.model, capacity=8)
    branches.fork(env.data, 8)
    for branch in branches.data:
        mj.mj_step(env.model, branch, nstep=2)

with ContinuousRolloutScheduler(workers=4) as queue:
    futures = [queue.submit(run_one_episode, seed) for seed in range(16)]
    results = [future.result() for future in futures]
    print(queue.stats())
```

已经有预插值 action chunk 时，可以直接送入并行池。每个 worker 仍然拥有
独立的 `MjData`，`physics=False` 会使用运动学回放路径。

```python
with PandaRolloutPool(workers=4) as pool:
    futures = [pool.submit_joint_chunk(seed, joint_chunk, physics=True)
               for seed in range(16)]
    results = [future.result() for future in futures]
```

### 异步预测和偏差回退

单个环境的时间方向动力学仍然有状态依赖，不能把真实接触物理的所有时间步
直接并行。`AsyncChunkExecutor` 在独立 `MjData` 分支上生成一个便宜的运动学
预览，同时让真实环境执行当前 chunk。预览可以交给下一个策略调用或渲染准备。
执行结束后比较真实 qpos 和预览 qpos，偏差超过阈值就丢弃下一步预测，并由
调用方的 `replan` 回调重新规划。

```python
from rua_sim import AsyncChunkExecutor

with AsyncChunkExecutor(env, workers=2) as runner:
    result = runner.execute_joint_chunk(
        joint_chunk,
        threshold=0.03,
        next_policy=lambda preview: policy(preview),
        replan=lambda actual_state: policy(actual_state),
        physics=True,
    )
    if result.replan_required:
        next_chunk = result.next_action
```

默认预览不执行第二次完整动力学，因此它适合与当前物理执行重叠。把
`preview_physics=True` 打开可以得到更精确的预测，但会重复物理计算，不能
作为加速路径。这个接口不会替调用方管理 LLM 上下文，是否删除历史和如何
重新推理由 `replan` 回调负责。

如果需要把预测状态直接转成图像，使用独立的预览渲染线程。它拥有自己的
`MjData` 和相机上下文，不会和真实环境的相机线程冲突。

```python
from rua_sim import AsyncPreviewRenderer

renderer = AsyncPreviewRenderer(env.model)
try:
    frame_future = renderer.submit(
        result.prediction,
        camera="front",
        width=256,
        height=256,
        stride=2,
        frame_callback=write_frame,
    )
    frame_future.result()
finally:
    renderer.close()
```

Linux/EGL 默认使用后台渲染线程。macOS 的 CGL 上下文要求在主线程创建，
因此 `AsyncPreviewRenderer` 在 macOS 默认回退到调用线程，仍然保持独立的
状态和相机，不会与真实环境共享可变数据。

接触密集的片段可以使用检查点执行。它只预测一次完整 chunk，然后在每个
检查点比较真实状态和预测状态，偏差过大时提前停止当前 chunk。这样不会
因为缩短检查点而重复整段预测。

```python
results = runner.execute_joint_chunk_adaptive(
    joint_chunk,
    checkpoint=8,
    threshold=0.03,
    replan=lambda actual_state: policy(actual_state),
)
```

`ActiveSet` 当前只做保守查询，不直接修改共享模型的碰撞过滤或休眠标志。这样可以先验证“局部物体集合”与完整 MuJoCo 接触结果的一致性，再根据 GPU 基准增加选择性渲染和碰撞对过滤。`bench-gpu` 已提供 MuJoCo Warp 的 CUDA Graph 批量参考路径，在线视觉闭环和多卡调度仍需继续接入。

本机 v0.3 快速基准见 [v3-benchmark.json](results/v3-benchmark.json)。本次 4 个 Panda 质量试验全部成功，4 分支复制和连续队列均通过。该文件记录的是 Apple Silicon CPU 参考结果，不能替代 4×4090 的吞吐、显存和多卡通信测试。

### 物理阶段优化验证

`PandaConfig(collision_mode="background_static")` 适用于背景物体只需要
显示、不参与动力学的任务。该模式移除背景物体的 freejoint，并关闭它们的
碰撞，保留同样的视觉位置。它不会作为所有 LIBERO 任务的默认设置，任务中
可能被机械臂推动的物体必须保留动态自由度和碰撞。

在单张 RTX 4090、12 个可见 CPU 线程、12 个背景物体的标准 Panda episode 中，
15 次测试全部成功。机器人关节轨迹的最大绝对差为 `8.7e-14`，目标距离差为
`1.6e-12`。

| 配置 | episode 中位数 | 物理中位数 | episodes/s |
|---|---:|---:|---:|
| Newton，完整背景动力学 | 77.42 ms | 69.00 ms | 12.92 |
| Newton，静态背景 | **57.34 ms** | **50.27 ms** | **17.44** |
| Newton，静态背景 + 分层 RGB | **63.76 ms** | **50.76 ms** | **15.68** |

静态背景把模型从 `nq=100,nv=87` 降到 `nq=16,nv=15`。这组结果只代表
背景确实不参与任务物理的场景。完整的分阶段数据见
`results/episode-profile-4090-static.json` 和
`results/episode-profile-4090-static-layered.json`。

### 服务器 CPU 基准

容器内使用 Linux x86_64、Python 3.11.11、MuJoCo 3.17.0 重新测量。8 个 Panda 质量试验全部成功。

| 指标 | 服务器实测 |
|---|---:|
| 全唤醒、Python 单步 | 208.03 ms/局 |
| 外围休眠、原生多步 | 77.69 ms/局 |
| 物理加速 | **2.68×** |
| 1 worker 连续队列 | 12.82 局/s |
| 4 worker 连续队列 | 21.27 局/s |
| 队列并发吞吐提升 | **1.66×** |
| v0.3 分支批处理，8 分支 | 0.42 ms |

服务器结果保存在 [panda-benchmark-server-cpu.json](results/panda-benchmark-server-cpu.json) 和 [v3-benchmark-server-cpu.json](results/v3-benchmark-server-cpu.json)。这组数据是在另一容器没有 GPU 设备权限时得到的 CPU 结果。单卡 GPU 基准使用独立的 4090 容器完成，多卡扩展仍需继续测量。

- 末端位置在世界坐标系下指定。夹爪保持固定朝向，工具中心在两块指垫之间。z 轴目标范围为 0.021–0.16 m。规划器对整段轨迹检查解析逆解可达性，未实现自动避障。物理碰撞会影响实际位置。
- 工具支持 `move_to(x,y,z,duration)`、`open(duration)`、`close(duration)` 和 `wait(seconds)`。除 xyz 外，时间参数可省略。动作使用五次曲线插值，时长向上取整至 10 ms 控制周期。物理步长 2 ms，所有模式使用同一个 Newton 求解器与椭圆摩擦锥。
- `observe` 返回 `rgb`、可选的米制光轴深度，以及 `tcp`、`joints`、`width`、`time` 和 `turns`。相机可选 `front`、`side`、`top` 和 `wrist`。同一实例的相机在创建它的线程使用和关闭。
- `metrics()` 单独提供评测真值。成功需要目标中心高度曾超过 75 mm 且双指接触，最后进入目标中心 25 mm 范围，落回桌面、夹指打开且方块速度低于阈值。成功时稀疏奖励为 1。任务时限和智能体终止策略交给调用方。
- `pick_and_place(env)` 是读取目标位置的脚本基准。训练时应让策略根据它获准看到的观测产生指令，避免把目标位置真值泄露给策略。此版本没有加载大模型或训练策略。

## 启动与复用

1. 在常驻进程中按场景配置复用只读 `MjModel`。需要跨进程复用时指定 `Workcell(cache_dir=".cache/models")` 或 `demo --cache-dir .cache/models`。磁盘 MJB 缓存按自包含场景源码、MuJoCo 版本、平台和架构区分。仅使用自己信任的缓存目录。
2. 首次为一个模型静置 180 步，保存完整物理状态。后续 `reset(seed)` 拷贝初始状态并随机化方块 XY 位置，每轴在标称位置附近 ±25 mm。固定种子可重复生成。若更改模型、资产或传感器配置，应重建环境，禁止原位修改共享模型。
3. `snapshot` 和 `restore` 用完整 `mj_copyData` 保留休眠、接触和求解相关状态，同时保留控制目标和任务进度。可在共享同一模型实例的环境间恢复。快照限进程内使用，持有的状态数据应视为只读。外部策略、随机流和推理缓存由调用方保存。
4. `SceneConfig(distractors=16, sleep=True, detailed=True)` 中外围方块数可设为 0–48。外围方块能被唤醒，机械臂与目标始终唤醒。新任务需重新检查休眠对堆叠、碰撞和奖励的影响。

### 连续分派独立轨迹

```python
from concurrent.futures import as_completed
from rua_sim import RolloutPool

with RolloutPool(workers=4) as pool:
    jobs = [pool.submit(seed=i) for i in range(16)]
    print(sum(f.result()["success"] for f in as_completed(jobs)))
```

Panda 并发池默认读取 cgroup CPU quota 自动选择 worker 数量，也可以显式给出
`workers`。当前测量在四个 worker
以内使用 sleep，更多 worker 使用原生多步但关闭 sleep。该策略依赖硬件和
场景，正式训练前应重新做并发扫描。

```python
from rua_sim import PandaRolloutPool

with PandaRolloutPool(workers=None, sleep_mode="auto") as pool:
    result = pool.submit(seed=0).result()
```

`pin_workers` 默认关闭。只有容器已经分配了专用 CPU 集合时才建议打开，
否则把 worker 固定到宿主机繁忙的核心可能降低吞吐。

不传 `actions` 时使用抓放基准。传入 `pool.submit(seed=1, actions=[{"tool":"wait","seconds":0.2}])` 可运行一组预先给定的动作。每个 CPU 工作线程有独立状态，完成一局后连续接下一局。此队列只跑物理，在线视觉闭环通过常驻 `Workcell` 逐次调用 `observe` 和 `execute`。

### 渲染模式

| 模式 | 输出和成本 |
|---|---|
| `full`，默认 | 全场景、动态阴影、请求 4× 多重采样。用于查看抓取细节与视觉评测。 |
| `flat` | 全场景，关闭阴影与多重采样。作为分层渲染的同光照对照。 |
| `layered` | 固定相机缓存静态 RGB-D，每次重画所有活动物体并按深度合成。每个环境最多缓存 6 个机位与分辨率组合。腕部相机移动时每次按 `flat` 完整绘制。 |

`layered` 适用于当前固定光照、不透明表面和固定背景的场景，不能直接替代有动态阴影、透射或反射的 `full`。简化场景和低复用机位可能无法收回缓存成本。

### LIBERO 和 pi05 评测

仓库提供了可插拔的 LIBERO/pi05 评测入口，但基础安装不包含 LIBERO、OpenPI
或 PyTorch。安装项目自己的依赖后，用 `--policy-factory module:callable`
提供 checkpoint 加载函数。LIBERO 官方任务套件可以直接使用，定制分支通过
`--env-factory module:callable` 接入。

```bash
.venv/bin/python benchmarks/libero_pi05.py \
  --suite libero_10 --tasks all --episodes 1 \
  --checkpoint /models/pi05 --policy-factory my_project.pi05:load \
  --device cuda --output results/libero_pi05.json
```

评测记录每个任务的成功率、策略推理吞吐、环境 step 吞吐、时延和显存峰值。
协议见 [libero_contract.json](benchmarks/libero_contract.json)。没有真实
checkpoint 和任务依赖时，仓库不会虚构 pi05 的准确率。

如果要看每个任务的耗时构成，使用分阶段 profiler。它为每个任务保留
`episodes_detail`，并在 `stages` 中给出中位数、P95、总耗时和相对整个
episode 的占比。环境构造、reset、策略推理、环境 step、MuJoCo 物理、碰撞、
约束、渲染、robosuite 控制器、显式 `sim.forward`、环境其余逻辑和指标统计分别记录。碰撞与约束计时来自 MuJoCo
内部 timer，属于物理时间的嵌套项，模块占比不能直接相加。报告中的
`share_of_episode` 只用于可以相加的墙钟阶段。碰撞、约束和 forward 使用
`share_of_mujoco_forward_timer`，它表示 MuJoCo 内部 forward timer 中的比例。
`sim.forward` 使用 `share_of_controller`，因为控制器更新有时会调用它。

```bash
.venv/bin/python benchmarks/libero_profile.py \
  --suite libero_10 --tasks all --episodes 10 --max-steps 500 \
  --policy-factory your_package:make_policy --checkpoint /path/to/checkpoint \
  --device cuda --camera-height 256 --camera-width 256 \
  --output results/libero_profile_original.json
```

原始 MuJoCo 和 RUA-Sim 必须使用相同任务顺序、种子、相机分辨率、策略
checkpoint、最大步数和并发资源。当前默认环境工厂调用官方 LIBERO
`OffScreenRenderEnv`。接入原生 RUA-Sim LIBERO 工厂时，用 `--env-factory`
替换它，才能得到两套仿真器的逐任务对照。没有真实策略 checkpoint 时，
只能报告环境耗时，不能把成功率当作测评结论。

### Isaac Sim 并发加速接入

Isaac Sim 使用单个 Kit 进程和 GPU 物理时，线程数不能直接替代环境批处理。
仓库提供 `IsaacSimAccelConfig`、`IsaacSimStepScheduler` 和
`IsaacSimTiming`，用于把物理步、渲染和策略推理解耦。

```python
from isaacsim import SimulationApp
from rua_sim import IsaacSimAccelConfig, IsaacSimStepScheduler

accel = IsaacSimAccelConfig(
    headless=True,
    disable_viewport_updates=True,
    renderer="MinimalRendering",
    physics_gpu=0,
    render_every=0,
)
app = SimulationApp(launch_config=accel.launch_config())
# SimulationApp 启动后再导入其余 Isaac Sim 模块。
stepper = IsaacSimStepScheduler(render_every=0)
stepper.step(simulation_context, render=False)
```

正式训练时建议使用 Isaac Lab 的向量化环境，让多个环境共享一个 Kit 进程和
GPU 物理管线。策略需要图像时再调用 `step(render=True)`，其余物理步保持
`render=False`。这部分需要在实际 Isaac Sim 或 Isaac Lab 项目中接入具体的
环境工厂后才能测量吞吐和成功率。

GPU 物理对比协议见 [isaac_gpu_contract.json](benchmarks/isaac_gpu_contract.json)。
两套结果都写成 `batches` JSON 后，可以运行：

```bash
.venv/bin/python benchmarks/gpu_backend_compare.py \
  --rua results/experiment_gpu_4090.json \
  --isaac results/experiment_isaac_gpu.json \
  --output results/experiment_gpu_compare.json
```

### 4090 容器安装验证

在一张 RTX 4090、15 个可见 CPU 线程的容器中，Isaac Sim 5.1.0 已安装到
`/data/isaacsim-venv`，无界面 Kit 核心可以启动并完成物理步。该容器的
`nvidia-smi` 可以看到显卡，但 Vulkan 只枚举到 llvmpipe，Isaac 日志报告
`ERROR_INCOMPATIBLE_DRIVER`，所以这次结果标记为 CPU fallback，不能作为
GPU PhysX 对比。需要用带 NVIDIA graphics/display 能力和匹配图形库挂载的
容器重新启动后，才可以执行 [GPU 物理对比协议](benchmarks/isaac_gpu_contract.json)。
详细记录见 [isaac-sim-install-4090-container.json](results/isaac-sim-install-4090-container.json)。

## 本机实测

Apple Silicon、Python 3.12.13、MuJoCo 3.17.0、NumPy 2.2.6。默认场景 378 个几何体，16 个外围活动物体，单局 12 条工具指令、3.93 秒仿真时间。以下是本机结果，未包含模型推理、策略更新或外部通信。

| 加载项目 | 本机耗时 |
|---|---:|
| 新 Python 进程开始导入库至首次物理环境就绪，5 次中位数 | 68.22 ms |
| 导入后首次建立环境，5 次中位数 | 10.14 ms |
| 重新生成和编译 XML / 加载已有 MJB | 1.399 / 0.383 ms |
| 复用模型创建独立环境 / 复用现有环境随机重置 | 0.235 / 0.0215 ms |
| 创建快照 / 从已有快照恢复 | 0.227 / 0.0064 ms |
| 首张完整 RGB，含首次创建图形上下文，单次记录 | 93.40 ms |

加载项有重叠，不能相加。新进程计时从解释器启动后开始，文件系统缓存没有清空。首次相机开销独立于初始物理环境，保持相机和进程常驻即可摊薄。

| 21 次交错计时，每局中位数 | 仅物理 | 物理和 12 张前视 RGB |
|---|---:|---:|
| 全唤醒、Python 单步、整帧无阴影 | 98.85 ms | 185.83 ms |
| 外围休眠、原生多步、整帧无阴影 | 28.13 ms | 113.66 ms |
| 外围休眠、原生多步、分层无阴影 | 同上 | **52.91 ms** |
| 外围休眠、原生多步、完整阴影和抗锯齿 | 同上 | 196.42 ms |

视觉计时使用预热后的 384×288 相机，每次工具调用后读回一张图。分层相对同物理配置的无阴影整帧快 2.15 倍。与全唤醒、单步整帧基准相比，整局快 3.51 倍。纯物理线程池每批 16 局，5 批中位数对应单线程 35.68 局/秒、四线程 124.25 局/秒。

32 个随机起点的脚本全部完成抓放，最差落点距离 1.10 mm。每个动作节点与全唤醒单步对照的目标位置差异小于 0.000001 mm。四个机位、12 个工具节点的 `flat` 和 `layered` RGB 与深度逐像素相同。上述结果仅代表当前场景，不能证明其他机器人、复杂接触任务或真实设备也有相同精度与速度。

[物理和加载原始数据](results/benchmark.json) · [渲染原始数据](results/render.json) · [抓放动作记录](results/demo.json)

## 测试与代码入口

```bash
.venv/bin/python -m pytest -q
RUA_TEST_GL=1 .venv/bin/python -m pytest -q
```

第一条跳过两项需要图形接口的测试。第二条执行全部 13 项，包括夹爪接触与放手、分支恢复、随机重置、单步一致性、MJB 复用、线程隔离和 RGB-D 校验。

- [场景模板](rua_sim/workcell.xml) 与 [模型编译](rua_sim/scene.py)
- [控制、奖励、重置和快照](rua_sim/env.py)
- [按需相机与静态层缓存](rua_sim/camera.py)
- [异步任务队列](rua_sim/pool.py) 与 [性能基准](rua_sim/benchmark.py)
- [v0.3 分支与活动区域](rua_sim/branch.py) 、[活动集合](rua_sim/active.py) 、[连续调度](rua_sim/scheduler.py) 与 [基准](rua_sim/v3_benchmark.py)
