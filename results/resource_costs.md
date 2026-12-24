# RUA-Sim acceleration resource costs

These numbers come from the single RTX 4090 container used for the v0.3
benchmark. GPU state uses MuJoCo Warp 3.17 with `nconmax=256` and `njmax=512`.

## Measured memory

| Item | Measured cost |
|---|---:|
| MuJoCo Warp model | 128 KB |
| Warp data for one world | about 168 KB |
| Warp data for 512 worlds | 85.8 MB |
| Warp data for 4096 worlds, linear estimate | about 0.67 GB |
| MJB model cache | 61 KB per scene configuration |
| Warp kernel cache | 31 MB for the current installed kernels |

CUDA graph capture did not add measurable persistent memory in the 512-world
test. Contact and constraint capacities are static, so increasing `nconmax` or
`njmax` increases the per-world allocation.

## RGB-D transfer volume

At 384x288, one RGB-D frame is 774,144 bytes when RGB is uint8 and depth is
float32. Reading every environment back to the host would transfer about 378
MiB for 512 worlds per frame. At 10 Hz that is 3.96 GB/s, and at 30 Hz it is
11.89 GB/s before protocol and synchronization overhead. The recommended path
keeps RGB-D and policy tensors on the GPU and reads back only selected frames or
compact task features.

## Cache costs

The layered camera cache stores an RGB background and a depth background. At the
current resolution this is about 0.74 MiB per camera and resolution key. Six
keys therefore use about 4.4 MiB per camera owner. If every environment has a
different view, this cost multiplies by environment count. If many environments
share the same static scene and camera, the background can be shared.

## Communication rules

- CPU worker queues share host memory and do not use network communication.
- GPU batch should keep state, action, reward, reset masks, and observations on
  the device.
- Multi-GPU should partition independent environments. Synchronize compact
  metrics or policy gradients, not full RGB-D frames.
- RTX 4090 cards have no NVLink. Cross-GPU transfers use PCIe and should stay
  off the per-step critical path.
