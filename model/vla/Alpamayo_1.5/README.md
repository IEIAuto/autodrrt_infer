# AutoDRRT.Infer

这个 SDK 用于在 NVIDIA Jetson AGX Thor 上运行 Alpamayo 1.5。输入四路摄像头图像，以及车辆最近的位置和朝向，它会预测一条由 **64 个点**组成的行驶轨迹。在本文的测试条件下，SDK平均 **98.57 毫秒**输出一次预测。

## 构建前准备：Thor 设备、Docker 和 SDK 压缩包

- **设备**：使用运行 Linux ARM64 的 Jetson AGX Thor（SM110）。
- **Docker**：在 Thor 上配置好 NVIDIA 容器运行时，使容器可以访问 GPU。构建时需要联网下载基础镜像、依赖包和源码。
- **SDK 压缩包**：从 Release 下载 `AutoDRRT.Infer-1.0.0-Thor.tar.gz` 到 Thor。
- **推理用的模型**：可以在镜像构建期间单独准备。从 Hugging Face 下载 `z-lab/Alpamayo-1.5-10B`、`z-lab/Alpamayo-1.5-10B-PARO`、`z-lab/Alpamayo-1.5-10B-DFlash` 及其配置和处理器文件。运行时会用到包含这些模型的缓存目录。

## 构建并启动 SDK 容器

在 Thor 主机上打开终端，进入压缩包所在目录。下面的命令先校验文件，再由 Docker 自动安装 SDK 和所需依赖。

| 容器内软件 | 版本 |
|---|---|
| NVIDIA PyTorch 基础镜像 | `nvcr.io/nvidia/pytorch:26.05-py3` |
| Python、Triton | 3.12、3.7.0 |
| FlashDrive、alpamayo1_5、ParoQuant | 0.1.0、0.1.0、0.1.15 |

```bash
tar -xzf AutoDRRT.Infer-1.0.0-Thor.tar.gz
cd AutoDRRT.Infer-1.0.0-Thor
sha256sum -c SHA256SUMS
sudo docker build -t autodrrt-infer:1.0.0 .

# 将示例路径替换为 Thor 上实际的 Hugging Face 缓存目录
cache=/path/to/huggingface-cache
sudo docker run --rm --runtime=nvidia --gpus all --shm-size=16g \
  --mount "type=bind,src=$cache,dst=/models,readonly" \
  autodrrt-infer:1.0.0
```

默认启动环境检查。要在容器内运行自己的推理代码，可以挂载代码目录，并在镜像名之后加上 `python /app/your_script.py`。

本次发布附带容器构建配方。下方实测结果来自原验收环境，使用相同的 NVIDIA 基础镜像和 SDK wheel。

## 已有运行环境时，怎样直接安装 wheel？

如果已按上一节构建镜像，可以直接跳到「怎样用自己的数据预测轨迹」。如果使用自己的 Thor 环境，请先准备表中列出的软件及依赖，再执行以下命令。首次加载时 ParoQuant 可能需要 CUDA 编译工具、Ninja 和可写缓存。将 `HF_HOME` 指向含有 `hub/` 和已下载模型的缓存目录。

```bash
tar -xzf AutoDRRT.Infer-1.0.0-Thor.tar.gz
cd AutoDRRT.Infer-1.0.0-Thor
sha256sum -c SHA256SUMS

export HF_HOME=/path/to/huggingface-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUTE_DSL_ARCH=sm_101a FLASH_ATTENTION_ARCH=sm_100a
python -m pip install --no-index --no-deps ./*.whl
python doctor.py
```

校验时每个文件应显示 `OK`。看到 `Thor runtime import and symbol checks passed`，说明设备、依赖和 SDK 动态库通过了检查。下一步可以加载模型，用实际输入生成轨迹。

## 怎样用自己的数据预测轨迹？

下面的 `frames` 是同一辆车按时间排列的一组输入。每次预测用到的一组输入称为一个**窗口**。一个窗口包含四路摄像头的图像（每路 4 帧）、摄像头编号，以及车辆最近 16 个时刻的位置和朝向。首个窗口用于建立历史记录，从第二个窗口开始取预测结果。

```python
import AutoDRRT.Infer as infer

def predict(frames, async_enabled=True):
    def inputs(frame):
        return (frame["image_frames"], frame["camera_indices"],
                frame["ego_history_xyz"], frame["ego_history_rot"])

    frontend = infer.load_v21a()  # 加载 SDK 自带的推理配置
    frames = iter(frames)
    frontend.step(*inputs(next(frames)))  # 用首个窗口初始化
    with infer.AsyncTrajectory(frontend, async_enabled=async_enabled) as pipe:
        for frame in frames:
            window = frontend.prepare_window(*inputs(frame))
            future = pipe.submit(window)
            yield future.result()["pred_xyz"]  # 等待本次预测，取出轨迹点
```

调用 `predict(frames, async_enabled=False)` 使用同步模式。开启异步时，提交后可以先处理其他 CPU 工作，需要轨迹时再调用 `future.result()`。如果应用需要分别提交视觉语言模型和轨迹生成阶段，可以把 `pipe.submit(window)` 换成 `pipe.submit_action(pipe.submit_vlm(window))`。每辆车使用独立的推理实例，避免混用历史记录。

## 如何进行模型测试？

我们从 NVIDIA PhysicalAI-Autonomous-Vehicles 数据集的 0499 分块中选了 100 个固定片段，分别用随机种子 0、1、2 各跑一遍。第一个片段有 120 个窗口，其余每段有 60 个。每段的前 3 个窗口用于预热，最终统计 **17,280 个窗口**。

1.0.0 发布包提供 SDK 安装包、容器构建文件和环境检查脚本。安装 SDK 并用自己的输入生成轨迹，只需按前面的安装和调用步骤操作。

## 怎样看测试结果？

SDK 和 FlashRT 基准使用相同的测试片段。Thor 使用 120 W 模式，CPU 2601 MHz、GPU 1386 MHz、内存时钟 4266 MHz。SDK 输入四路 320×512 图像，直接输出轨迹。计时从 CPU 准备好输入、即将传给 GPU 时开始，到 CPU 收到轨迹且 GPU 完成同步时结束。模型加载、首次编译和预热单独计算。

| 测试对象 | 平均时延 (ms) | P90 (ms) | P99 (ms) | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|
| FlashRT 原始基准（a9d2590） | 313.69 | 363.71 | 1038.59 | 1.775674 | 5.225101 |
| AutoDRRT.Infer SDK 1.0.0 | **98.57** | **99.18** | **101.44** | **1.740964** | **5.074559** |

- **平均时延**表示一次预测平均花多久。SDK 为 98.57 ms，FlashRT 基准为 313.69 ms，相当于 **3.18 倍加速**。
- **P90 和 P99**帮助了解较慢的请求。例如 SDK 的 P99 为 101.44 ms，表示约 99% 的预测在这个时间内完成。100 ms 的验收要求针对平均时延。
- **ADE 和 FDE**衡量预测轨迹与真实轨迹相差多少米，越小越好。ADE 看全部 64 个点的平均误差，FDE 只看最后一个点。

在这 17,280 个窗口上，SDK 达到了平均时延 ≤100 ms 的目标，ADE 和 FDE 也均低于 FlashRT 原始基准。
