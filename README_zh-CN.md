# AutoDRRT Infer

[English](README.md) | 中文

AutoDRRT Infer 是面向自动驾驶感知和规划的推理模型集合。当前版本把可用模型统一放在 `model/` 目录下，包含 Alpamayo 1.5 VLA 推理包以及 BEV 感知组件。

## 当前包含的内容

- **VLA** 结合多路视觉信息和车辆历史状态，预测车辆未来行驶轨迹。
- **BEV** 将多摄像头或其他传感器信息转换为鸟瞰视角表示，用于三维感知。
- **CNN** 目录包含 `GeneralAccelerator` 工具，用于常见 CNN 模型的推理优化。它会分别测试 TensorRT 引擎在普通 GPU 路径和 DLA 路径下的性能，并保留 QPS 更高的引擎。

## 目录结构

```text
model/
├── vla/
│   ├── Alpamayo_1.5/       # Thor 上运行 Alpamayo 1.5 的推理包
│   └── OmniDrive/          # OmniDrive VLA 训练、部署和评测代码
├── cnn/
│   └── GeneralAccelerator/ # 常见 CNN 推理优化工具
└── bev/
    ├── bevdet_export/      # BEVDet 模型导出工具
    ├── bevdet_train/       # BEVDet 训练代码和配置
    ├── ros2_bevdet/        # ROS 2 BEVDet 推理节点
    ├── ros2_bevformer/     # ROS 2 BEVFormer 推理节点
    ├── ros2_bevfusion/     # CUDA/TensorRT BEVFusion 推理
    └── README.md           # BEV 使用说明
```

Alpamayo 推理包的详细说明见 [`model/vla/Alpamayo_1.5/README.md`](model/vla/Alpamayo_1.5/README.md)。

## 运行环境

Alpamayo 1.5 推理包面向 NVIDIA Jetson AGX Thor 和 Linux ARM64。需要准备：

- 可正常使用的 NVIDIA JetPack 和 NVIDIA 容器运行时
- 支持 GPU 的 Docker
- 已下载所需 Alpamayo 模型的 Hugging Face 缓存目录
- 构建镜像或安装依赖时可访问网络

CNN、BEV 训练和 ROS 2 模块有各自的依赖，请先阅读对应目录中的 README 和 requirements 文件。

## 在 Jetson AGX Thor 上快速启动

进入发布包所在目录后执行：

```bash
sha256sum -c SHA256SUMS
sudo docker build -t autodrrt-infer:1.0.0 model/vla/Alpamayo_1.5
```

运行容器时，把下面的缓存路径换成实际路径：

```bash
cache=/path/to/huggingface-cache
sudo docker run --rm --runtime=nvidia --gpus all --shm-size=16g \
  --mount "type=bind,src=$cache,dst=/models,readonly" \
  autodrrt-infer:1.0.0
```

如果运行环境已经准备好，也可以直接安装 wheel 并做健康检查：

```bash
export HF_HOME=/path/to/huggingface-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m pip install --no-index --no-deps model/vla/Alpamayo_1.5/*.whl
python model/vla/Alpamayo_1.5/doctor.py
```

健康检查成功时应看到 `OK`，并确认 Thor 运行时的模块和符号可以正常加载。

## 最小 Python 调用示例

SDK 接收按时间排列的输入窗口。每个窗口包含图像、摄像头编号，以及车辆近期的位置和朝向历史。

```python
import AutoDRRT.Infer as infer

def predict(frames):
    def inputs(frame):
        return (
            frame["image_frames"],
            frame["camera_indices"],
            frame["ego_history_xyz"],
            frame["ego_history_rot"],
        )

    frames = iter(frames)
    frontend = infer.load_v21a()
    frontend.step(*inputs(next(frames)))

    with infer.AsyncTrajectory(frontend) as pipeline:
        for frame in frames:
            window = frontend.prepare_window(*inputs(frame))
            result = pipeline.submit(window).result()
            yield result["pred_xyz"]
```

完整输入格式、异步执行方式、模型准备和性能数据请查看 Alpamayo 包中的 README。

## CNN 推理优化

CNN 模块位于 `model/cnn/GeneralAccelerator/`，用于在支持 TensorRT 的 NVIDIA 平台上优化常见 CNN 模型的推理性能。工具可以比较普通 GPU 路径和 DLA 路径生成的两个引擎，测试完成后保留 QPS 更高的引擎。具体参数和模型接入方式请查看其中的 `Makefile`、`main.cpp` 和 `include/GeneralAccelerator.hpp`。


## BEV 模型与工具

`model/bev/` 当前包含多个 BEV 感知模型和部署模块。它们的共同目标是把多摄像头、激光雷达或其他传感器信息转换到统一的鸟瞰视角，在 BEV 空间中完成目标检测、特征融合或场景理解。

### 1. BEVDet

BEVDet 相关内容分为训练、模型导出和 ROS 2 推理三个阶段：

- `bevdet_train/`：用于 BEVDet 模型训练、配置管理和数据准备，包含 `configs/`、训练工具和依赖文件。
- `bevdet_export/`：用于将训练得到的 BEVDet 模型导出为 ONNX，并生成 TensorRT 或 C++ 推理所需的配置文件。
- `ros2_bevdet/`：基于 ROS 2 的 BEVDet 推理节点，负责加载 TensorRT 引擎、接收传感器数据并发布检测结果。

典型流程是先在 `bevdet_train/` 完成训练，再使用 `bevdet_export/` 导出 ONNX 或 YAML 配置，最后在 `ros2_bevdet/` 中构建并运行部署节点。

### 2. BEVFormer

`ros2_bevformer/` 用于 BEVFormer 的 TensorRT 部署和 ROS 2 集成。目录中包含 TensorRT 部署代码、算子实现、模型转换脚本、配置文件和 ROS 2 启动文件。它适合需要利用时序信息和多摄像头特征进行 BEV 感知的场景。

### 3. BEVFusion

`ros2_bevfusion/` 是 CUDA/TensorRT 推理实现，用于融合摄像头和激光雷达等多模态信息。该模块包含 ROS 2 节点、配置文件、C++/CUDA 源码以及示例数据，适合需要同时利用图像和点云信息的三维目标检测场景。

### 4. 数据和部署注意事项

- 训练、导出和部署使用的配置文件需要保持一致，特别是输入图像尺寸、摄像头顺序、坐标系和类别定义。
- TensorRT 引擎通常与 GPU 架构、CUDA、TensorRT 版本有关。更换设备后建议重新导出或重新构建引擎。
- ROS 2 模块启动前需要检查 `package.xml`、`CMakeLists.txt`、launch 文件和参数文件中的路径。
- `ros2_bevdet/`、`ros2_bevformer/` 和 `ros2_bevfusion/` 目录中可能包含构建产物或示例文件。正式部署时建议使用干净的构建目录，并根据各模块 README 安装依赖。

常用入口示例：

```bash
# BEVDet ROS 2 推理
ros2 launch ros2_bevdet bevdet.launch.xml

# BEVFormer ROS 2 推理
ros2 launch ros2_bevformer bevformer.launch.xml
```

具体模型转换命令、参数名称和输入数据格式，请以对应子目录中的 README、配置文件和脚本为准。

## 当前版本说明

本 README 针对当前仓库快照编写。部分目录中包含构建文件、缓存文件或嵌套的第三方项目。打包和部署前，请以各模块自己的说明为准。

## 许可证

请遵守各模块目录中附带的许可证。重新分发前，尤其需要阅读 `model/vla/Alpamayo_1.5/` 中的许可证文件。
