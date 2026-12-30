# AutoDRRT Infer

[中文说明](README_zh-CN.md) | English

AutoDRRT Infer is an inference model collection for autonomous-driving perception and planning. This repository currently organizes the available models under `model/` and includes the Alpamayo 1.5 VLA package together with BEV perception components.

## What is included

- **VLA** combines visual information and vehicle history to produce a future driving trajectory.
- **BEV** converts multi-camera or sensor information into a bird's-eye-view representation for 3D perception.
- **CNN** contains the `GeneralAccelerator` tool for optimizing inference of common CNN models. It benchmarks TensorRT engines with and without DLA, then keeps the faster engine.

## Repository layout

```text
model/
├── vla/
│   ├── Alpamayo_1.5/       # Alpamayo 1.5 inference package for Thor
│   └── OmniDrive/          # OmniDrive VLA training, deployment and evaluation
├── cnn/
│   └── GeneralAccelerator/ # Common CNN inference optimization
└── bev/
    ├── bevdet_export/      # BEVDet model export tools
    ├── bevdet_train/       # BEVDet training and configuration
    ├── ros2_bevdet/        # ROS 2 BEVDet inference node
    ├── ros2_bevformer/     # ROS 2 BEVFormer inference node
    ├── ros2_bevfusion/     # CUDA/TensorRT BEVFusion inference
    └── README.md           # BEV usage notes
```

The original perception notes are available at [`model/README_perception.md`](model/README_perception.md). The Alpamayo package has its own detailed guide at [`model/vla/Alpamayo_1.5/README.md`](model/vla/Alpamayo_1.5/README.md).

## Requirements

The Alpamayo 1.5 inference package targets an NVIDIA Jetson AGX Thor with Linux ARM64. You need:

- NVIDIA JetPack and a working NVIDIA container runtime
- Docker with GPU access
- A local Hugging Face model cache for the required Alpamayo models
- Network access when building the image or downloading dependencies

The CNN, BEV training, and ROS 2 components have their own dependencies. Follow the README or requirement files inside each component before running them.

## Quick start on Jetson AGX Thor

From the directory containing the release package:

```bash
sha256sum -c SHA256SUMS
sudo docker build -t autodrrt-infer:1.0.0 model/vla/Alpamayo_1.5
```

To run the container with a local model cache, replace the cache path with your own path:

```bash
cache=/path/to/huggingface-cache
sudo docker run --rm --runtime=nvidia --gpus all --shm-size=16g \
  --mount "type=bind,src=$cache,dst=/models,readonly" \
  autodrrt-infer:1.0.0
```

If the runtime is already prepared, install the wheel and run the health check:

```bash
export HF_HOME=/path/to/huggingface-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m pip install --no-index --no-deps model/vla/Alpamayo_1.5/*.whl
python model/vla/Alpamayo_1.5/doctor.py
```

A successful health check should report `OK` and confirm that the Thor runtime imports and symbols are available.

## Minimal Python usage

The SDK consumes a sequence of time windows. Each window contains camera frames, camera indices, and the recent vehicle position and rotation history.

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

See the package README for the complete input format, asynchronous execution details, model preparation, and benchmark information.

## CNN inference optimization

The CNN module is located at `model/cnn/GeneralAccelerator/`. It is intended for common CNN inference optimization on TensorRT-capable NVIDIA platforms. The tool can compare two generated engines, one using the normal GPU path and one using DLA, and keeps the engine with the higher measured QPS. See its `Makefile`, `main.cpp`, and `include/GeneralAccelerator.hpp` for the command-line parameters and model-specific integration.

## BEV models and tools

The `model/bev/` directory contains several BEV perception models and deployment modules. They transform camera, lidar, or other sensor data into a common bird's-eye-view representation for 3D detection and scene understanding.

### 1. BEVDet

BEVDet is organized into three stages:

- `bevdet_train/` contains training code, configuration files, data preparation tools, and dependencies.
- `bevdet_export/` exports trained models to ONNX and generates configuration files for TensorRT or C++ inference.
- `ros2_bevdet/` provides a ROS 2 inference node that loads TensorRT engines, receives sensor data, and publishes detection results.

A typical workflow is to train the model in `bevdet_train/`, export ONNX and YAML files with `bevdet_export/`, then build and run the deployment node in `ros2_bevdet/`.

### 2. BEVFormer

`ros2_bevformer/` provides TensorRT deployment and ROS 2 integration for BEVFormer. It includes deployment code, custom operators, model conversion scripts, configuration files, and ROS 2 launch files. It is suitable for BEV perception that uses multi-camera and temporal information.

### 3. BEVFusion

`ros2_bevfusion/` provides a CUDA/TensorRT implementation for fusing camera and lidar information. It includes a ROS 2 node, configuration files, C++/CUDA sources, and example data for multimodal 3D object detection.

### 4. Data and deployment notes

- Keep the training, export, and deployment configurations consistent, especially image size, camera order, coordinate systems, and class definitions.
- TensorRT engines are usually tied to the GPU architecture, CUDA version, and TensorRT version. Re-export or rebuild the engine when moving to another device.
- Before launching a ROS 2 module, check its `package.xml`, `CMakeLists.txt`, launch files, and parameter paths.
- The ROS 2 directories may contain build outputs or example files. Use a clean build directory for formal deployment and follow each module's README for dependencies.

Common entry points are:

```bash
# BEVDet ROS 2 inference
ros2 launch ros2_bevdet bevdet.launch.xml

# BEVFormer ROS 2 inference
ros2 launch ros2_bevformer bevformer.launch.xml
```

For exact conversion commands, parameter names, and input formats, follow the README files, configuration files, and scripts inside each module.
## Repository status

This README describes the current repository snapshot. Some directories contain generated build files, cached artifacts, or nested third-party projects. Check the component-specific documentation before packaging or deploying them.

## License

Please follow the license files included with each component. In particular, review the license inside `model/vla/Alpamayo_1.5/` before redistribution.





