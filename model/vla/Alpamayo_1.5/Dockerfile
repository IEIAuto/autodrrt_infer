FROM nvcr.io/nvidia/pytorch:26.05-py3

ENV PATH=/opt/autodrrt-venv/bin:$PATH \
    PIP_CONSTRAINT=/opt/sdk/platform-constraints.txt \
    CUTE_DSL_ARCH=sm_101a FLASH_ATTENTION_ARCH=sm_100a \
    HF_HOME=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY platform-constraints.txt requirements-thor.txt build_alpamayo15_marlin.sh /opt/sdk/
RUN test "$(uname -m)" = aarch64 && python -m venv --system-site-packages /opt/autodrrt-venv \
    && python -m pip install --no-cache-dir -r /opt/sdk/requirements-thor.txt

# Use the same source revisions as the Thor acceptance environment.
RUN set -eux; \
    checkout() { git init -q "$1"; git -C "$1" fetch -q --depth=1 "$2" "$3"; git -C "$1" checkout -q --detach FETCH_HEAD; }; \
    checkout /tmp/flashdrive https://github.com/z-lab/flashdrive.git 26265174f0413db77c8a16d99993dbeecacf458f; \
    checkout /tmp/alpamayo15 https://github.com/NVlabs/alpamayo1.5.git a5bd40c0ae3e98d38a9f9710c8115ca41ddbd91b; \
    checkout /tmp/alpamayo-r1 https://github.com/NVlabs/alpamayo.git 4cda35d22bb257f0936ac272397627b9309ca211; \
    checkout /tmp/vllm https://github.com/vllm-project/vllm.git 89a77b10846fd96273cce78d86d2556ea582d26e; \
    python -m pip install --no-cache-dir --no-deps /tmp/flashdrive /tmp/alpamayo15 /tmp/alpamayo-r1; \
    VLLM_TARGET_DEVICE=empty python -m pip install --no-cache-dir --no-deps --no-build-isolation /tmp/vllm; \
    MAX_JOBS=4 bash /opt/sdk/build_alpamayo15_marlin.sh /tmp/vllm /tmp/marlin-build; \
    rm -r /tmp/flashdrive /tmp/alpamayo15 /tmp/alpamayo-r1 /tmp/vllm /tmp/marlin-build

COPY *.whl doctor.py LICENSE NOTICE /opt/sdk/
RUN python -m pip install --no-index --no-deps /opt/sdk/*.whl \
    && python -c 'import torch, vllm._C; assert hasattr(torch.ops._C, "marlin_gemm"); from AutoDRRT.Infer import load_v21a'
WORKDIR /opt/sdk
CMD ["python", "/opt/sdk/doctor.py"]
