"""pip constraints = exact versions of the shared venv this release was tested with.

Generated 2026-11-27 from Dev/venv-torch214 (torch 2.14.1+cu126). The installer passes
these pins with `-c` to reproduce the tested dependency versions. torch, torchvision,
nvidia-* and triton are excluded so the installer can select the GPU runtime separately.
"""

CONSTRAINTS = """\
absl-py==2.5.1
albumentations==2.0.8
antialiased-cnns==0.3
anyio==4.16.0
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
colorama==0.4.6
einops==0.8.2
ema-pytorch==0.8.3
filelock==4.2.4
flatbuffers==25.12.19
fsspec==2026.9.0
grpcio==1.85.4
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.16.2
httpx2==2.16.2
huggingface_hub==2.5.0
idna==3.20
Jinja2==3.1.6
lmdb==3.0.0
Markdown==3.11.4
markdown-it-py==4.3.0
MarkupSafe==3.0.3
mdurl==0.1.2
ml_dtypes==0.7.0
mpmath==1.3.0
msgspec==0.22.0
networkx==3.7
numpy==2.5.4
onnx==1.23.2
onnxruntime-gpu==1.26.0
opencv-python==5.1.0.95
packaging==26.4
pillow==13.0.0
protobuf==7.36.2
pycparser==3.12
Pygments==2.21.0
pytorch_optimizer==4.1.1
pyvips==3.2.0
pyvips-binary==8.18.7
PyWavelets==1.10.0
PyYAML==6.0.4
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scipy==1.18.1
spandrel==0.4.2
spandrel_extra_arches==0.2.0
sympy==1.14.0
tensorboard==2.21.0
tensorboard-data-server==0.7.2
timm==1.0.31
toml==0.10.2
tqdm==4.70.1
truststore==0.10.5
typing_extensions==4.16.0
urllib3==2.8.0
Werkzeug==3.1.9
"""
