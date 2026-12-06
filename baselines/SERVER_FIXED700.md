# 固定源实验的服务器要求

2026-12-04：当前 PT→TF 700 例的本机收尾和独立 agent 审核不依赖租用服务器。本机为 8 个逻辑 CPU、16 GiB 内存，已完成 DLLens、Gandalf、MirrorFuzz 各 700 例和 700 例源重放。此轮没有切换执行主机，保留同一 campaign 的环境身份。

后续需要统一 Linux 平台重新测量 CRAFT 与 baseline 的预算/耗时时，建议以下配置。这是依据当前实测工作负载给出的资源预留，不是未经运行的吞吐量保证。

| 项目 | 建议配置 |
| --- | --- |
| 系统 | Ubuntu 22.04 LTS，x86_64，支持 AVX2 的常规 Intel/AMD CPU |
| CPU | 8 vCPU；优先有稳定 CPU 配额的非突发型实例。4 个 case worker，每个框架子进程 1 个算子线程 |
| 内存 | 32 GiB；多环境、多随机种子/大型 fuzzing 可选 64 GiB |
| 磁盘 | 150 GB SSD；保留多轮证据或更广 fuzzing 时可选 200 GB |
| GPU | 本次 CPU 固定源实验不需要；Qwen 是远程 API，未部署本地生成模型 |
| 权限 | SSH、sudo、独立项目目录；能使用 venv，若使用容器则需 Docker 权限 |
| 网络 | 能访问当前 DashScope endpoint、GitHub、PyPI/PyTorch wheels；BGE-M3 权重可从本机按哈希传输或从官方来源下载 |

若以后另做 GPU 缺陷或 GPU 覆盖率实验，再选择对应 GPU/驱动/CUDA 环境并单列结果；不能把 GPU 测量拼进本轮 CPU 行。严格运行时间比较应在同一主机按一致资源限制安排各方法，避免一边独占、一边与其他重任务抢占。

固定核心依赖：Python 3.10、TensorFlow 2.20.0、PyTorch 2.7.1、torchvision 0.22.1、NumPy 1.26.4、Keras 3.10.0。官方 PyTorch 页面提供 2.7.1 的 CPU wheels；TensorFlow 2.20 的 Python 范围包含 3.10。

```sh
python3.10 -m venv baselines/.venv-fixed700-linux
baselines/.venv-fixed700-linux/bin/python -m pip install --upgrade pip
baselines/.venv-fixed700-linux/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
baselines/.venv-fixed700-linux/bin/python -m pip install tensorflow==2.20.0 keras==3.10.0 numpy==1.26.4 requests psutil==5.9.0 coverage==7.2.0
mkdir -p baselines/work
baselines/.venv-fixed700-linux/bin/python -m pip freeze > baselines/work/requirements.fixed700-linux.lock.txt
```

这些是待服务器实际验证的安装命令，不宣称已在该 Linux 主机完成验收。不要复制 macOS venv。CPU wheel 的版本可能带 `+cpu` 构建后缀；必须记录真实包版本，并为新服务器活动创建独立配置/输出目录，不能改写旧 campaign 的版本字段来绕过校验。

先在新主机重放冻结源及已保存目标，验证 fixture/代码哈希和框架执行，再启动任何新生成活动。P 的本轮结果会标注为两位独立 agent 审核，租用 GPU 不能替代独立语义审核。

LLM 条件继续固定 `qwen-plus-2025-12-01`、temperature=0、enable_thinking=false、max_tokens=4096；不要换成滚动别名。凭证通过环境变量或私有本机文件注入，不写入仓库/日志。需确认当前 key 对应地域的同一 endpoint 能稳定访问。

严格共同预算的服务器实验还需冻结 CRAFT 和各 baseline 的候选/修复上限、总 token 或总时间、随机种子、预处理成本及失败记账。当前历史 CRAFT 缺完整用量明细，搬到服务器只重跑新 baseline 仍不能补成严格同预算比较。

依据：[PyTorch 旧版本安装](https://pytorch.org/get-started/previous-versions/)、[TensorFlow 版本要求](https://www.tensorflow.org/install/source)、[TensorFlow pip 安装](https://www.tensorflow.org/install/pip)、[Qwen Plus 官方说明](https://help.aliyun.com/zh/model-studio/qwen-plus)。
