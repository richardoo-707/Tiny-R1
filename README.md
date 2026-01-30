# Tiny-R1: DeepSeek-R1 Paradigm Reproduction on Consumer GPUs

<div align="center">

![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)
![Framework](https://img.shields.io/badge/Framework-Ray%20%7C%20vLLM-green)
![Hardware](https://img.shields.io/badge/Hardware-2x%20RTX%204090-orange)
![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--Base-blue)

**基于 Ray 分布式架构与 vLLM 推理加速的 DeepSeek-R1 (GRPO) 低资源训练系统**

</div>

---

## 📖 项目简介 (Introduction)

本项目旨在消费级硬件上复现 **DeepSeek-R1** 的核心强化学习流程（GRPO）。针对 RLHF 训练中 **Rollout 生成极其耗时** 以及 **显存占用过高** 的核心痛点，设计并实现了一套**基于 Ray 的异构流水线架构**。

通过将推理（Inference）与训练（Training）解耦至异构 GPU 节点，并引入 **vLLM** 引擎进行极致加速，本项目成功在 **2x RTX 4090 (24GB)** 受限环境下，将 **Qwen3-Base** 模型在 GSM8K 数据集上的准确率从 **0% 提升至 74.4%**，实现了思维链（Chain-of-Thought）能力的显著涌现。

### 核心亮点
* **架构创新**：基于 **Ray** 实现推理与训练的物理分离与异步流水线并行。
* **极致加速**：集成 **vLLM (PagedAttention)**，相比传统 HuggingFace 生成吞吐量提升 **10倍+**。
* **成本优化**：采用 **4-bit QLoRA** + **Mini-batch Pipeline**，彻底解决 24G 显存 OOM 问题。
* **效果对齐**：在硬件成本降低 **70%** 的情况下，实现与 A800 全精度训练一致的效果。

---

## 📊 实验结果 (Benchmarks)

本项目通过严谨的 **A/B Test 对比实验** 验证了系统的优越性。

### 1. 效果验证：vs. NVIDIA A800 全精度基准
验证量化训练与低资源架构是否损害了强化学习的效果。

| 模型版本 | 硬件环境 | 训练精度 | GSM8K Accuracy | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Tiny-R1 (Ours)** | **2x RTX 4090** | **Int4 QLoRA** | **74.4%** | **✅ 效果持平** |
| A800 Baseline | 8x A800 | BF16 Full | ~76.8% | Benchmark |
| Qwen3-Base | - | - | 0.0% | Starting Point |

### 2. 架构验证：vs. 标准 DDP 集群模式
验证异构流水线架构是否优于传统的数据并行（Data Parallelism）架构。

| 架构模式 | 推理引擎 | 总吞吐量 (Tokens/sec) | 训练时长 (1 Epoch) | 提升幅度 |
| :--- | :--- | :--- | :--- | :--- |
| **Tiny-R1 (Ray)** | **vLLM** | **~1650** | **~12h** | **🚀 2.7x Speedup** |
| DDP Baseline | HF Native | ~610 | ~32.5h | - |

---

## 🛠️ 环境依赖 (Requirements)

* **操作系统**: Linux (推荐 Ubuntu 20.04+)
* **Python 版本**: >= 3.10
* **CUDA 版本**: >= 12.1
* **硬件要求**: 至少 2 张 NVIDIA 显卡 (每张显存 >= 22GB)

### 快速安装
```bash
# 安装基础依赖
pip install torch transformers peft bitsandbytes scipy tqdm

# 安装核心分布式与推理加速库
pip install ray[default] vllm
```

---

## 🚀 快速开始 (Quick Start)

### 1. 修改配置

在 `main.py` 中根据实际情况修改路径：

```python
MODEL_PATH = "/path/to/your/model"  # 基座模型存放路径
DATA_PATH = "/path/to/gsm8k.jsonl"   # GSM8K 数据路径
OUTPUT_DIR = "checkpoints"           # 训练权重保存路径
```

### 2. 启动分布式训练

直接运行主脚本，Ray 会自动接管 GPU 资源调度：

```bash
nohup python main.py > training.log 2>&1 &
```

---

## 📂 项目结构说明

| 文件 | 说明 |
| :--- | :--- |
| `main.py` | 系统总控。负责调度、Mini-batch 逻辑及断点续训。 |
| `inference.py` | 推理 Actor (GPU 1)。封装 vLLM，负责高并发 Rollout 生成。 |
| `training.py` | 训练 Actor (GPU 0)。执行 QLoRA 微调与参数更新。 |
| `math_verifier.py` | 奖励函数。负责答案提取与 Rule-based Reward 计算。 |

---

## 🧠 算法原理 (GRPO)

本项目完整复现了 DeepSeek-R1 的 **GRPO (Group Relative Policy Optimization)** 流程：

* **组采样 (Group Sampling)**：为每个题目生成 $G$ 个不同的推理路径。
* **奖励评估 (Reward Evaluation)**：通过判题器对答案进行打分（Correct=1.0, Format=0.1, Wrong=0.0）。
* **优势估计 (Advantage Estimation)**：利用组内分数标准化计算 Advantage，无需传统的 Critic 网络。
* **策略优化 (Policy Optimization)**：基于优势函数更新模型，诱导模型涌现思维链（CoT）。
