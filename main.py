"""
Tiny-R1 主入口文件
Mini-batch GRPO 训练 + Checkpointing + Resume

特性：
- 每步只处理 BATCH_SIZE 个 prompts，避免 OOM
- 每步保存 LoRA checkpoint（约 10 分钟/步，保证安全）
- 支持断点续训（自动检测 checkpoints/ 目录）
- Ctrl+C 安全退出并保存状态
"""

# 减轻 CUDA 显存碎片化，降低 OOM 概率（需在 import torch 前设置）
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import random
import gc
import shutil
import time
import signal
import sys
from typing import List, Dict, Tuple, Optional
from glob import glob

import ray
from tqdm import tqdm

from inference import InferenceActor
from training import TrainingActor
from math_verifier import MathVerifier


# ==================== 训练配置 ====================
BATCH_SIZE = 64           # 每步处理的 prompt 数量
GRPO_GROUP_SIZE = 8       # 每个 prompt 生成的候选数
NUM_EPOCHS = 1            # 训练轮数
DATA_FRACTION = 0.5       # 使用数据的比例（0.5 = 训练+测试各减半，节约时间）
CHECKPOINT_DIR = "checkpoints"
STATE_FILE = os.path.join(CHECKPOINT_DIR, "training_state.json")


class GracefulExit:
    """优雅退出处理器，捕获 Ctrl+C"""
    exit_now = False
    
    def __init__(self):
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)
    
    def exit_gracefully(self, signum, frame):
        print("\n[信号] 收到退出信号，将在当前步骤完成后保存并退出...")
        self.exit_now = True


def load_gsm8k_data(
    data_path: str,
    limit: Optional[int] = None,
    shuffle: bool = True,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """从 JSONL 加载 GSM8K 数据"""
    print(f"\n[数据加载] 从 {data_path} 加载数据...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if limit is not None and len(data) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                prompt, gt = entry.get("prompt", ""), entry.get("ground_truth", "")
                if prompt and gt:
                    data.append((prompt, gt))
            except json.JSONDecodeError as e:
                print(f"[警告] 第 {line_num} 行 JSON 解析失败: {e}")
                continue

    print(f"[数据加载] 成功加载 {len(data)} 条数据")
    if shuffle:
        random.seed(seed)
        random.shuffle(data)
        print(f"[数据加载] 数据已打乱 (seed={seed})")
    return data


def split_train_test(
    data: List[Tuple[str, str]],
    train_ratio: float = 0.8,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """划分训练集与测试集"""
    split_idx = int(len(data) * train_ratio)
    train_set, test_set = data[:split_idx], data[split_idx:]
    print(f"\n[数据划分] 训练集: {len(train_set)} 条 ({train_ratio*100:.1f}%)")
    print(f"[数据划分] 测试集: {len(test_set)} 条 ({(1-train_ratio)*100:.1f}%)")
    return train_set, test_set


def evaluate_model(
    inference_actor: InferenceActor,
    dataset: List[Tuple[str, str]],
    verifier: MathVerifier,
    output_file: str,
    lora_path: Optional[str] = None,
) -> Dict[str, float]:
    """评估模型"""
    print(f"\n[评估] 开始评估模型...")
    print(f"  - 数据集大小: {len(dataset)}")
    print(f"  - LoRA 路径: {lora_path if lora_path else 'None (基础模型)'}")

    prompts = [x[0] for x in dataset]
    ground_truths = [x[1] for x in dataset]

    print("  - 使用确定性推理 (temperature=0, n=1)...")
    rollout_future = inference_actor.generate_rollouts.remote(
        prompts=prompts,
        n=1,
        temperature=0.0,
        max_tokens=1024,
        lora_path=lora_path,
    )
    rollouts = ray.get(rollout_future)

    prompt_to_rollouts: Dict[str, List[Dict]] = {}
    for r in rollouts:
        p = r["prompt"]
        if p not in prompt_to_rollouts:
            prompt_to_rollouts[p] = []
        prompt_to_rollouts[p].append(r)

    correct_count = 0
    total_length = 0
    eval_results = []

    for i, (prompt, gt) in enumerate(dataset):
        if prompt not in prompt_to_rollouts or not prompt_to_rollouts[prompt]:
            continue
        completion = prompt_to_rollouts[prompt][0]["generated_text"]
        reward = verifier.verify(completion, gt)
        is_correct = reward >= 0.99
        if is_correct:
            correct_count += 1
        length = len(completion)
        total_length += length
        eval_results.append({
            "prompt": prompt,
            "response": completion,
            "ground_truth": gt,
            "is_correct": is_correct,
            "reward": reward,
            "length": length,
        })
        if (i + 1) % max(1, len(dataset) // 10) == 0:
            acc = correct_count / (i + 1) * 100
            avg_len = total_length / (i + 1)
            print(f"  - 进度: {i+1}/{len(dataset)} | Acc: {acc:.2f}% | Avg Length: {avg_len:.1f}")

    accuracy = correct_count / len(dataset) * 100 if dataset else 0.0
    avg_length = total_length / len(dataset) if dataset else 0.0

    out = {
        "metrics": {
            "accuracy": accuracy,
            "avg_length": avg_length,
            "total_samples": len(dataset),
            "correct_count": correct_count,
        },
        "results": eval_results,
    }
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[评估] 完成 | Accuracy: {accuracy:.2f}% | Avg Length: {avg_length:.1f}")
    return {"accuracy": accuracy, "avg_length": avg_length}


def find_latest_checkpoint() -> Tuple[Optional[str], int]:
    """查找最新的 checkpoint，返回 (lora_path, step_count)"""
    if not os.path.exists(CHECKPOINT_DIR):
        return None, 0
    
    # 查找所有 step_* 目录
    ckpt_dirs = glob(os.path.join(CHECKPOINT_DIR, "step_*"))
    if not ckpt_dirs:
        return None, 0
    
    # 解析 step 编号并排序
    step_info = []
    for d in ckpt_dirs:
        basename = os.path.basename(d)
        try:
            # 格式: step_N_reward_X.XX
            parts = basename.split("_")
            step_num = int(parts[1])
            step_info.append((step_num, d))
        except (IndexError, ValueError):
            continue
    
    if not step_info:
        return None, 0
    
    step_info.sort(key=lambda x: x[0], reverse=True)
    latest_step, latest_dir = step_info[0]
    
    # 检查目录是否包含 LoRA 文件
    if os.path.exists(os.path.join(latest_dir, "adapter_config.json")):
        return latest_dir, latest_step
    
    return None, 0


def save_checkpoint(
    lora_path: str,
    step: int,
    avg_reward: float,
    consumed_samples: int,
):
    """保存 checkpoint 和训练状态"""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # Checkpoint 目录名: step_N_reward_X.XX
    ckpt_name = f"step_{step}_reward_{avg_reward:.2f}"
    ckpt_dir = os.path.join(CHECKPOINT_DIR, ckpt_name)
    
    # 如果已存在同名目录，删除
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    
    # 复制 LoRA 权重
    shutil.copytree(lora_path, ckpt_dir)
    
    # 保存训练状态
    state = {
        "current_step": step,
        "consumed_samples": consumed_samples,
        "avg_reward": avg_reward,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)
    
    return ckpt_dir


def load_training_state() -> Dict:
    """加载训练状态"""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"current_step": 0, "consumed_samples": 0}


def main():
    """主函数：Mini-batch GRPO 训练 + Checkpoint + Resume"""
    
    # 注册优雅退出
    graceful_exit = GracefulExit()
    
    limit = None  # Debug: 设为整数可限制数据条数

    print("=" * 60)
    print("Tiny-R1 Mini-batch GRPO Training")
    print("=" * 60)

    INFERENCE_MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen3-8B-AWQ"
    TRAINING_MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen3-8B-Base"
    DATA_PATH = "/root/autodl-tmp/data/gsm8k_train.jsonl"

    print(f"\n[配置] 推理模型 (AWQ): {INFERENCE_MODEL_PATH}")
    print(f"[配置] 训练模型 (Base): {TRAINING_MODEL_PATH}")
    print(f"[配置] 数据路径: {DATA_PATH}")
    print(f"[配置] BATCH_SIZE={BATCH_SIZE} | GRPO_GROUP_SIZE={GRPO_GROUP_SIZE}")
    print(f"[配置] DATA_FRACTION={DATA_FRACTION} (训练+测试数据量)")
    print(f"[配置] Checkpoint 目录: {CHECKPOINT_DIR}")

    # -------------------- 检查是否有 Checkpoint 可恢复 --------------------
    resume_lora_path, resume_step = find_latest_checkpoint()
    training_state = load_training_state()
    
    if resume_lora_path:
        print(f"\n[恢复] 检测到 Checkpoint: {resume_lora_path}")
        print(f"  - 已完成步数: {resume_step}")
        print(f"  - 已消耗样本: {training_state.get('consumed_samples', 0)}")
        print(f"  - 将从 Step {resume_step + 1} 继续训练")
    else:
        print(f"\n[初始化] 未检测到 Checkpoint，从头开始训练")

    # -------------------- Ray 初始化 --------------------
    ray.init(ignore_reinit_error=True, log_to_driver=True)
    print("[初始化] Ray 集群启动成功")

    # -------------------- GPU 数量检查（避免单卡双 Actor 导致 OOM）--------------------
    cluster_resources = ray.cluster_resources()
    num_gpus = int(cluster_resources.get("GPU", 0))
    if num_gpus < 2:
        print("\n[错误] 本脚本需要至少 2 张 GPU：TrainingActor 与 InferenceActor 各占一卡。")
        print(f"  当前 Ray 可见 GPU 数: {num_gpus}")
        print("  若只有 1 张卡，两 Actor 会挤在同一卡上，极易显存溢出 (OOM)。")
        print("  请使用 2 张及以上 GPU 再运行，或在启动前设置 CUDA_VISIBLE_DEVICES=0,1 等。")
        sys.exit(1)
    print(f"[检查] 可用 GPU 数: {num_gpus}（Training 与 Inference 将各占一卡，无混用）")

    # -------------------- 使用 Placement Group 固定两 Actor 各占一卡，避免 GPU 混用 --------------------
    # Ray 默认按创建顺序分配 GPU，但不保证「训练=物理0、推理=物理1」。
    # 使用 placement group 确保两个 Actor 分别占用两个不同的 GPU，不会挤在同一张卡上。
    pg = ray.util.placement_group(
        [{"CPU": 1, "GPU": 1}, {"CPU": 1, "GPU": 1}],
        strategy="STRICT_SPREAD",
    )
    ray.get(pg.ready())

    # -------------------- Actor 创建 --------------------
    print("\n" + "=" * 60)
    print("创建 Actor 实例")
    print("=" * 60)

    print("\n[创建 Actor] TrainingActor（占第 1 张 GPU）...")
    training_actor = TrainingActor.options(
        placement_group=pg,
        placement_group_bundle_index=0,
    ).remote(
        model_path=TRAINING_MODEL_PATH,
        learning_rate=1e-5,
        lora_r=16,
        lora_alpha=32,
    )
    print("[创建 Actor] TrainingActor 创建成功")

    print("[创建 Actor] 等待 TrainingActor 模型加载...")
    time.sleep(5)

    print("\n[创建 Actor] InferenceActor（占第 2 张 GPU）...")
    inference_actor = InferenceActor.options(
        placement_group=pg,
        placement_group_bundle_index=1,
    ).remote(
        model_path=INFERENCE_MODEL_PATH,
        lora_path=resume_lora_path,  # 如果有 checkpoint 则加载
    )
    print("[创建 Actor] InferenceActor 创建成功")

    verifier = MathVerifier(format_reward=0.1)
    print("[初始化] MathVerifier 创建成功")

    # -------------------- 数据加载 --------------------
    print("\n" + "=" * 60)
    print("数据加载与划分")
    print("=" * 60)

    all_data = load_gsm8k_data(DATA_PATH, limit=limit, shuffle=True, seed=42)
    # 按比例缩减数据集（节约训练时间）
    if DATA_FRACTION < 1.0:
        n_keep = max(1, int(len(all_data) * DATA_FRACTION))
        all_data = all_data[:n_keep]
        print(f"[数据加载] 使用 {DATA_FRACTION*100:.0f}% 数据: {len(all_data)} 条")
    train_set, test_set = split_train_test(all_data, train_ratio=0.8)

    # -------------------- 基线评估 --------------------
    print("\n" + "=" * 60)
    print("基线评估 (Baseline Evaluation)")
    print("=" * 60)

    baseline_file = "eval_baseline.json"
    if os.path.exists(baseline_file):
        print(f"\n[基线评估] 使用已有 {baseline_file}，跳过评估")
        with open(baseline_file, "r", encoding="utf-8") as f:
            baseline_metrics = json.load(f).get("metrics", {})
        baseline_acc = baseline_metrics.get("accuracy", 0.0)
        baseline_avg_len = baseline_metrics.get("avg_length", 0.0)
        print(f"  - Baseline Accuracy: {baseline_acc:.2f}% | Avg CoT Length: {baseline_avg_len:.1f}")
    else:
        baseline_metrics = evaluate_model(
            inference_actor=inference_actor,
            dataset=test_set,
            verifier=verifier,
            output_file=baseline_file,
            lora_path=None,
        )
        baseline_acc = baseline_metrics["accuracy"]
        baseline_avg_len = baseline_metrics["avg_length"]

    # -------------------- Mini-batch GRPO 训练循环 --------------------
    print("\n" + "=" * 60)
    print("GRPO 训练循环 (Mini-batch + Checkpointing)")
    print("=" * 60)

    current_adapter_path: Optional[str] = resume_lora_path
    train_prompts = [x[0] for x in train_set]
    train_ground_truths = [x[1] for x in train_set]
    n_train = len(train_prompts)

    num_batches_per_epoch = (n_train + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = num_batches_per_epoch * NUM_EPOCHS
    
    # 恢复时跳过已完成的步骤
    start_step = resume_step
    consumed_samples = training_state.get("consumed_samples", 0)

    print(f"\n[训练] 总 batch 数/epoch: {num_batches_per_epoch} | 总步数: {total_steps}")
    print(f"[训练] 每步 rollouts: {BATCH_SIZE} prompts x {GRPO_GROUP_SIZE} = {BATCH_SIZE * GRPO_GROUP_SIZE}")
    if start_step > 0:
        print(f"[训练] 从 Step {start_step + 1} 继续，跳过前 {consumed_samples} 样本")
    print(f"\n[提示] 按 Ctrl+C 可安全退出并保存当前进度\n")

    global_step = start_step
    pbar = tqdm(
        total=total_steps,
        initial=start_step,
        desc="GRPO Training",
        unit="batch",
    )
    
    training_interrupted = False

    try:
        for epoch in range(NUM_EPOCHS):
            # 计算该 epoch 的起始位置（恢复时跳过已处理的样本）
            if epoch == 0 and consumed_samples > 0:
                epoch_start = consumed_samples
            else:
                epoch_start = 0
            
            for batch_start in range(epoch_start, n_train, BATCH_SIZE):
                # 检查是否收到退出信号
                if graceful_exit.exit_now:
                    print("\n[退出] 收到退出信号，保存当前进度...")
                    training_interrupted = True
                    break
                
                batch_end = min(batch_start + BATCH_SIZE, n_train)
                batch_prompts = train_prompts[batch_start:batch_end]
                batch_gts = train_ground_truths[batch_start:batch_end]
                global_step += 1
                consumed_samples = batch_end

                # --- 1. Rollout ---
                rollout_future = inference_actor.generate_rollouts.remote(
                    prompts=batch_prompts,
                    n=GRPO_GROUP_SIZE,
                    temperature=0.8,
                    max_tokens=1024,
                    lora_path=current_adapter_path,
                )
                rollouts = ray.get(rollout_future)

                # --- 2. Reward ---
                prompt_to_rollouts = {}
                for r in rollouts:
                    p = r["prompt"]
                    if p not in prompt_to_rollouts:
                        prompt_to_rollouts[p] = []
                    prompt_to_rollouts[p].append(r)

                rewards = []
                rollout_prompts = []
                rollout_completions = []

                for prompt, gt in zip(batch_prompts, batch_gts):
                    if prompt not in prompt_to_rollouts:
                        continue
                    for r in prompt_to_rollouts[prompt]:
                        completion = r["generated_text"]
                        reward = verifier.verify(completion, gt)
                        rewards.append(reward)
                        rollout_prompts.append(prompt)
                        rollout_completions.append(completion)

                avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
                cot_lengths = [len(c) for c in rollout_completions]
                avg_cot_length = sum(cot_lengths) / len(cot_lengths) if cot_lengths else 0.0

                # --- 3. Train ---
                if not rollout_prompts:
                    pbar.update(1)
                    del rollouts, prompt_to_rollouts, rewards, rollout_prompts, rollout_completions, cot_lengths
                    gc.collect()
                    continue

                # 更小 batch 避免 backward 时 OOM（24GB 显存限制）
                train_future = training_actor.train_step.remote(
                    prompts=rollout_prompts,
                    completions=rollout_completions,
                    rewards=rewards,
                    batch_size=4,
                    gradient_accumulation_steps=8,
                )
                train_result = ray.get(train_future)
                loss = train_result["loss"]
                new_lora_path = train_result["lora_path"]
                if not os.path.isabs(new_lora_path):
                    new_lora_path = os.path.abspath(new_lora_path)
                current_adapter_path = new_lora_path

                # --- 4. Logging ---
                pbar.set_postfix(
                    loss=f"{loss:.4f}",
                    reward=f"{avg_reward:.4f}",
                    cot_len=f"{avg_cot_length:.1f}",
                )
                pbar.update(1)
                
                # 详细日志
                tqdm.write(
                    f"Step {global_step}/{total_steps} | "
                    f"Loss={loss:.6f} | "
                    f"Reward={avg_reward:.4f} | "
                    f"CoT Len={avg_cot_length:.1f} | "
                    f"Samples={consumed_samples}/{n_train}"
                )

                # --- 5. Checkpoint (每步保存) ---
                ckpt_dir = save_checkpoint(
                    lora_path=current_adapter_path,
                    step=global_step,
                    avg_reward=avg_reward,
                    consumed_samples=consumed_samples,
                )
                tqdm.write(f"[Checkpoint] 已保存 -> {ckpt_dir}")

                # --- 6. Cleanup ---
                del rollouts, prompt_to_rollouts, rewards, rollout_prompts, rollout_completions, cot_lengths, train_result
                gc.collect()
            
            if training_interrupted:
                break

    except KeyboardInterrupt:
        print("\n[中断] 训练被手动中断")
        training_interrupted = True
    except Exception as e:
        print(f"\n[错误] 训练出错: {e}")
        training_interrupted = True
        raise
    finally:
        pbar.close()
        
        # 中断时保存最终状态
        if training_interrupted and current_adapter_path and global_step > start_step:
            print(f"\n[保存] 保存最终状态...")
            try:
                final_reward = avg_reward
            except NameError:
                final_reward = 0.0
            save_checkpoint(
                lora_path=current_adapter_path,
                step=global_step,
                avg_reward=final_reward,
                consumed_samples=consumed_samples,
            )
            print(f"[保存] 已保存 Step {global_step} 的 Checkpoint")

    # -------------------- 最终评估（仅在完整训练后）--------------------
    if not training_interrupted and current_adapter_path:
        print("\n" + "=" * 60)
        print("最终评估 (Final Evaluation)")
        print("=" * 60)

        final_metrics = evaluate_model(
            inference_actor=inference_actor,
            dataset=test_set,
            verifier=verifier,
            output_file="eval_final.json",
            lora_path=current_adapter_path,
        )
        final_acc = final_metrics["accuracy"]
        final_avg_len = final_metrics["avg_length"]

        # -------------------- 实验报告 --------------------
        print("\n" + "=" * 60)
        print("       TINY-R1 EXPERIMENT REPORT")
        print("=" * 60)

        acc_lift = (final_acc / baseline_acc - 1) * 100 if baseline_acc > 0 else 0.0
        len_change = final_avg_len - baseline_avg_len

        print(f"[Metrics]        Baseline      Final      Change")
        print("-" * 50)
        print(f"Accuracy:        {baseline_acc:6.2f}%   ->   {final_acc:6.2f}%    (Lift: {acc_lift:+6.2f}%)")
        print(f"Avg CoT Length:  {baseline_avg_len:6.1f}     ->   {final_avg_len:6.1f}      (Δ: {len_change:+6.1f})")
        print("-" * 50)
        print("[Files] Baseline: eval_baseline.json | Final: eval_final.json")

    # -------------------- 清理 --------------------
    print("\n[清理] 关闭 Ray 集群...")
    ray.shutdown()
    
    print("\n" + "=" * 60)
    if training_interrupted:
        print(f"训练已中断于 Step {global_step}")
        print(f"下次运行 python main.py 将自动从 Step {global_step + 1} 继续")
    else:
        print("Tiny-R1 训练完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
