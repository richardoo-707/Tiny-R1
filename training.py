"""
TrainingActor - 使用 PyTorch 进行 GRPO 算法训练（QLoRA NF4 量化）

该 Actor 运行在 GPU 0 上，负责：
1. 加载基础模型并配置 QLoRA 适配器（NF4 Int4 量化 + LoRA）
2. 接收来自 InferenceActor 的 rollouts（prompts + completions）
3. 计算 GRPO Loss 并更新模型权重
4. 保存更新后的 LoRA 权重供 InferenceActor 使用

架构说明：
- Ray 会自动为每个 Actor 分配独立的 GPU（通过 CUDA_VISIBLE_DEVICES）
- 在 Actor 内部，我们统一使用 "cuda:0"，因为 Ray 已经做了设备隔离
- device_map="auto": 自动处理设备分配，依靠 Ray 的资源隔离自动使用分配给它的显卡（GPU 0）
- 使用 QLoRA (Quantized LoRA) 策略：
    * NF4 (NormalFloat4) Int4 量化：显存占用减少约 75%
    * LoRA 微调：只训练 <1% 的参数
    * 组合效果：7B 模型在 24GB GPU 上可轻松训练
- QLoRA 的优势：
    * 训练精度接近全量微调（量化仅影响推理，训练时使用高精度）
    * 显存占用大幅减少，适配消费级 GPU
    * 训练速度与全量微调相当（只训练 LoRA 参数）
"""

from typing import List, Dict, Optional, Any
import os
import tempfile
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel, TaskType, prepare_model_for_kbit_training
import ray


@ray.remote(num_gpus=1)
class TrainingActor:
    """
    训练 Actor，使用 PyTorch 进行 GRPO 算法训练
    
    该 Actor 被 Ray 调度到独立的 GPU 上（通常是 GPU 1），
    负责计算损失并更新模型权重。
    """
    
    def __init__(
        self,
        model_path: str,
        learning_rate: float = 1e-5,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_target_modules: Optional[List[str]] = None,
    ):
        """
        初始化训练模型和优化器
        
        Args:
            model_path: HuggingFace 模型路径或本地路径
            learning_rate: 学习率
            lora_r: LoRA 的秩（rank），控制适配器的容量
                r=16 是一个常用的平衡值，既能表达复杂模式又不会过度参数化
            lora_alpha: LoRA 的缩放因子，通常设置为 r 的 2 倍
                alpha 越大，LoRA 的影响越大
            lora_target_modules: 要应用 LoRA 的模块名称列表
                通常选择 attention 层的 q_proj 和 v_proj，因为这些层对任务最敏感
        """
        # 设置设备
        # Ray 已经通过 CUDA_VISIBLE_DEVICES 隔离了 GPU
        # 所以这里统一使用 "cuda:0" 即可
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # 加载 tokenizer
        # 注意：使用 Base 模型的 tokenizer 以确保一致性
        # Qwen3 系列的 Base 和 AWQ 模型共享相同的 tokenizer
        # 这确保了训练和推理时的 tokenization 一致性
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,  # Qwen3 可能需要信任远程代码
        )
        # 确保 pad_token 存在
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 配置 QLoRA 量化参数
        # BitsAndBytesConfig 用于配置 4-bit 量化
        # load_in_4bit=True: 启用 4-bit 量化加载
        # bnb_4bit_quant_type="nf4": 使用 NF4 (NormalFloat4) 量化类型
        #   NF4 是一种专门为神经网络权重设计的量化格式，精度损失最小
        # bnb_4bit_compute_dtype=torch.bfloat16: 计算时使用 bfloat16
        #   利用 Ampere 架构（RTX 30/40 系列）的 Tensor Core 加速
        #   相比 float32，显存占用减半，速度提升 2-3 倍
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,  # 启用 4-bit 量化
            bnb_4bit_quant_type="nf4",  # 使用 NF4 量化类型
            bnb_4bit_compute_dtype=torch.bfloat16,  # 计算时使用 bfloat16
            bnb_4bit_use_double_quant=True,  # 启用双量化（进一步压缩）
        )
        
        # 加载基础模型（使用 QLoRA 量化）
        # quantization_config: 传入量化配置，模型权重会被量化为 Int4
        # device_map="auto": 自动处理设备分配，依靠 Ray 的资源隔离自动使用分配给它的显卡（GPU 0）
        # trust_remote_code=True: 允许执行模型仓库中的自定义代码
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,  # QLoRA 量化配置
            trust_remote_code=True,
            device_map="auto",  # 自动处理设备分配，确保使用 GPU 0
        )
        
        # 关键步骤：准备模型进行 k-bit 训练
        # 这一步必须在应用 LoRA 之前调用
        # 它会：
        #   1. 将量化层设置为训练模式
        #   2. 添加必要的梯度检查点（gradient checkpointing）
        #   3. 确保量化参数可以正确更新
        self.base_model = prepare_model_for_kbit_training(self.base_model)
        
        # 配置 LoRA
        # LoRA (Low-Rank Adaptation) 是一种参数高效的微调方法
        # 原理：在原始权重矩阵 W 旁边添加一个低秩分解的适配器 A*B
        # 只训练 A 和 B，而不修改原始权重 W
        # 优势：
        #   1. 显存占用大幅减少（只训练 <1% 的参数）
        #   2. 训练速度快（参数少，梯度计算快）
        #   3. 可以轻松切换不同的适配器（适合多任务场景）
        #   4. 避免 catastrophic forgetting（原始权重保持不变）
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,  # 因果语言模型任务
            r=lora_r,  # LoRA 秩
            lora_alpha=lora_alpha,  # LoRA 缩放因子
            target_modules=lora_target_modules,  # 目标模块
            lora_dropout=0.1,  # Dropout 防止过拟合
            bias="none",  # 不训练 bias 参数
        )
        
        # 将模型包装为 PEFT 模型（QLoRA）
        # 注意：不需要手动调用 .to(device)，因为 device_map="auto" 已经处理了设备分配
        # 而且量化模型通常分布在多个设备上，手动移动可能导致错误
        self.model = get_peft_model(self.base_model, lora_config)
        
        # 显式启用梯度检查点，进一步降低显存，避免 OOM（QLoRA 下配合 4bit 已量化）
        if getattr(self.model, "gradient_checkpointing_enable", None) is not None:
            self.model.gradient_checkpointing_enable()
        
        # 打印可训练参数数量（用于调试）
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
              f"({100 * trainable_params / total_params:.2f}%)")
        
        # 初始化优化器
        # AdamW 是 Transformer 模型训练的标准优化器
        # weight_decay 用于 L2 正则化，防止过拟合
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
        )
        
        # 创建临时目录用于保存 LoRA 权重
        self.temp_dir = tempfile.mkdtemp(prefix="tiny_r1_lora_")
        print(f"LoRA weights will be saved to: {self.temp_dir}")
    
    def train_step(
        self,
        prompts: List[str],
        completions: List[str],
        rewards: List[float],
        batch_size: int = 32,
        gradient_accumulation_steps: int = 1,
    ) -> Dict[str, Any]:
        """
        执行一个训练步骤（GRPO Loss），使用批处理避免 OOM
        
        Args:
            prompts: 输入提示列表
            completions: 模型生成的回复列表（与 prompts 一一对应）
            rewards: 奖励分数列表（与 prompts/completions 一一对应）
            batch_size: 批处理大小（默认 32，根据显存调整）
            gradient_accumulation_steps: 梯度累积步数（默认 1）
        
        Returns:
            Dict[str, Any]: 包含训练指标和保存的 LoRA 权重路径
        """
        self.model.train()
        
        if len(prompts) != len(completions) or len(prompts) != len(rewards):
            raise ValueError(
                f"prompts, completions 和 rewards 长度必须一致: "
                f"{len(prompts)} vs {len(completions)} vs {len(rewards)}"
            )
        
        # ==================== GRPO Loss 计算 ====================
        # GRPO (Group Relative Policy Optimization) 算法
        
        # Step 1: 按 prompt 分组
        # 将相同 prompt 的样本分组，每组内的样本用于计算相对优势
        prompt_to_indices = {}
        for i, prompt in enumerate(prompts):
            if prompt not in prompt_to_indices:
                prompt_to_indices[prompt] = []
            prompt_to_indices[prompt].append(i)
        
        groups = list(prompt_to_indices.values())
        
        # Step 2: 计算每个组的标准化优势 (Advantage)
        # Advantage = (reward - mean(rewards_in_group)) / (std(rewards_in_group) + eps)
        advantages = torch.zeros(len(prompts), device=self.device)
        
        for group_indices in groups:
            group_rewards = [rewards[i] for i in group_indices]
            group_rewards_tensor = torch.tensor(group_rewards, device=self.device, dtype=torch.float32)
            
            # 计算组内均值和标准差
            mean_reward = group_rewards_tensor.mean()
            std_reward = group_rewards_tensor.std()
            eps = 1e-4  # 防止除零
            
            # 计算标准化优势
            group_advantages = (group_rewards_tensor - mean_reward) / (std_reward + eps)
            
            # 存储优势值
            for idx, adv in zip(group_indices, group_advantages):
                advantages[idx] = adv
        
        # Step 3: 批处理计算 log probabilities
        # 使用批处理避免显存溢出
        
        all_log_probs = []
        valid_indices = []  # 记录有效样本的索引（排除过长的序列）
        
        # 准备数据：先过滤掉无效样本
        valid_data = []
        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            full_text = prompt + completion
            # max_length=1024 降低显存，避免 24GB GPU OOM
            tokenizer_kwargs = {
                "return_tensors": "pt",
                "add_special_tokens": True,
                "truncation": True,
                "max_length": 1024,
            }
            
            prompt_tokens = self.tokenizer(prompt, **tokenizer_kwargs)["input_ids"]
            full_tokens = self.tokenizer(full_text, **tokenizer_kwargs)["input_ids"]
            
            prompt_len = prompt_tokens.size(1)
            seq_len = full_tokens.size(1)
            
            # 检查 completion 是否为空
            if prompt_len >= seq_len:
                continue
            
            valid_data.append({
                "index": i,
                "prompt": prompt,
                "completion": completion,
                "full_text": full_text,
                "prompt_len": prompt_len,
            })
            valid_indices.append(i)
        
        if len(valid_data) == 0:
            # 没有有效样本，返回 dummy loss
            print("[警告] 没有有效样本，使用 dummy loss")
            self.optimizer.zero_grad()
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
        else:
            # 批处理计算 log probabilities
            self.optimizer.zero_grad()
            
            # 将有效数据分批处理
            num_batches = (len(valid_data) + batch_size - 1) // batch_size
            accumulated_loss = 0.0
            
            print(f"[批处理] 总样本数: {len(valid_data)}, 批大小: {batch_size}, 批次数: {num_batches}")
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(valid_data))
                batch_data = valid_data[start_idx:end_idx]
                
                # 准备批处理输入
                batch_texts = [item["full_text"] for item in batch_data]
                batch_prompt_lens = [item["prompt_len"] for item in batch_data]
                
                # Tokenize 批处理（max_length=512 降低显存）
                tokenizer_kwargs = {
                    "return_tensors": "pt",
                    "add_special_tokens": True,
                    "truncation": True,
                    "max_length": 512,
                    "padding": True,  # 批处理需要 padding
                }
                
                batch_tokens = self.tokenizer(
                    batch_texts,
                    **tokenizer_kwargs
                )["input_ids"].to(self.device)
                
                # Forward pass（批处理）
                outputs = self.model(
                    input_ids=batch_tokens,
                    use_cache=False,
                )
                
                logits = outputs.logits  # [batch_size, seq_len, vocab_size]
                
                # 为每个样本计算 log probabilities
                batch_log_probs = []
                batch_advantage_list = []
                
                for i, item in enumerate(batch_data):
                    prompt_len = item["prompt_len"]
                    batch_seq_len = batch_tokens.size(1)  # 批处理后的统一序列长度
                    
                    # 找到实际的序列长度（排除 padding）
                    # 注意：批处理时所有序列都被 padding 到相同长度
                    actual_seq_len = (batch_tokens[i] != self.tokenizer.pad_token_id).sum().item()
                    
                    if prompt_len >= actual_seq_len:
                        continue
                    
                    # 提取 completion 部分的 logits
                    # logits[i] 预测的是 token[i+1]，所以 completion 的 logits 是从 prompt_len-1 到 actual_seq_len-2
                    completion_logits = logits[i, prompt_len-1:actual_seq_len-1, :]  # [completion_len, vocab_size]
                    completion_token_ids = batch_tokens[i, prompt_len:actual_seq_len]  # [completion_len]
                    
                    # 计算 log probabilities
                    log_probs = torch.nn.functional.log_softmax(completion_logits, dim=-1)
                    
                    # 使用 gather 提取对应 token 的 log 概率
                    token_log_probs = torch.gather(
                        log_probs,
                        dim=1,
                        index=completion_token_ids.unsqueeze(1),
                    ).squeeze(1)  # [completion_len]
                    
                    # 计算整个 completion 的平均 log 概率
                    avg_log_prob = token_log_probs.mean()
                    batch_log_probs.append(avg_log_prob)
                    batch_advantage_list.append(advantages[item["index"]])
                
                if len(batch_log_probs) > 0:
                    # 计算批处理损失
                    batch_log_probs_tensor = torch.stack(batch_log_probs)
                    batch_advantages_tensor = torch.stack(batch_advantage_list)
                    
                    # 计算加权 log 概率
                    batch_weighted_log_probs = batch_advantages_tensor * batch_log_probs_tensor
                    batch_loss = -batch_weighted_log_probs.mean()
                    
                    # 梯度累积：除以累积步数
                    batch_loss = batch_loss / gradient_accumulation_steps
                    batch_loss.backward()
                    
                    accumulated_loss += batch_loss.item() * gradient_accumulation_steps
                
                # 清理显存
                del batch_tokens, logits, outputs
                torch.cuda.empty_cache()
            
            # 计算平均损失
            if num_batches > 0:
                loss_value = accumulated_loss / num_batches
            else:
                loss_value = 0.0
            
            # 梯度裁剪：防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新权重
            self.optimizer.step()
            
            # 创建 loss tensor 用于返回
            loss = torch.tensor(loss_value, device=self.device)
        
        # 保存 LoRA 权重
        # 每次训练后保存，以便 InferenceActor 可以加载最新的权重
        step_id = len(os.listdir(self.temp_dir)) if os.path.exists(self.temp_dir) else 0
        lora_save_path = os.path.join(self.temp_dir, f"lora_step_{step_id}")
        self.model.save_pretrained(lora_save_path)
        
        return {
            "loss": loss.item() if isinstance(loss, torch.Tensor) else loss,
            "lora_path": lora_save_path,
            "step": step_id,
        }
    
    def get_latest_lora_path(self) -> Optional[str]:
        """
        获取最新保存的 LoRA 权重路径
        
        Returns:
            Optional[str]: 最新 LoRA 权重路径，如果不存在则返回 None
        """
        if not os.path.exists(self.temp_dir):
            return None
        
        # 查找所有 LoRA 权重目录
        lora_dirs = [
            d for d in os.listdir(self.temp_dir)
            if d.startswith("lora_step_") and os.path.isdir(os.path.join(self.temp_dir, d))
        ]
        
        if not lora_dirs:
            return None
        
        # 按步骤号排序，返回最新的
        lora_dirs.sort(key=lambda x: int(x.split("_")[-1]))
        latest_dir = lora_dirs[-1]
        return os.path.join(self.temp_dir, latest_dir)
