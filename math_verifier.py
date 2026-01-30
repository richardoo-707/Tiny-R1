"""
MathVerifier - 数学题答案验证器

该模块用于验证模型生成的数学题答案是否正确。
支持多种答案格式的提取和验证。
"""

import re
from typing import Union, Tuple


class MathVerifier:
    """
    数学题答案验证器
    
    功能：
    1. 从模型输出中提取答案（支持多种格式）
    2. 与标准答案比较，返回奖励分数
    3. 支持格式奖励（即使答案错误，格式正确也给部分分数）
    """
    
    def __init__(self, format_reward: float = 0.1):
        """
        初始化验证器
        
        Args:
            format_reward: 格式正确但答案错误时的奖励分数（默认 0.1）
        """
        self.format_reward = format_reward
    
    def extract_answer(self, text: str) -> Tuple[Union[float, int, None], bool]:
        """
        从文本中提取答案
        
        支持的格式：
        1. <answer>...</answer> 标签内的内容
        2. "The answer is ..." 后的数字
        3. "Answer: ..." 后的数字
        4. 直接的数字（作为备选）
        
        Args:
            text: 模型生成的文本
        
        Returns:
            Tuple[答案值, 是否成功提取]:
                - 如果成功提取到数字，返回 (答案值, True)
                - 如果提取失败，返回 (None, False)
        """
        # 方法 1: 提取 <answer>...</answer> 标签内的内容
        answer_tag_pattern = r'<answer>(.*?)</answer>'
        match = re.search(answer_tag_pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            answer_text = match.group(1).strip()
            # 尝试从提取的文本中解析数字
            number = self._parse_number(answer_text)
            if number is not None:
                return number, True
        
        # 方法 2: 提取 "The answer is ..." 后的内容
        answer_is_pattern = r'(?:the\s+)?answer\s+is\s*[:=]?\s*([\d.+\-*/\s()]+)'
        match = re.search(answer_is_pattern, text, re.IGNORECASE)
        if match:
            answer_text = match.group(1).strip()
            number = self._parse_number(answer_text)
            if number is not None:
                return number, True
        
        # 方法 3: 提取 "Answer: ..." 后的内容
        answer_colon_pattern = r'answer\s*[:=]\s*([\d.+\-*/\s()]+)'
        match = re.search(answer_colon_pattern, text, re.IGNORECASE)
        if match:
            answer_text = match.group(1).strip()
            number = self._parse_number(answer_text)
            if number is not None:
                return number, True
        
        # 方法 4: 尝试直接提取数字（作为最后手段）
        # 查找文本末尾的数字
        number_pattern = r'(\d+(?:\.\d+)?)'
        matches = re.findall(number_pattern, text)
        if matches:
            # 取最后一个数字（通常是答案）
            last_number = matches[-1]
            number = self._parse_number(last_number)
            if number is not None:
                return number, True
        
        return None, False
    
    def _parse_number(self, text: str) -> Union[float, int, None]:
        """
        解析文本中的数字
        
        支持：
        - 整数：如 "2", "42"
        - 浮点数：如 "3.14", "2.5"
        - 简单表达式：如 "2+2" (会计算结果)
        
        Args:
            text: 包含数字的文本
        
        Returns:
            解析出的数字，如果失败返回 None
        """
        # 清理文本（移除多余空格）
        text = text.strip()
        
        # 尝试直接解析为数字
        try:
            # 先尝试整数
            if '.' not in text:
                return int(text)
            else:
                return float(text)
        except ValueError:
            pass
        
        # 尝试解析简单数学表达式（仅支持基本运算）
        # 注意：为了安全，只支持简单的数字表达式
        try:
            # 移除所有空格
            text_no_spaces = text.replace(' ', '')
            # 检查是否只包含数字和基本运算符
            if re.match(r'^[\d+\-*/().]+$', text_no_spaces):
                # 使用 eval 计算表达式（仅限数字和运算符）
                result = eval(text_no_spaces)
                if isinstance(result, (int, float)):
                    return result
        except:
            pass
        
        return None
    
    def verify(
        self,
        completion: str,
        ground_truth: Union[str, int, float],
    ) -> float:
        """
        验证模型生成的答案是否正确
        
        Args:
            completion: 模型生成的完整文本
            ground_truth: 标准答案（可以是字符串、整数或浮点数）
        
        Returns:
            float: 奖励分数
                - 1.0: 答案完全正确
                - 0.1: 格式正确但答案错误（如果启用 format_reward）
                - 0.0: 格式错误或无法提取答案
        """
        # 将 ground_truth 转换为数字
        if isinstance(ground_truth, str):
            gt_number = self._parse_number(ground_truth)
            if gt_number is None:
                # 如果无法解析标准答案，返回 0
                return 0.0
        else:
            gt_number = float(ground_truth)
        
        # 提取模型生成的答案
        extracted_answer, success = self.extract_answer(completion)
        
        if not success:
            # 无法提取答案，返回 0
            return 0.0
        
        # 比较答案（允许小的浮点数误差）
        if isinstance(extracted_answer, (int, float)) and isinstance(gt_number, (int, float)):
            # 使用小的误差容忍度比较浮点数
            if abs(extracted_answer - gt_number) < 1e-6:
                return 1.0
            else:
                # 答案错误，但格式正确，给格式奖励
                return self.format_reward
        
        return 0.0
    
    def batch_verify(
        self,
        completions: list[str],
        ground_truths: list[Union[str, int, float]],
    ) -> list[float]:
        """
        批量验证答案
        
        Args:
            completions: 模型生成的文本列表
            ground_truths: 标准答案列表
        
        Returns:
            list[float]: 奖励分数列表
        """
        if len(completions) != len(ground_truths):
            raise ValueError(
                f"completions 和 ground_truths 长度不匹配: "
                f"{len(completions)} vs {len(ground_truths)}"
            )
        
        rewards = []
        for completion, ground_truth in zip(completions, ground_truths):
            reward = self.verify(completion, ground_truth)
            rewards.append(reward)
        
        return rewards
