"""
图像处理模块 - AutoDL版本
使用本地 Qwen2.5-VL 模型提取图像中的名词和形容词
"""

import json
import base64
import os
from typing import Dict, Optional
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
import requests


class ImageProcessor:
    """图像处理器 - 使用本地 Qwen2.5-VL 模型"""

    def __init__(
        self,
        model_path: str = "/root/models/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda"
    ):
        """
        初始化图像处理器

        Args:
            model_path: 本地模型路径
            device: 设备 "cuda" 或 "cpu"
        """
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.model = None

        # Prompt
        self.prompt = """请分析这张图片，提取：
1. 图像中出现的所有实体/对象（名词），如天空、城市、人物、物品等
2. 描述这些实体/场景的氛围和特征的词（形容词），如美丽、拥挤、安静、热闹等

请严格按照以下JSON格式输出，不要有其他内容：
{
    "nouns": ["词1", "词2", ...],
    "adjectives": ["词1", "词2", ...]
}

只输出JSON，不要其他解释。"""

    def load_model(self):
        """加载本地 Qwen2.5-VL 模型"""
        if self.model is not None:
            return

        print(f"正在加载 Qwen2.5-VL 模型: {self.model_path}")
        print(f"使用设备: {self.device}")

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )

        self.model = AutoModelForVision2Seq.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else "cpu",
            trust_remote_code=True
        )

        if self.device == "cuda":
            self.model = self.model.to("cuda")

        print("Qwen2.5-VL 模型加载完成")

    def load_image(self, image_path: str) -> Image.Image:
        """
        加载图像

        Args:
            image_path: 图像文件路径或URL

        Returns:
            PIL Image对象
        """
        if image_path.startswith('http'):
            # 下载网络图片
            response = requests.get(image_path)
            image = Image.open(response.content).convert('RGB')
        else:
            # 读取本地图片
            image = Image.open(image_path).convert('RGB')

        return image

    def process(self, image_path: str) -> Dict[str, any]:
        """
        处理图像，提取名词和形容词

        Args:
            image_path: 图像路径（本地路径或URL）

        Returns:
            {
                "nouns": [...],
                "adjectives": [...],
                "noun_string": "...",
                "adjective_string": "..."
            }
        """
        print(f"正在处理图像: {image_path}")

        # 加载模型（懒加载）
        if self.model is None:
            self.load_model()

        # 加载图像
        image = self.load_image(image_path)

        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "image", "image": image}
                ]
            }
        ]

        # 生成文本
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=image,
            return_tensors="pt",
            padding=True
        )

        if self.device == "cuda":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        output_ids = output_ids[len(inputs.get("input_ids", [][0])):]

        response = self.processor.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]

        # 解析JSON响应
        try:
            content = response.strip()

            # 清理可能的markdown格式
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            nouns = result.get("nouns", [])
            adjectives = result.get("adjectives", [])

        except (json.JSONDecodeError, Exception) as e:
            print(f"JSON解析失败: {e}, 原始响应: {response[:200]}")
            nouns = []
            adjectives = []

        return {
            "nouns": nouns,
            "adjectives": adjectives,
            "noun_string": " ".join(nouns),
            "adjective_string": " ".join(adjectives),
            "raw_response": response
        }


def test():
    """测试函数"""
    processor = ImageProcessor()

    # 测试图像路径（替换为实际路径）
    test_image = "page1.png"

    if os.path.exists(test_image):
        result = processor.process(test_image)
        print(f"\n图像: {test_image}")
        print(f"提取的名词: {result['nouns']}")
        print(f"提取的形容词: {result['adjectives']}")
    else:
        print(f"测试图像不存在: {test_image}")


if __name__ == "__main__":
    test()
