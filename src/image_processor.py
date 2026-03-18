"""
图像处理模块
使用Qwen2.5-VL生成图像的关键词项（名词+形容词）
"""

import base64
import json
import requests
from typing import Dict, List, Optional
from PIL import Image
import io
import os


class ImageProcessor:
    """图像处理器 - 提取图像中的名词和形容词"""

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "qwen2.5-vl:7b-instruct",
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None
    ):
        """
        初始化图像处理器

        Args:
            provider: "ollama" 或 "openrouter"
            model: 模型名称
            base_url: API地址
            api_key: API密钥（OpenRouter用）
        """
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

        # 构建prompt，指导模型输出名词和形容词
        self.prompt = """请分析这张图片，提取：
1. 图像中出现的所有实体/对象（名词），如天空、城市、人物、物品等
2. 描述这些实体/场景的氛围和特征的词（形容词），如美丽、拥挤、安静、热闹等

请严格按照以下JSON格式输出，不要有其他内容：
{
    "nouns": ["词1", "词2", ...],
    "adjectives": ["词1", "词2", ...]
}

只输出JSON，不要其他解释。"""

    def load_image(self, image_path: str) -> str:
        """
        加载图像并转换为base64

        Args:
            image_path: 图像文件路径

        Returns:
            base64编码的图像字符串
        """
        # 支持URL和本地路径
        if image_path.startswith('http'):
            # 下载网络图片
            response = requests.get(image_path)
            image = Image.open(io.BytesIO(response.content))
        else:
            # 读取本地图片
            image = Image.open(image_path)

        # 转换为base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return img_str

    def _call_ollama(self, image_path: str) -> Dict:
        """调用本地Ollama API"""
        img_str = self.load_image(image_path)

        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_str}"
                        }
                    }
                ]
            }
        ]

        # 调用API
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False
            }
        )

        if response.status_code != 200:
            raise Exception(f"Ollama API错误: {response.text}")

        result = response.json()
        return result["message"]["content"]

    def _call_openrouter(self, image_path: str) -> Dict:
        """调用OpenRouter API（云端）"""
        img_str = self.load_image(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_str}"
                        }
                    }
                ]
            }
        ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": messages
            }
        )

        if response.status_code != 200:
            raise Exception(f"OpenRouter API错误: {response.text}")

        result = response.json()
        return result["choices"][0]["message"]["content"]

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

        # 调用对应的API
        if self.provider == "ollama":
            content = self._call_ollama(image_path)
        elif self.provider == "openrouter":
            content = self._call_openrouter(image_path)
        else:
            raise ValueError(f"不支持的provider: {self.provider}")

        # 解析JSON响应
        try:
            # 尝试提取JSON
            content = content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            nouns = result.get("nouns", [])
            adjectives = result.get("adjectives", [])

        except json.JSONDecodeError:
            print(f"JSON解析失败，原始响应: {content[:200]}")
            nouns = []
            adjectives = []

        return {
            "nouns": nouns,
            "adjectives": adjectives,
            "noun_string": " ".join(nouns),
            "adjective_string": " ".join(adjectives),
            "raw_response": content
        }


def test():
    """测试函数"""
    # 使用Ollama
    processor = ImageProcessor(
        provider="ollama",
        model="qwen2.5-vl:7b-instruct"
    )

    # 测试图像路径（替换为实际路径）
    test_image = "../page1.png"

    if os.path.exists(test_image):
        result = processor.process(test_image)
        print(f"\n图像: {test_image}")
        print(f"提取的名词: {result['nouns']}")
        print(f"提取的形容词: {result['adjectives']}")
    else:
        print(f"测试图像不存在: {test_image}")


if __name__ == "__main__":
    test()
