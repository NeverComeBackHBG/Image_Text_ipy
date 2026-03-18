"""
向量化模块
使用BGE-M3进行文本向量化
"""

from FlagEmbedding import FlagModel
from typing import List, Dict
import numpy as np


class Vectorizer:
    """文本向量化器 - 使用BGE-M3"""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        """
        初始化向量化器

        Args:
            model_name: BGE-M3模型名称
        """
        self.model_name = model_name
        self.model = None

    def load(self):
        """加载BGE-M3模型"""
        print(f"正在加载BGE-M3模型: {self.model_name}")
        self.model = FlagModel(self.model_name, use_fp16=True)
        print("BGE-M3模型加载完成")

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本

        Args:
            texts: 文本列表

        Returns:
            向量数组 (n, dim)
        """
        if self.model is None:
            self.load()

        embeddings = self.model.encode(texts)
        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """
        编码单个文本

        Args:
            text: 输入文本

        Returns:
            向量 (dim,)
        """
        if self.model is None:
            self.load()

        embedding = self.model.encode([text])[0]
        return embedding

    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的余弦相似度

        Args:
            text1: 文本1
            text2: 文本2

        Returns:
            余弦相似度
        """
        emb1 = self.encode_single(text1)
        emb2 = self.encode_single(text2)

        # 余弦相似度
        cos_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

        return float(cos_sim)


def test():
    """测试函数"""
    vectorizer = Vectorizer()
    vectorizer.load()

    # 测试文本
    texts = [
        "美丽的蓝天白云",
        "天空很蓝",
        "电脑显示器"
    ]

    embeddings = vectorizer.encode(texts)
    print(f"嵌入维度: {embeddings.shape}")

    # 测试相似度
    sim = vectorizer.compute_similarity("美丽的蓝天", "晴朗的天空")
    print(f"'美丽的蓝天' vs '晴朗的天空' 相似度: {sim:.4f}")


if __name__ == "__main__":
    test()
