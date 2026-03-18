"""
文本处理模块
使用HanLP进行词法分析，抽取名词和形容词
"""

import hanlp
from typing import List, Dict, Tuple
import os


class TextProcessor:
    """文本处理器 - 抽取名词和形容词"""

    def __init__(self, pretrained: str = "standard"):
        """
        初始化文本处理器

        Args:
            pretrained: HanLP预训练模型名称
        """
        self.pretrained = pretrained
        self.tokenizer = None
        self.pos_tagger = None

    def load(self):
        """加载HanLP模型"""
        print(f"正在加载HanLP模型: {self.pretrained}")
        # 加载中文分词+词性标注模型
        self.tokenizer = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
        self.pos_tagger = hanlp.load(hanlp.pretrained.pos.CTB5_POS_RADICAL_ELECTRA_SMALL)
        print("HanLP模型加载完成")

    def extract_words(self, text: str) -> Tuple[List[str], List[str]]:
        """
        从文本中抽取名词和形容词

        Args:
            text: 输入文本

        Returns:
            (名词列表, 形容词列表)
        """
        if not self.tokenizer or not self.pos_tagger:
            self.load()

        # 分词
        tokens = self.tokenizer(text)

        # 词性标注
        pos_tags = self.pos_tagger(tokens)

        # 抽取名词和形容词
        # HanLP词性标注集: https://www.hanlp.com/doc/hanlp.html
        # NN: 名词, NR: 人名, NS: 地名, NT: 机构名, NZ: 其他专名
        # VA: 形容词, VC: 系动词, VE: 动词, VV: 动词

        nouns = []
        adjectives = []

        for token, pos in zip(tokens, pos_tags):
            # 名词类
            if pos.startswith('N') or pos in ['NN', 'NR', 'NS', 'NT', 'NZ']:
                if len(token) > 1:  # 过滤单字
                    nouns.append(token)
            # 形容词类
            elif pos.startswith('VA') or pos in ['VA', 'JJ', 'VA', 'VAC']:
                if len(token) > 1:
                    adjectives.append(token)

        return nouns, adjectives

    def process(self, text: str) -> Dict[str, any]:
        """
        处理文本，返回结构化结果

        Args:
            text: 输入文本

        Returns:
            {
                "nouns": [...],
                "adjectives": [...],
                "noun_string": "...",  # 空格连接的字符串
                "adjective_string": "..."
            }
        """
        nouns, adjectives = self.extract_words(text)

        return {
            "nouns": nouns,
            "adjectives": adjectives,
            "noun_string": " ".join(nouns),
            "adjective_string": " ".join(adjectives)
        }


def test():
    """测试函数"""
    processor = TextProcessor()
    processor.load()

    # 测试文本
    test_texts = [
        "这家酒店位于繁华的市中心，装修豪华，服务周到",
        "风景优美的古镇，蓝天白云，古色古香的建筑",
        "海鲜新鲜美味，价格实惠，环境优雅"
    ]

    for text in test_texts:
        result = processor.process(text)
        print(f"\n原文: {text}")
        print(f"名词: {result['nouns']}")
        print(f"形容词: {result['adjectives']}")


if __name__ == "__main__":
    test()
