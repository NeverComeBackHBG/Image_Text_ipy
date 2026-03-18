"""
AutoDL 图文相似度分析 - 完整运行脚本
直接复制到 AutoDL JupyterLab 中运行
"""

import os
import sys
import json
import time
import hanlp
import numpy as np
from FlagEmbedding import FlagModel
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
import requests
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置区域 ====================
# 请根据实际情况修改以下配置

# 模型路径 (AutoDL 镜像预装)
MODEL_PATH = "/root/models/Qwen2.5-VL-7B-Instruct"  # Qwen2.5-VL 模型路径
BGE_MODEL = "BAAI/bge-m3"  # BGE-M3 模型

# 输入输出
INPUT_FILE = "data/input/sample.json"  # 输入数据文件
OUTPUT_FILE = "data/output/result.json"  # 输出结果文件

# ==================== 文本处理模块 ====================

class TextProcessor:
    """文本处理器 - 使用 HanLP 抽取名词和形容词"""

    def __init__(self):
        self.tokenizer = None
        self.pos_tagger = None

    def load(self):
        """加载 HanLP 模型"""
        print("正在加载 HanLP 模型...")
        self.tokenizer = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
        self.pos_tagger = hanlp.load(hanlp.pretrained.pos.CTB5_POS_RADICAL_ELECTRA_SMALL)
        print("HanLP 模型加载完成")

    def process(self, text: str) -> dict:
        """处理文本，提取名词和形容词"""
        if not self.tokenizer:
            self.load()

        # 分词
        tokens = self.tokenizer(text)
        # 词性标注
        pos_tags = self.pos_tagger(tokens)

        nouns = []
        adjectives = []

        for token, pos in zip(tokens, pos_tags):
            # 名词类
            if pos.startswith('N') or pos in ['NN', 'NR', 'NS', 'NT', 'NZ']:
                if len(token) > 1:
                    nouns.append(token)
            # 形容词类
            elif pos.startswith('VA') or pos in ['VA', 'JJ', 'VAC']:
                if len(token) > 1:
                    adjectives.append(token)

        return {
            "nouns": nouns,
            "adjectives": adjectives,
            "noun_string": " ".join(nouns),
            "adjective_string": " ".join(adjectives)
        }


# ==================== 图像处理模块 ====================

class ImageProcessor:
    """图像处理器 - 使用本地 Qwen2.5-VL 模型"""

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.model = None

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
        """加载模型"""
        if self.model is not None:
            return

        print(f"正在加载 Qwen2.5-VL 模型: {self.model_path}")
        print(f"使用设备: {self.device}")

        self.processor = AutoProcessor.from_pretrained(
            self.model_path, trust_remote_code=True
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
        """加载图像"""
        if image_path.startswith('http'):
            response = requests.get(image_path)
            image = Image.open(response.content).convert('RGB')
        else:
            image = Image.open(image_path).convert('RGB')
        return image

    def process(self, image_path: str) -> dict:
        """处理图像，提取名词和形容词"""
        print(f"正在处理图像: {image_path}")

        if self.model is None:
            self.load_model()

        image = self.load_image(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "image", "image": image}
                ]
            }
        ]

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
            )

        output_ids = output_ids[len(inputs.get("input_ids", [][0])):]

        response = self.processor.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]

        # 解析JSON
        try:
            content = response.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())
            nouns = result.get("nouns", [])
            adjectives = result.get("adjectives", [])
        except:
            nouns = []
            adjectives = []

        return {
            "nouns": nouns,
            "adjectives": adjectives,
            "noun_string": " ".join(nouns),
            "adjective_string": " ".join(adjectives),
            "raw_response": response
        }


# ==================== 向量化和相似度模块 ====================

class Vectorizer:
    """向量化器 - 使用 BGE-M3"""

    def __init__(self, model_name: str = BGE_MODEL):
        self.model_name = model_name
        self.model = None

    def load(self):
        """加载 BGE-M3 模型"""
        print(f"正在加载 BGE-M3 模型: {self.model_name}")
        self.model = FlagModel(self.model_name, use_fp16=True)
        print("BGE-M3 模型加载完成")

    def encode(self, text: str) -> np.ndarray:
        """编码单个文本"""
        if self.model is None:
            self.load()
        return self.model.encode([text])[0]

    def compute_similarity(self, text1: str, text2: str) -> float:
        """计算余弦相似度"""
        emb1 = self.encode(text1)
        emb2 = self.encode(text2)
        cos_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(cos_sim)


def compute_similarities(text_nouns: str, text_adjectives: str,
                          image_nouns: str, image_adjectives: str,
                          vectorizer: Vectorizer) -> dict:
    """计算相似度"""
    noun_sim = 0.0
    adj_sim = 0.0

    if text_nouns.strip() and image_nouns.strip():
        noun_sim = vectorizer.compute_similarity(text_nouns, image_nouns)

    if text_adjectives.strip() and image_adjectives.strip():
        adj_sim = vectorizer.compute_similarity(text_adjectives, image_adjectives)

    return {
        "noun_similarity": round(noun_sim, 4),
        "adjective_similarity": round(adj_sim, 4),
        "average_similarity": round((noun_sim + adj_sim) / 2, 4) if (noun_sim + adj_sim) > 0 else 0
    }


# ==================== 主程序 ====================

def main():
    print("=" * 60)
    print("图文相似度分析 - AutoDL 运行脚本")
    print("=" * 60)

    # 检查输入文件
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 输入文件不存在: {INPUT_FILE}")
        print("请创建 JSON 文件，格式如下:")
        print("""
[
  {
    "id": "001",
    "text": "文本描述",
    "image_path": "图片路径或URL"
  }
]
        """)
        return

    # 加载数据
    print(f"\n加载数据: {INPUT_FILE}")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"共 {len(data)} 条数据")

    # 初始化模块
    print("\n初始化模型...")
    text_processor = TextProcessor()
    image_processor = ImageProcessor(MODEL_PATH)
    vectorizer = Vectorizer(BGE_MODEL)

    # 预加载模型（避免重复加载）
    text_processor.load()
    image_processor.load_model()
    vectorizer.load()

    # 处理数据
    print("\n开始处理...")
    results = []

    for i, item in enumerate(data):
        print(f"\n[{i+1}/{len(data)}] 处理中...")

        start_time = time.time()

        try:
            # 文本处理
            text_result = text_processor.process(item['text'])

            # 图像处理
            image_result = image_processor.process(item['image_path'])

            # 相似度计算
            similarity = compute_similarities(
                text_result['noun_string'],
                text_result['adjective_string'],
                image_result['noun_string'],
                image_result['adjective_string'],
                vectorizer
            )

            result = {
                "id": item.get('id', str(i+1)),
                "text": item['text'],
                "image_path": item['image_path'],
                "success": True,
                "noun_similarity": similarity['noun_similarity'],
                "adjective_similarity": similarity['adjective_similarity'],
                "average_similarity": similarity['average_similarity'],
                "details": {
                    "text_nouns": text_result['nouns'],
                    "text_adjectives": text_result['adjectives'],
                    "image_nouns": image_result['nouns'],
                    "image_adjectives": image_result['adjectives']
                },
                "processing_time": round(time.time() - start_time, 2)
            }

            print(f"  ✓ 名词相似度: {result['noun_similarity']:.4f}")
            print(f"  ✓ 形容词相似度: {result['adjective_similarity']:.4f}")

        except Exception as e:
            result = {
                "id": item.get('id', str(i+1)),
                "success": False,
                "error": str(e),
                "processing_time": round(time.time() - start_time, 2)
            }
            print(f"  ✗ 错误: {str(e)}")

        results.append(result)

    # 保存结果
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"处理完成! 结果已保存至: {OUTPUT_FILE}")

    # 统计
    success = sum(1 for r in results if r.get('success'))
    print(f"成功: {success}/{len(results)}")


if __name__ == "__main__":
    main()
