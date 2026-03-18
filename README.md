# 图文相似度分析项目

## 项目简介

本项目用于分析图文内容的相似度，输出两个核心变量：
- **名词相似度**：文本与图像中名词的语义相似度
- **形容词相似度**：文本与图像中形容词的语义相似度

## 技术架构

```
输入 ──> 文本处理 ──> HanLP抽取名词/形容词
       │
       ──> 图像处理 ──> Qwen2.5-VL生成词项
       │
       ──> 向量化 ──> BGE-M3编码
       │
       ──> 相似度计算 ──> 余弦相似度
       │
输出 ──> 名词相似度 + 形容词相似度
```

## 目录结构

```
image-text-similarity/
├── config/
│   └── config.yaml          # 配置文件
├── src/
│   ├── __init__.py
│   ├── text_processor.py    # 文本处理模块
│   ├── image_processor.py   # 图像处理模块
│   ├── vectorizer.py        # 向量化模块
│   ├── similarity.py         # 相似度计算
│   └── pipeline.py          # 主处理流程
├── data/
│   ├── input/               # 输入数据
│   └── output/              # 输出结果
├── main.py                  # 主程序入口
├── requirements.txt         # 依赖清单
└── README.md                # 使用说明
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置

编辑 `config/config.yaml`，设置模型路径和API配置。

### 3. 运行

```bash
python main.py --input data/input/sample.json --output data/output/result.json
```

## 模块说明

- **text_processor.py**: 使用HanLP进行词法分析，抽取名词和形容词
- **image_processor.py**: 使用Qwen2.5-VL生成图像的关键词项
- **vectorizer.py**: 使用BGE-M3进行文本向量化
- **similarity.py**: 计算余弦相似度
- **pipeline.py**: 整合各模块的处理流程

## 部署到云端

详见 [DEPLOY.md](DEPLOY.md)
