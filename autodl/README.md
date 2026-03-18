# AutoDL 图文相似度分析

## 快速开始

### 1. 上传项目到 AutoDL

将 `autodl` 文件夹上传到 `/root/Claw/image-text-similarity/autodl/`

### 2. 在 JupyterLab 中打开

打开 `run_on_autodl.ipynb`，按顺序运行各个单元格。

### 3. 准备输入数据

编辑 `data/input/sample.json`，格式如下：

```json
[
  {
    "id": "001",
    "text": "你的文本描述",
    "image_path": "图片URL或本地路径"
  }
]
```

### 4. 运行分析

运行 Notebook 中的代码，等待分析完成。

### 5. 查看结果

结果保存在 `data/output/result.json`

## 项目结构

```
autodl/
├── run_on_autodl.ipynb   # Jupyter 运行脚本
├── run_autodl.py         # Python 脚本版本
├── requirements.txt      # 依赖
├── config/
│   └── config.yaml
├── data/
│   ├── input/
│   │   └── sample.json   # 输入示例
│   └── output/          # 输出目录
└── src/                 # 源代码
```

## 模型说明

- **Qwen2.5-VL**: 预装在 `/root/models/Qwen2.5-VL-7B-Instruct/`
- **BGE-M3**: 自动从 HuggingFace 下载
- **HanLP**: 自动下载

## 输出格式

```json
{
  "id": "001",
  "success": true,
  "noun_similarity": 0.85,
  "adjective_similarity": 0.72,
  "details": {
    "text_nouns": ["酒店", "市中心"],
    "text_adjectives": ["豪华", "干净"],
    "image_nouns": ["酒店", "大楼"],
    "image_adjectives": ["豪华", "现代"]
  }
}
```
