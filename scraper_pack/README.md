# ShanghaiTech RAG — Web Crawler

独立的链接跟随爬虫。从首页出发，解析真实的 `<a href>` 链接来发现页面，
而不是猜测 URL。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
# 默认：200 页，深度 2，60 秒超时
python3 crawl.py

# 更激进：500 页，深度 3
python3 crawl.py --max-pages 500 --depth 3

# 只在网络好的环境，超时可以更长
python3 crawl.py --timeout 30
```

## 输出

`crawled_chunks.jsonl` — 每行一个 chunk：
```json
{
  "id": 1,
  "document_id": 1,
  "chunk_index": 0,
  "title": "上海科技大学",
  "url": "https://www.shanghaitech.edu.cn/",
  "text": "...",
  "char_count": 580,
  "category": "university"
}
```

## 爬取策略

1. 从 9 个种子 URL 出发（主站 + 各学院首页）
2. 解析页面中所有 `<a href>` 标签
3. 只跟踪 `*.shanghaitech.edu.cn` 域名
4. 自动发现新的子域名
5. 跳过 PDF/图片/登录页等
6. 用 trafilatura 提取正文
7. 中文分句分块（600 字符 + 100 重叠）

## 搬回主项目后

```bash
# 合并到知识库
cd /path/to/project3
python3 -c "
from data_pipeline.utils import load_jsonl, save_jsonl
from data_pipeline.config import FINAL_CHUNKS

kb = load_jsonl(FINAL_CHUNKS)
crawled = load_jsonl('scraper_pack/crawled_chunks.jsonl')
# 分配新的 document_id 避免冲突
max_id = max((c.get('document_id',0) for c in kb), default=0)
for c in crawled:
    max_id += 1
    c['document_id'] = max_id

merged = kb + crawled
save_jsonl(FINAL_CHUNKS, merged)
print(f'Merged: {len(kb):,} + {len(crawled):,} = {len(merged):,} chunks')
"

# 重建索引
python3 retrieval.py build
```
