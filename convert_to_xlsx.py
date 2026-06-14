import os
import json
import pandas as pd

# 配置目录
base_dir = "results"
out_base_dir = os.path.join(base_dir, "xlsx")

# 遍历 results 目录下的所有文件
for root, dirs, files in os.walk(base_dir):
    
    # ⚠️ 跳过我们用来保存结果的 xlsx 文件夹，防止无限嵌套读取
    if "xlsx" in root:
        continue
        
    for file in files:
        # 只处理已经评测过的 jsonl 文件
        if file.endswith("_judged.jsonl"):
            file_path = os.path.join(root, file)
            records = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    
                    # ⚠️ 忽略最后一行总计数据（没有 query 字段的行）
                    if "query" not in data:
                        continue
                        
                    # 1. 提取基础问题和标准答案
                    query = data.get("query", "")
                    gt_answer = data.get("gt_answer", "")
                    
                    # 2. 确定“优化前”和“优化后”的键名
                    before_prefix = "no_rag" 
                    
                    # 自动判断当前文件是哪种“优化后”
                    if "answer_agent" in data:
                        after_prefix = "agent"
                    elif "answer_rag_rerank" in data:
                        after_prefix = "rag_rerank"
                    else:
                        after_prefix = "rag"
                        
                    # 拼接 JSON 里对应的 key
                    ans_before_key = f"answer_{before_prefix}"
                    corr_before_key = f"correct_{before_prefix}"
                    
                    ans_after_key = f"answer_{after_prefix}"
                    corr_after_key = f"correct_{after_prefix}"
                    
                    # 获取回答文本
                    sys_resp_before_opt = data.get(ans_before_key, "")
                    sys_resp_after_opt = data.get(ans_after_key, "")
                    
                    # 获取正确率标识
                    try:
                        is_correct_before_opt = int(data.get(corr_before_key, 0)) if data.get(corr_before_key) else 0
                        is_correct_after_opt = int(data.get(corr_after_key, 0)) if data.get(corr_after_key) else 0
                    except ValueError:
                        is_correct_before_opt = 0
                        is_correct_after_opt = 0
                    
                    # 保存到本文件的记录列表中
                    records.append({
                        "query": query,
                        "gt_answer": gt_answer,
                        "sys_resp_before_opt": sys_resp_before_opt,
                        "sys_resp_after_opt": sys_resp_after_opt,
                        "is_correct_before_opt": is_correct_before_opt,
                        "is_correct_after_opt": is_correct_after_opt
                    })
            
            # 3. 将提取好的数据保存为 Excel
            if records:
                df = pd.DataFrame(records)
                
                # 获取当前模型文件夹的名称 (如 qwen2.5-7b 或 qwen3-8b)
                model_name = os.path.basename(root)
                
                # ✨ 核心更改：为该模型创建专属的输出文件夹
                model_out_dir = os.path.join(out_base_dir, model_name)
                os.makedirs(model_out_dir, exist_ok=True)
                
                # 构造 Excel 文件名（直接替换后缀即可，因为已经分文件夹了）
                excel_filename = file.replace('.jsonl', '.xlsx')
                excel_path = os.path.join(model_out_dir, excel_filename)
                
                df.to_excel(excel_path, index=False)
                
                # 打印出相对路径以便你检查
                relative_path = os.path.join("xlsx", model_name, excel_filename)
                print(f"✅ 成功提取并保存: {relative_path}")

print(f"\n🎉 所有文件处理完成！请查看 {os.path.abspath(out_base_dir)} 文件夹。")