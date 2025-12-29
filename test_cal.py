import json
import re
import numpy as np
import sys
import os
import difflib

# --- 正则表达式预编译 ---
NUMBER_PATTERN = re.compile(r"<NUMBER>(.*?)<\/NUMBER>", re.IGNORECASE)
BOOLEAN_PATTERN = re.compile(r"<BOOLEAN>(.*?)<\/BOOLEAN>", re.IGNORECASE)
MOLFORMULA_PATTERN = re.compile(r"<MOLFORMULA>(.*?)<\/MOLFORMULA>", re.IGNORECASE)
SMILES_PATTERN = re.compile(r"<SMILES>(.*?)<\/SMILES>", re.IGNORECASE)
IUPAC_PATTERN = re.compile(r"<IUPAC>(.*?)<\/IUPAC>", re.IGNORECASE)

def extract_number_from_text(text, pattern):
    match = pattern.search(text)
    if match:
        try:
            return float(match.group(1).strip())
        except (ValueError, TypeError):
            return None
    return None

def extract_boolean_from_text(text, pattern):
    match = pattern.search(text)
    if match:
        result = match.group(1).strip().lower()
        if result in ['yes', 'no']:
            return result
    return None

def extract_content_with_fallback(text, pattern):
    """
    [关键修改] 尝试从 Tag 中提取。
    如果提取不到（返回None），则直接返回原始文本（去掉首尾空格），
    确保即使模型没输出标签，也能参与字符比对。
    """
    if text is None:
        return ""
    
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    else:
        # 兜底：如果没有找到标签，直接返回原始文本
        return text.strip()

def calculate_similarity(s1, s2):
    """
    计算两个字符串的字符级相似度 (0.0 - 1.0)
    使用 SequenceMatcher，它类似于编辑距离。
    """
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    
    return difflib.SequenceMatcher(None, s1, s2).ratio()

def get_task_config(filename):
    filename_lower = filename.lower()
    task_id_match = re.search(r'chem_sub_(\d+)', filename_lower)
    
    if task_id_match:
        task_id = int(task_id_match.group(1))
        
        # === [修改点] Task 4, 5, 6, 7, 14 改为 'similarity' 指标 ===
        if task_id in [4, 6]:
            print(f"检测到 Task {task_id}: 计算 <MOLFORMULA> 字符相似度")
            return 'similarity', MOLFORMULA_PATTERN
        elif task_id == 5:
            print(f"检测到 Task {task_id}: 计算 <SMILES> 字符相似度")
            return 'similarity', SMILES_PATTERN
        elif task_id == 7:
            print(f"检测到 Task {task_id}: 计算 <IUPAC> 字符相似度")
            return 'similarity', IUPAC_PATTERN
        
        # [新增] Task 14: Retrosynthesis 通常也是 SMILES，计算相似度
        elif task_id == 14:
            print(f"检测到 Task {task_id}: 计算 <SMILES> 字符相似度")
            return 'similarity', SMILES_PATTERN
            
        # Accuracy 任务
        elif task_id in [8, 9, 11, 13]:
            print(f"检测到 Task {task_id}: 计算 Accuracy")
            return 'accuracy', BOOLEAN_PATTERN

        # RMSE 任务
        elif task_id in [10, 12]:
            print(f"检测到 Task {task_id}: 计算 RMSE")
            return 'rmse', NUMBER_PATTERN
            
    # 兼容旧命名
    if any(task in filename_lower for task in ['esol', 'lipo']):
        return 'rmse', NUMBER_PATTERN
    elif any(task in filename_lower for task in ['bbbp', 'clintox', 'hiv', 'sider']):
        return 'accuracy', BOOLEAN_PATTERN
    
    return None, None

def evaluate_predictions(filename):
    metric_type, pattern = get_task_config(filename)
    
    if metric_type is None:
        print(f"错误: 无法识别任务类型: {filename}")
        return None, None

    # 数据容器
    values_list = []      # 存储单条数据的分数
    skipped_lines = 0
    processed_lines = 0
    
    print(f"正在读取文件: {filename} ...")

    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    pred_text = data.get('predict')
                    label_text = data.get('label')
                    
                    if label_text is None:
                        skipped_lines += 1
                        continue
                    
                    # === 1. 相似度计算 (Task 4, 5, 6, 7, 14) ===
                    if metric_type == 'similarity':
                        # 使用带兜底的提取函数
                        label_content = extract_content_with_fallback(label_text, pattern)
                        pred_content = extract_content_with_fallback(pred_text, pattern)
                        
                        # 计算单条数据的相似度百分比
                        sim_score = calculate_similarity(label_content, pred_content)
                        values_list.append(sim_score)
                        processed_lines += 1

                    # === 2. RMSE 计算 (Task 10, 12) ===
                    elif metric_type == 'rmse':
                        label_val = extract_number_from_text(label_text, pattern)
                        if label_val is None:
                            skipped_lines += 1
                            continue
                        pred_val = extract_number_from_text(pred_text, pattern) if pred_text else 0.0
                        if pred_val is None: pred_val = 0.0
                        
                        values_list.append((pred_val, label_val))
                        processed_lines += 1

                    # === 3. Accuracy 计算 (Task 8, 9, 11, 13) ===
                    elif metric_type == 'accuracy':
                        label_val = extract_boolean_from_text(label_text, pattern)
                        if label_val is None:
                            skipped_lines += 1
                            continue
                        pred_val = extract_boolean_from_text(pred_text, pattern) if pred_text else None
                        
                        values_list.append(1 if pred_val == label_val else 0)
                        processed_lines += 1

                except json.JSONDecodeError:
                    skipped_lines += 1

    except FileNotFoundError:
        print(f"错误: 找不到文件 {filename}")
        return None, None

    # --- 结果汇总 ---
    if processed_lines == 0:
        print("错误: 有效数据行数为 0。")
        return None, None
        
    print(f"处理完成。有效行: {processed_lines}, 跳过行: {skipped_lines}")
    
    final_score = 0.0
    
    if metric_type == 'similarity':
        final_score = (sum(values_list) / len(values_list)) * 100
        print(f"Avg Similarity: {final_score:.2f}%")
        return 'similarity', final_score

    elif metric_type == 'accuracy':
        final_score = (sum(values_list) / len(values_list)) * 100
        print(f"Accuracy: {final_score:.2f}%")
        return 'accuracy', final_score

    elif metric_type == 'rmse':
        preds = np.array([v[0] for v in values_list])
        labels = np.array([v[1] for v in values_list])
        final_score = np.sqrt(np.mean((preds - labels) ** 2))
        print(f"RMSE: {final_score:.4f}")
        return 'rmse', final_score

    return None, None

# ===================================================================
# 主程序
# ===================================================================
if __name__ == "__main__":
    
    ROOT_DIR = "llm4chem_test/qwen3_0.6b_final_check"
    OUTPUT_FILE = "qwen3_0.6b_final_metrics_similarity.jsonl"
    
    all_results = []
    print(f"===== 开始批量评估 (含 Task 14 Similarity) =====")
    
    if not os.path.exists(ROOT_DIR):
        print(f"错误: 目录 {ROOT_DIR} 不存在！")
        sys.exit(1)

    for dirpath, _, filenames in os.walk(ROOT_DIR):
        if "generated_predictions.jsonl" in filenames:
            target_file = os.path.join(dirpath, "generated_predictions.jsonl")
            folder_name = os.path.basename(dirpath)
            
            print(f"\n--- 评估: {folder_name} ---")
            metric_type, value = evaluate_predictions(target_file)
            
            if metric_type and value is not None:
                all_results.append({
                    "task": folder_name,
                    "metric": metric_type,
                    "score": value,
                    "path": target_file
                })

    if all_results:
        def sort_key(x):
            nums = re.findall(r'\d+', x['task'])
            return int(nums[0]) if nums else 0
        all_results.sort(key=sort_key)

        print(f"\n===== 最终结果概览 =====")
        print(f"{'Task':<25} | {'Metric':<12} | {'Score'}")
        print("-" * 55)
        
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            for res in all_results:
                f.write(json.dumps(res) + '\n')
                if res['metric'] == 'rmse':
                    score_str = f"{res['score']:.4f}"
                else:
                    score_str = f"{res['score']:.2f}%"
                
                print(f"{res['task']:<25} | {res['metric']:<12} | {score_str}")
        
        print(f"\n结果已保存至: {OUTPUT_FILE}")
    else:
        print("未生成任何结果。")