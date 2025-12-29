import json
import re
import numpy as np
import sys
import os

def extract_number_from_text(text, pattern):
    """
    使用正则表达式从文本中提取第一个匹配的数字。
    返回: float 或 None
    """
    match = pattern.search(text)
    if match:
        try:
            return float(match.group(1).strip())
        except (ValueError, TypeError):
            return None
    return None

def extract_boolean_from_text(text, pattern):
    """
    使用正则表达式从文本中提取第一个匹配的布尔值 (Yes/No)。
    返回: 'yes'/'no' (str) 或 None
    """
    match = pattern.search(text)
    if match:
        result = match.group(1).strip().lower()
        if result in ['yes', 'no']:
            return result
    return None

def evaluate_predictions(filename):
    """
    读取 .jsonl 文件，自动检测任务类型并计算 RMSE 或 Accuracy。
    
    修改: 现在返回 (metric_type, metric_value) 或 (None, None)
    """
    
    # --- 1. 自动检测任务类型和指标 ---
    number_pattern = re.compile(r"<NUMBER>(.*?)<\/NUMBER>", re.IGNORECASE)
    boolean_pattern = re.compile(r"<BOOLEAN>(.*?)<\/BOOLEAN>", re.IGNORECASE)
    
    # 我们使用完整的文件路径来检测任务类型
    filename_lower = filename.lower()
    
    if any(task in filename_lower for task in ['esol', 'lipo']):
        metric_type = 'rmse'
        pattern = number_pattern
        print(f"检测到任务类型: esol/lipo。将计算 RMSE 指标。")
    elif any(task in filename_lower for task in ['bbbp', 'clintox', 'hiv', 'sider']):
        metric_type = 'accuracy'
        pattern = boolean_pattern
        print(f"检测到任务类型: bbbp/clintox/hiv/sider。将计算 Accuracy 指标。")
    else:
        print(f"错误: 无法从文件名 '{filename}' 中确定任务类型。")
        print("请确保文件名/路径包含 'esol', 'lipo', 'bbbp', 'clintox', 'hiv', 'sider' 之一。")
        return None, None # 修改点

    # --- 2. 初始化变量 ---
    predictions_rmse = []
    labels_rmse = []
    total_correct = 0
    skipped_lines = 0
    processed_lines = 0
    
    print(f"正在读取文件: {filename} ...")

    # --- 3. 逐行读取和解析文件 ---
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line)
                    pred_text = data.get('predict')
                    label_text = data.get('label')
                    
                    if label_text is None:
                        print(f"警告: 第 {line_num} 行缺少 'label' 字段，已跳过。")
                        skipped_lines += 1
                        continue
                    
                    # --- 4. 根据指标类型处理数据 ---
                    
                    if metric_type == 'rmse':
                        label_value = extract_number_from_text(label_text, pattern)
                        if label_value is None:
                            print(f"警告: 第 {line_num} 行无法提取 'label' 的数字，已跳过。")
                            print(f"   Label: {label_text}")
                            skipped_lines += 1
                            continue

                        pred_value = None
                        if pred_text is not None:
                            pred_value = extract_number_from_text(pred_text, pattern)
                        
                        if pred_value is None:
                            pred_value = 0.0 # 无法解析的预测值设为 0
                            if pred_text is None or pred_text == "":
                                print(f"信息: 第 {line_num} 行 'predict' 字段为空，已设为 0。")
                            else:
                                print(f"警告: 第 {line_num} 行无法提取 'predict' 的数字，已设为 0。")
                                print(f"   Predict: {pred_text}")
                        
                        predictions_rmse.append(pred_value)
                        labels_rmse.append(label_value)
                        processed_lines += 1
                        
                    elif metric_type == 'accuracy':
                        label_value = extract_boolean_from_text(label_text, pattern)
                        if label_value is None:
                            print(f"警告: 第 {line_num} 行无法提取 'label' 的布尔值，已跳过。")
                            print(f"   Label: {label_text}")
                            skipped_lines += 1
                            continue
                        
                        pred_value = None
                        if pred_text is not None:
                            pred_value = extract_boolean_from_text(pred_text, pattern)
                        
                        if pred_value is not None and pred_value == label_value:
                            total_correct += 1
                        else:
                            if pred_value is None and pred_text is not None and pred_text != "":
                                print(f"信息: 第 {line_num} 行 'predict' 无法解析为 Yes/No，判为错误。")
                                print(f"   Predict: {pred_text}")
                        
                        processed_lines += 1

                except json.JSONDecodeError:
                    print(f"警告: 第 {line_num} 行 JSON 格式错误，已跳过。")
                    skipped_lines += 1

    except FileNotFoundError:
        print(f"错误: 找不到文件 '{filename}'。请确保文件在正确的路径下。")
        return None, None # 修改点
    except Exception as e:
        print(f"发生意外错误: {e}")
        return None, None # 修改点

    # --- 5. 计算并打印最终结果 ---
    if processed_lines == 0:
        print("错误: 未找到任何有效的数据对，无法计算指标。")
        return None, None # 修改点
        
    print("\n--- 计算完成 ---")
    print(f"成功处理的数据行数: {processed_lines}")
    print(f"跳过的数据行数: {skipped_lines}")
    print("-------------------")
    
    if metric_type == 'rmse':
        try:
            predictions_np = np.array(predictions_rmse)
            labels_np = np.array(labels_rmse)
            
            squared_errors = (predictions_np - labels_np) ** 2
            mean_squared_error = np.mean(squared_errors)
            rmse = np.sqrt(mean_squared_error)
            
            print(f"RMSE: {rmse:.4f}")
            return metric_type, rmse # 修改点: 返回结果
        except Exception as e:
            print(f"计算 RMSE 时发生错误: {e}")
            return None, None # 修改点
            
    elif metric_type == 'accuracy':
        try:
            accuracy = (total_correct / processed_lines) * 100
            print(f"Accuracy: {accuracy:.2f}% ({total_correct} / {processed_lines})")
            return metric_type, accuracy # 修改点: 返回结果
        except Exception as e:
            print(f"计算 Accuracy 时发生错误: {e}")
            return None, None # 修改点

# ===================================================================
# ===== 主程序：自动扫描、评估并保存所有结果 =====
# ===================================================================
if __name__ == "__main__":
    
    # 1. 定义根目录和输出文件
    ROOT_DIR = "output/eval"
    OUTPUT_FILE = "all_evaluation_results.jsonl"
    
    all_results = []
    
    print(f"===== 开始批量评估 =====")
    print(f"扫描根目录: {ROOT_DIR}")
    print(f"结果将保存到: {OUTPUT_FILE}")
    
    # 2. 自动遍历所有子文件夹
    # os.walk 会递归地遍历所有目录
    for dirpath, _, filenames in os.walk(ROOT_DIR):
        
        # 3. 检查目标文件是否存在
        if "generated_predictions.jsonl" in filenames:
            
            target_file = os.path.join(dirpath, "generated_predictions.jsonl")
            
            # 自动获取父文件夹的名字，例如 "qwen0.6b_aft_full_bbbp"
            experiment_name = os.path.basename(dirpath)
            
            print(f"\n--- 正在评估: {experiment_name} ---")
            print(f"   (文件: {target_file})")
            
            # 4. 调用评估函数并获取返回结果
            metric_type, value = evaluate_predictions(filename=target_file)
            
            # 5. 收集有效的结果
            if metric_type and value is not None:
                result_data = {
                    "experiment_name": experiment_name,
                    "metric_type": metric_type,
                    "value": value,
                    "source_file": target_file # 记录源文件路径以便追溯
                }
                all_results.append(result_data)
            else:
                print(f"警告: 未能成功计算 {experiment_name} 的指标。")

    print(f"\n===== 批量评估完成 =====")

    # 6. 检查是否收集到了结果
    if not all_results:
        print("未收集到任何评估结果。请检查 'output/eval' 目录结构。")
        sys.exit(0)
        
    # 7. 将所有结果写入到一个 .jsonl 文件中
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            for item in all_results:
                f.write(json.dumps(item) + '\n')
        
        print(f"\n✅ 成功! {len(all_results)} 个评估结果已全部保存到 {OUTPUT_FILE}")
    
    except Exception as e:
        print(f"\n❌ 错误: 无法将结果写入到 {OUTPUT_FILE}。 {e}")

    # 8. (可选) 在终端打印最终的概览
    print("\n--- 最终结果概览 ---")
    for item in sorted(all_results, key=lambda x: x['experiment_name']):
        # 格式化输出，使数字对齐
        metric_str = f"{item['metric_type']}:"
        value_str = f"{item['value']:.4f}" if item['metric_type'] == 'rmse' else f"{item['value']:.2f}%"
        print(f"{item['experiment_name']:<40} | {metric_str:<10} {value_str}")