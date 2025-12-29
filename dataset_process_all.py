import datasets
import json
import os
import sys

# --- 1. 核心路径配置 ---
# (请确保此脚本、SMolInstruct.py 和 data.zip 在同一目录下)
SMOL_SCRIPT_PATH = "./SMolInstruct.py"
DATA_ZIP_PATH = "./data.zip"
OUTPUT_DIR = "data_test_split"  # 【修改】输出目录改为测试集专用
MAX_SAMPLES = 1000         # 【修改】测试集通常较小，设为 1000 (可自行修改)
# -----------------------

# --- 2. 定义所有任务列表 ---
ALL_TASKS = [
    # 基础化学任务
    'forward_synthesis',
    'retrosynthesis',
    'molecule_captioning',
    'molecule_generation',
    
    # 名称转换任务
    'name_conversion-i2f',
    'name_conversion-i2s',
    'name_conversion-s2f',
    'name_conversion-s2i',
    
    # 性质预测任务
    'property_prediction-esol',
    'property_prediction-lipo',
    'property_prediction-bbbp',
    'property_prediction-clintox',
    'property_prediction-hiv',
    'property_prediction-sider',
]

def process_and_save(dataset, output_filename):
    """
    将加载的 Hugging Face 数据集转换为 Alpaca 格式并保存为 jsonl。
    """
    os.makedirs(os.path.dirname(os.path.join(OUTPUT_DIR, output_filename)), exist_ok=True)
    
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    count = 0
    
    print(f"    -> 正在写入测试集文件: {output_path} ...")
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for item in dataset:
            instruction = item.get("input")
            output = item.get("output")

            if not instruction or not output:
                continue

            # 构建 Alpaca 格式
            alpaca_item = {
                "instruction": instruction, 
                "input": "", 
                "output": output
            }

            outfile.write(json.dumps(alpaca_item, ensure_ascii=False) + '\n')
            count += 1

    print(f"    -> 完成！该任务共保存 {count} 条测试记录。")

def main():
    print("=== 开始批量生成所有任务 (共 14 个) 的【测试集】 ===")
    print(f"注意：样本数上限设置为 {MAX_SAMPLES} 条。")

    # --- 路径检查 ---
    if not os.path.exists(SMOL_SCRIPT_PATH):
        print(f"错误：找不到脚本文件 {SMOL_SCRIPT_PATH}")
        sys.exit(1)
    if not os.path.isfile(DATA_ZIP_PATH):
        print(f"错误：找不到数据文件 {DATA_ZIP_PATH}")
        sys.exit(1)
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"检测到 {len(ALL_TASKS)} 个任务待处理。\n")

    # --- 3. 循环处理每个任务 ---
    for i, task_name in enumerate(ALL_TASKS, 1):
        
        # 生成简化的文件名
        if task_name.startswith("property_prediction-"):
            short_name = task_name.replace("property_prediction-", "prop_")
        elif task_name.startswith("name_conversion-"):
            short_name = task_name.replace("name_conversion-", "name_")
        else:
            short_name = task_name
            
        # 【修改】文件名后缀改为 _test.jsonl
        file_name = f"chem_{short_name}_test.jsonl"
        
        print(f"[{i}/{len(ALL_TASKS)}] --------------------------------")
        print(f"正在处理任务 (测试集): [{task_name}]")
        
        try:
            # 【修改】split="test"
            # 如果报错 "ValueError: Unknown split 'test'"，请尝试改为 "validation"
            current_dataset = datasets.load_dataset(
                SMOL_SCRIPT_PATH,
                data_files=DATA_ZIP_PATH,
                split="test",  
                tasks=[task_name], 
                trust_remote_code=True
            )
            
            total_count = len(current_dataset)
            print(f"    -> 加载原始测试数据成功，样本数: {total_count}")
            
            # --- 降采样逻辑 ---
            if total_count > MAX_SAMPLES:
                print(f"    -> [降采样] 样本数超过 {MAX_SAMPLES}，正在随机抽取...")
                current_dataset = current_dataset.shuffle(seed=42).select(range(MAX_SAMPLES))
                print(f"    -> 降采样完成，当前样本数: {len(current_dataset)}")
            else:
                print(f"    -> [保持] 样本数未超过限制，保留全部。")
            # ------------------

            process_and_save(current_dataset, file_name)
            
        except Exception as e:
            print(f"    [错误] 处理任务 [{task_name}] 时发生错误: {e}")
            print(f"    提示：如果提示 split 错误，请检查原始数据集中是否有 'test' 分组。")
            continue

    print("\n================================================")
    print(f"所有测试集任务处理完毕！文件已保存在 '{OUTPUT_DIR}' 目录下。")

if __name__ == "__main__":
    main()