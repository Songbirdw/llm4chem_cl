import datasets
import json
import os
import sys

# --- 1. 核心路径配置 ---
# (请确保此脚本、SMolInstruct.py 和 data.zip 在同一目录下)
SMOL_SCRIPT_PATH = "./SMolInstruct.py"
DATA_ZIP_PATH = "./data.zip"
OUTPUT_DIR = "data_split"  # 输出目录
# -----------------------

# --- 2. 定义所有任务列表 ---
# 对应 SMolInstruct.py 中的 TASKS 元组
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
    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.join(OUTPUT_DIR, output_filename)), exist_ok=True)
    
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    count = 0
    
    print(f"    -> 正在写入文件: {output_path} ...")
    
    with open(output_path, 'w', encoding='utf-8') as outfile:
        # 遍历数据集
        for item in dataset:
            # SMolInstruct.py 已经将模板填充好放入 "input" 字段
            instruction = item.get("input")
            output = item.get("output")

            if not instruction or not output:
                continue

            # 构建 Alpaca 格式
            # instruction: 包含完整的化学问题和上下文
            # input: 留空
            # output: 答案
            alpaca_item = {
                "instruction": instruction, 
                "input": "", 
                "output": output
            }

            outfile.write(json.dumps(alpaca_item, ensure_ascii=False) + '\n')
            count += 1

    print(f"    -> 完成！该任务共保存 {count} 条记录。")

def main():
    print("=== 开始批量生成所有任务 (共 14 个) 的独立数据集 ===")

    # --- 路径检查 ---
    if not os.path.exists(SMOL_SCRIPT_PATH):
        print(f"错误：找不到脚本文件 {SMOL_SCRIPT_PATH}")
        sys.exit(1)
    if not os.path.isfile(DATA_ZIP_PATH):
        print(f"错误：找不到数据文件 {DATA_ZIP_PATH}")
        sys.exit(1)
        
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"检测到 {len(ALL_TASKS)} 个任务待处理。\n")

    # --- 3. 循环处理每个任务 ---
    for i, task_name in enumerate(ALL_TASKS, 1):
        
        # 生成简化的文件名
        # 去掉前缀，让文件名更简洁，但保留唯一性
        if task_name.startswith("property_prediction-"):
            short_name = task_name.replace("property_prediction-", "prop_")
        elif task_name.startswith("name_conversion-"):
            short_name = task_name.replace("name_conversion-", "name_")
        else:
            short_name = task_name
            
        file_name = f"chem_{short_name}_train.jsonl"
        
        print(f"[{i}/{len(ALL_TASKS)}] --------------------------------")
        print(f"正在处理任务: [{task_name}]")
        
        try:
            # 关键：通过 tasks 参数只加载当前这一个任务
            # trust_remote_code=True 是必须的，因为我们要执行本地的 SMolInstruct.py
            current_dataset = datasets.load_dataset(
                SMOL_SCRIPT_PATH,
                data_files=DATA_ZIP_PATH,
                split="train",  # 只加载训练集
                tasks=[task_name], 
                trust_remote_code=True
            )
            
            print(f"    -> 加载成功，样本数: {len(current_dataset)}")
            
            # 处理并保存
            process_and_save(current_dataset, file_name)
            
        except Exception as e:
            print(f"    [错误] 处理任务 [{task_name}] 时发生错误: {e}")
            # 继续处理下一个任务，不中断整个流程
            continue

    print("\n================================================")
    print(f"所有任务处理完毕！文件已保存在 '{OUTPUT_DIR}' 目录下。")
    print("请记得更新 LLaMA-Factory 的 dataset_info.json 以注册这些新文件。")

if __name__ == "__main__":
    main()