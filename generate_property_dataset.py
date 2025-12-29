import datasets
import json
import os
import sys

# 假设 SMolInstruct.py 和 data.zip 在同一目录下
SMOL_SCRIPT_PATH = "./SMolInstruct.py"
DATA_ZIP_PATH = "./data.zip"
OUTPUT_DIR = "data"

def process_and_save(dataset, output_filename):
    """
    将加载的 Hugging Face 数据集转换为 Alpaca 格式并保存为 jsonl。
    """
    count = 0
    with open(os.path.join(OUTPUT_DIR, output_filename), 'w', encoding='utf-8') as outfile:
        for item in dataset:
            instruction = item.get("input")
            output = item.get("output")
            if not instruction or not output:
                continue
            
            # 转换为Alpaca格式
            alpaca_item = {
                "instruction": instruction,
                "input": "", # Alpaca 格式通常将所有上下文放入 instruction
                "output": output
            }
            outfile.write(json.dumps(alpaca_item, ensure_ascii=False) + '\n')
            count += 1
    print(f"成功处理并保存 {count} 条记录到 {os.path.join(OUTPUT_DIR, output_filename)}")

def main():
    print("开始使用 SMolInstruct.py 加载和处理数据集...")

    # 确保脚本和数据文件存在
    if not os.path.exists(SMOL_SCRIPT_PATH):
        print(f"错误: SMolInstruct.py 未在 {SMOL_SCRIPT_PATH} 找到。")
        sys.exit(1)
    if not os.path.exists(DATA_ZIP_PATH):
        print(f"错误: data.zip 未在 {DATA_ZIP_PATH} 找到。")
        sys.exit(1)
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 定义所有需要处理的属性预测任务
    PROPERTY_PREDICTION_TASKS = [
        "property_prediction-bbbp",
        "property_prediction-clintox",
        "property_prediction-esol",
        "property_prediction-hiv",
        "property_prediction-lipo",
        "property_prediction-sider",
    ]
    
    print(f"将为以下 {len(PROPERTY_PREDICTION_TASKS)} 个任务分别生成测试集: {PROPERTY_PREDICTION_TASKS}")

    # --- 循环加载和处理每个任务的 TEST 数据 ---
    for task_name in PROPERTY_PREDICTION_TASKS:
        print(f"\n--- 正在处理任务: {task_name} ---")
        
        # 为每个任务生成一个唯一的文件名
        new_test_filename = f"{task_name}_test.jsonl"
        
        print(f"正在加载 'test' split (仅限任务: {task_name})...")

        try:
            # 每次只加载一个任务
            test_dataset = datasets.load_dataset(
                SMOL_SCRIPT_PATH,
                data_files=DATA_ZIP_PATH,
                split="test",
                tasks=[task_name] # <-- 关键：传入单任务列表
            )
            
            print(f"'{task_name}' test split 加载成功。开始转换为 Alpaca 格式...")
            process_and_save(test_dataset, new_test_filename)
            
        except Exception as e:
            print(f"加载 '{task_name}' test split 失败: {e}")
    # -----------------------------------

    print("\n数据生成和转换全部完成！")

if __name__ == "__main__":
    main()