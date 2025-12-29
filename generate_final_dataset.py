import datasets
import json
import os
import sys # 导入sys模块

# --- 1. 核心路径修复：指向目录，并使用相对路径 ---
#    (此脚本必须在 data_generation_workspace 目录中运行)
SMOL_SCRIPT_PATH = "./SMolInstruct.py"
DATA_ZIP_PATH = "./data.zip"
OUTPUT_DIR = "data"
# -------------

# --- 2. 你的新文件名 ---
NEW_TRAIN_FILENAME = "propertypred_data_train.jsonl"
NEW_DEV_FILENAME = "propertypred_data_dev.jsonl"
# ----------------------------------------

def process_and_save(dataset, output_filename):
    """
    将加载的 Hugging Face 数据集转换为 Alpaca 格式并保存为 jsonl。
    """
    count = 0
    with open(os.path.join(OUTPUT_DIR, output_filename), 'w', encoding='utf-8') as outfile:
        # 遍历由 SMolInstruct.py 生成的每一个“成品”样本
        for item in dataset:
            # 这里的 'input' 和 'output' 字段是 SMolInstruct.py 生成的
            instruction = item.get("input")
            output = item.get("output")

            if not instruction or not output:
                continue

            # 构建 Alpaca 格式
            alpaca_item = {
                "instruction": instruction, # 包含完整提示
                "input": "",  # 留空，因为提示已完整
                "output": output
            }

            outfile.write(json.dumps(alpaca_item, ensure_ascii=False) + '\n')
            count += 1

    print(f"成功处理并保存 {count} 条记录到 {os.path.join(OUTPUT_DIR, output_filename)}")

def main():
    print("开始使用 SMolInstruct.py 加载和处理数据集...")

    # --- 4. 路径检查 (确保我们在“隔离舱”中) ---
    if not os.path.isdir(SMOL_SCRIPT_PATH):
        print(f"错误：脚本目录未找到！")
        print(f"请确保你已经创建了 'SMolInstruct' 目录，")
        print(f"并且 'SMolInstruct.py' 文件在 *里面*。")
        sys.exit(1) # 退出脚本

    if not os.path.isfile(DATA_ZIP_PATH):
        print(f"错误：data.zip 未找到！")
        print(f"请确保 'data.zip' 文件与此脚本在同一目录中。")
        sys.exit(1) # 退出脚本
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 3. 你的任务筛选列表 ---
    PROPERTY_PREDICTION_TASKS = [
        "property_prediction-bbbp",
        "property_prediction-clintox",
        "property_prediction-esol",
        "property_prediction-hiv",
        "property_prediction-lipo",
        "property_prediction-sider",
    ]
    print(f"加载任务已限定为: {PROPERTY_PREDICTION_TASKS}")
    
    # --- 1. 加载和处理 TRAIN 数据 ---
    print(f"正在加载 'train' split (仅限指定任务)...")
    try:
        train_dataset = datasets.load_dataset(
            SMOL_SCRIPT_PATH,         # <-- 已修复
            data_files=DATA_ZIP_PATH,
            split="train",
            tasks=PROPERTY_PREDICTION_TASKS # <-- 已添加
        )
        print("'train' split 加载成功。开始转换为 Alpaca 格式...")
        process_and_save(train_dataset, NEW_TRAIN_FILENAME) # <-- 已更新

    except Exception as e:
        print(f"加载 'train' split 失败: {e}")
        import traceback # 打印详细错误
        traceback.print_exc()
        return

    # --- 2. 加载和处理 DEV (Validation) 数据 ---
    print(f"\n正在加载 'validation' (dev) split (仅限指定任务)...")
    try:
        dev_dataset = datasets.load_dataset(
            SMOL_SCRIPT_PATH,         # <-- 已修复
            data_files=DATA_ZIP_PATH,
            split="validation",
            tasks=PROPERTY_PREDICTION_TASKS # <-- 已添加
        )
        print("'validation' split 加载成功。开始转换为 Alpaca 格式...")
        process_and_save(dev_dataset, NEW_DEV_FILENAME) # <-- 已更新

    except Exception as e:
        print(f"加载 'validation' split 失败: {e}")
        import traceback # 打印详细错误
        traceback.print_exc()

    print("\n数据生成和转换全部完成！")

if __name__ == "__main__":
    main()