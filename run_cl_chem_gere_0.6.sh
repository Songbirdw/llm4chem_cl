#!/bin/bash

# --- 1. 基础配置 ---
# [修改点 1] 模型路径改为 0.6B
BASE_MODEL="models/Qwen3-0.6B"

TRAIN_SCRIPT="/home/dataset-assist-0/LLaMA-Factory/src/train.py"
# 指向我们转换后的 json 文件
GERE_DATA_PATH="data/gere_general.jsonl"
THRESHOLDS_DIR="output/gere_thresholds"
mkdir -p ${THRESHOLDS_DIR}

# 14 个任务数据集名称
DATASETS=(
    "chem_sub_1" "chem_sub_2" "chem_sub_3" "chem_sub_4" "chem_sub_5" 
    "chem_sub_6" "chem_sub_7" "chem_sub_8" "chem_sub_9" "chem_sub_10"
    "chem_sub_11" "chem_sub_12" "chem_sub_13" "chem_sub_14"
)

# 超参数
LR=1e-4
LORA_RANK=32
GERE_LAMBDA=1.0  # GeRe Loss 的权重，可根据效果调整

# --- 2. Step 0: 计算 GeRe 阈值 (只做一次) ---
# [修改点 2] 阈值文件名改为 qwen3_0.6b，避免读取到旧模型的阈值
THRESHOLDS_FILE="${THRESHOLDS_DIR}/qwen3_0.6b_thresholds.pt"

echo "========================================================"
echo "📊 [Step 0] 计算 GeRe 阈值..."
if [ ! -f "$THRESHOLDS_FILE" ]; then
    python calc_gere_thresholds.py \
        --model_name_or_path ${BASE_MODEL} \
        --data_path ${GERE_DATA_PATH} \
        --output_path ${THRESHOLDS_FILE} \
        --num_samples 1000
    
    if [ $? -ne 0 ]; then
        echo "❌ 阈值计算失败！请检查 calc_gere_thresholds.py"
        exit 1
    fi
else
    echo "✅ 阈值文件已存在，跳过计算。"
fi
echo "========================================================"

# 初始化 Adapter 路径
PREV_ADAPTER_PATH=""

# --- 3. 循环训练任务 ---
for i in "${!DATASETS[@]}"; do
    CURR_DATASET=${DATASETS[$i]}
    TASK_ID=$((i+1))
    
    # 统一参数
    CURRENT_GRAD_ACCUM=8
    CURRENT_EPOCHS=3.0

    # [修改点 3] 输出目录名改为 0.6b
    OUTPUT_DIR="output/qwen3_0.6b_cl_gere_task_${TASK_ID}_${CURR_DATASET}"
    # [修改点 4] 运行记录名改为 0.6b
    RUN_NAME="qwen0.6b_cl_gere_task_${TASK_ID}_${CURR_DATASET}"

    echo "🚀 [Task ${TASK_ID}/14] 开始训练: ${CURR_DATASET}"
    
    # --- 关键：混合 GeRe 通用数据集 ---
    # LLaMA-Factory 支持用逗号分隔多个数据集
    MIXED_DATASET="${CURR_DATASET},gere_general"

    # --- 设置 GeRe 环境变量 ---
    # 这些变量会被 src/train.py 读取，进而触发 gere_patch.py
    export ENABLE_GERE=1
    export GERE_THRESHOLDS_PATH="${THRESHOLDS_FILE}"
    export GERE_LAMBDA="${GERE_LAMBDA}"

    CMD="CUDA_VISIBLE_DEVICES=0,1 accelerate launch ${TRAIN_SCRIPT} \
      --model_name_or_path ${BASE_MODEL} \
      --stage sft \
      --do_train True \
      --dataset ${MIXED_DATASET} \
      --template default \
      --cutoff_len 512 \
      --finetuning_type lora \
      --lora_target all \
      --lora_rank ${LORA_RANK} \
      --output_dir ${OUTPUT_DIR} \
      --per_device_train_batch_size 8 \
      --gradient_accumulation_steps ${CURRENT_GRAD_ACCUM} \
      --gradient_checkpointing True \
      --logging_steps 10 \
      --save_strategy epoch \
      --save_total_limit 1 \
      --learning_rate ${LR} \
      --num_train_epochs ${CURRENT_EPOCHS} \
      --plot_loss True \
      --bf16 True \
      --seed 42 \
      --report_to swanlab \
      --run_name ${RUN_NAME} \
      --flash_attn fa2 \
      --include_tokens_per_second \
      --include_num_input_tokens_seen \
      --include_effective_tokens_per_second \
      --overwrite_output_dir"

    # Adapter 继承逻辑
    if [ -n "$PREV_ADAPTER_PATH" ]; then
        CMD="$CMD --adapter_name_or_path ${PREV_ADAPTER_PATH}"
    fi

    echo "执行命令..."
    # echo "$CMD"
    eval $CMD

    if [ $? -ne 0 ]; then
        echo "❌ 错误：任务 ${TASK_ID} 训练失败！"
        exit 1
    fi

    PREV_ADAPTER_PATH="${OUTPUT_DIR}"
    echo "✅ 任务 ${TASK_ID} 完成。"
    echo ""
done

echo "🎉 所有任务完成！"