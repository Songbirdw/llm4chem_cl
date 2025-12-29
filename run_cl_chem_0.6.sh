#!/bin/bash

# --- 配置区域 ---
# 1. [修改点] 基础模型路径：改为 Qwen3-0.6B (请确认您的实际文件夹名称是否为 Qwen3-0.6B 或 Qwen3-0.5B)
BASE_MODEL="models/Qwen3-0.6B"

# LLaMA-Factory 训练脚本路径 (保持不变)
TRAIN_SCRIPT="/home/dataset-assist-0/LLaMA-Factory/src/train.py"

# --- 1. 定义 14 个任务的数据集名称 (保持不变) ---
DATASETS=(
    "chem_sub_1"
    "chem_sub_2"
    "chem_sub_3"
    "chem_sub_4"
    "chem_sub_5"
    "chem_sub_6"
    "chem_sub_7"
    "chem_sub_8"
    "chem_sub_9"
    "chem_sub_10"
    "chem_sub_11"
    "chem_sub_12"
    "chem_sub_13"
    "chem_sub_14"
)

# 固定参数配置 (保持不变)
LR=1e-4
LORA_RANK=32

# --- 2. 统一的超参数设置 (保持不变) ---
CURRENT_GRAD_ACCUM=4
CURRENT_EPOCHS=3.0

# 初始化变量，用于记录上一个 Adapter 的路径
PREV_ADAPTER_PATH=""

echo "========================================================"
echo "🎬 开始连续学习流程 (Model: Qwen3-0.6B)"
echo "📚 总任务数: ${#DATASETS[@]}"
echo "⚙️  统一参数: GradAccum=${CURRENT_GRAD_ACCUM}, Epochs=${CURRENT_EPOCHS}"
echo "========================================================"

# --- 开始循环训练 ---
for i in "${!DATASETS[@]}"; do
    CURR_DATASET=${DATASETS[$i]}
    TASK_ID=$((i+1))
    
    # 2. [修改点] 定义当前任务的 LoRA 输出目录 (文件名从 qwen3_4b 改为 qwen3_0.6b，避免混淆)
    OUTPUT_DIR="output/qwen3_0.6b_cl_task14_${TASK_ID}_${CURR_DATASET}"
    
    # 3. [修改点] 定义运行名称 (SwanLab/WandB 记录名，从 qwen4b 改为 qwen0.6b)
    RUN_NAME="qwen0.6b_cl_task—14_${TASK_ID}_${CURR_DATASET}"

    echo ""
    echo "--------------------------------------------------------"
    echo "🚀 [Task ${TASK_ID}/${#DATASETS[@]}] 正在训练数据集: ${CURR_DATASET}"
    if [ -n "$PREV_ADAPTER_PATH" ]; then
        echo "🔗 加载上一轮 Adapter: ${PREV_ADAPTER_PATH}"
    else
        echo "🌱 首轮训练，从基础模型开始"
    fi
    echo "--------------------------------------------------------"

    # 构建基础命令
    CMD="CUDA_VISIBLE_DEVICES=0,1 accelerate launch ${TRAIN_SCRIPT} \
      --model_name_or_path ${BASE_MODEL} \
      --stage sft \
      --do_train True \
      --dataset ${CURR_DATASET} \
      --template default \
      --cutoff_len 512 \
      --finetuning_type lora \
      --lora_target all \
      --lora_rank ${LORA_RANK} \
      --output_dir ${OUTPUT_DIR} \
      --per_device_train_batch_size 16 \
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

    # --- 关键逻辑：Adapter 继承 ---
    # 如果不是第一个任务（PREV_ADAPTER_PATH 非空），则加载上一个 Adapter
    if [ -n "$PREV_ADAPTER_PATH" ]; then
        CMD="$CMD --adapter_name_or_path ${PREV_ADAPTER_PATH}"
    fi

    # 执行命令
    # echo "DEBUG: $CMD" # 如果需要调试命令，取消注释此行
    eval $CMD

    # 检查训练是否成功
    if [ $? -ne 0 ]; then
        echo "❌ 错误：任务 ${TASK_ID} (${CURR_DATASET}) 训练失败！脚本已停止。"
        exit 1
    fi

    # 更新 PREV_ADAPTER_PATH 为当前任务的输出目录，供下一轮使用
    PREV_ADAPTER_PATH="${OUTPUT_DIR}"
    
    echo "✅ 任务 ${TASK_ID} 完成。权重已保存至: ${PREV_ADAPTER_PATH}"
done

echo ""
echo "🎉 恭喜！所有 ${#DATASETS[@]} 个任务已全部完成。"
echo "🏆 最终模型 Adapter 路径: ${PREV_ADAPTER_PATH}"