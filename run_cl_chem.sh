#!/bin/bash

# --- 配置区域 ---
# 基础模型路径
BASE_MODEL="models/Qwen3-4B"
# LLaMA-Factory 训练脚本路径
TRAIN_SCRIPT="/home/dataset-assist-0/LLaMA-Factory/src/train.py"

# --- 1. 定义 14 个任务的数据集名称 ---
# 请确保这些名称已经在 LLaMA-Factory 的 dataset_info.json 中注册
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

# 固定参数配置
LR=1e-4
LORA_RANK=32

# --- 2. 统一的超参数设置 ---
# 根据您的要求，所有任务统一使用以下参数
CURRENT_GRAD_ACCUM=4
CURRENT_EPOCHS=3.0

# 初始化变量，用于记录上一个 Adapter 的路径
PREV_ADAPTER_PATH=""

echo "========================================================"
echo "🎬 开始连续学习流程"
echo "📚 总任务数: ${#DATASETS[@]}"
echo "⚙️  统一参数: GradAccum=${CURRENT_GRAD_ACCUM}, Epochs=${CURRENT_EPOCHS}"
echo "========================================================"

# --- 开始循环训练 ---
for i in "${!DATASETS[@]}"; do
    CURR_DATASET=${DATASETS[$i]}
    TASK_ID=$((i+1))
    
    # 定义当前任务的 LoRA 输出目录
    OUTPUT_DIR="output/qwen3_4b_cl_task14_${TASK_ID}_${CURR_DATASET}"
    RUN_NAME="qwen4b_cl_task—14_${TASK_ID}_${CURR_DATASET}"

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