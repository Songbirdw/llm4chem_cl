#!/bin/bash

# ================= 配置区域 =================

# 1. [修改点] 基础模型路径 (Base Model)
# 修改为 Qwen3-0.6B
BASE_MODEL="models/Qwen3-0.6B"

# 2. [修改点] 微调后的 LoRA 路径 (Adapter)
# 指向 0.6B 训练脚本中 Task 14 的输出目录
# 请务必确认这个文件夹存在，并且里面有 adapter_model.safetensors
LORA_ADAPTER="output/qwen3_0.6b_cl_task14_14_chem_sub_14"

# 3. LLaMA-Factory 启动脚本路径
TRAIN_SCRIPT="/home/dataset-assist-0/LLaMA-Factory/src/train.py"

# 4. [修改点] 评估结果的总输出目录
# 改名以区分 4B 的结果
EVAL_OUTPUT_ROOT="llm4chem_test/qwen3_0.6b_final_check"

# ===========================================

echo "========================================================"
echo "🧪 开始批量评估 (Evaluation - Qwen3-0.6B)"
echo "🏠 Base Model: ${BASE_MODEL}"
echo "🧩 LoRA Adapter: ${LORA_ADAPTER}"
echo "📂 结果保存路径: ${EVAL_OUTPUT_ROOT}"
echo "========================================================"

# 循环测试 1 到 14 个任务
for i in {1..14}
do
    # 构建数据集名称 (chem_sub_1_test ... chem_sub_14_test)
    DATASET_NAME="chem_sub_${i}_test"
    
    # 构建当前任务的输出目录
    TASK_OUTPUT_DIR="${EVAL_OUTPUT_ROOT}/${DATASET_NAME}"
    
    echo ""
    echo "--------------------------------------------------------"
    echo "🚀 [Eval ${i}/14] 正在测试数据集: ${DATASET_NAME}"
    echo "--------------------------------------------------------"

    # 运行预测命令
    CUDA_VISIBLE_DEVICES=0,1 accelerate launch ${TRAIN_SCRIPT} \
        --stage sft \
        --do_predict True \
        --model_name_or_path ${BASE_MODEL} \
        --adapter_name_or_path ${LORA_ADAPTER} \
        --eval_dataset ${DATASET_NAME} \
        --template default \
        --cutoff_len 512 \
        --per_device_eval_batch_size 16 \
        --predict_with_generate True \
        --max_new_tokens 200 \
        --output_dir ${TASK_OUTPUT_DIR} \
        --report_to swanlab \
        --run_name "eval_0.6b_final_${DATASET_NAME}" \
        --bf16 True \
        --seed 42

    # 简单的结果检查
    if [ -f "${TASK_OUTPUT_DIR}/all_results.json" ]; then
        echo "✅ 任务 ${i} 评估完成。结果已保存。"
    else
        echo "❌ 警告：任务 ${i} 似乎未生成结果文件，请检查日志。"
    fi
done

echo ""
echo "🎉 所有 14 个任务的评估流程已结束！"
echo "你可以查看 ${EVAL_OUTPUT_ROOT} 下的 all_results.json 获取分数。"