import torch
import os
import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

def compute_thresholds():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True, help="Base model path")
    parser.add_argument("--data_path", type=str, required=True, help="Path to gere_general.jsonl")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save thresholds.pt")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of samples to use")
    args = parser.parse_args()

    print(f"Loading model from {args.model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, 
        device_map="auto", 
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    model.eval()

    # --- 读取数据 (带调试信息) ---
    texts = []
    print(f"Reading data from {args.data_path}...")
    
    # 定义可能的键名，你可以根据需要添加
    possible_keys = ["output", "response", "content", "answer", "text"]
    
    with open(args.data_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line: continue
            
            try:
                item = json.loads(line)
                
                # 兼容列表格式（极少见）
                if isinstance(item, list):
                    item = item[0]

                target_text = None
                
                # 自动尝试所有可能的键名
                for key in possible_keys:
                    if key in item and isinstance(item[key], str) and len(item[key]) > 0:
                        target_text = item[key]
                        break
                
                if target_text:
                    texts.append(target_text)
                else:
                    # 如果第一行就找不到数据，打印调试信息
                    if i == 0:
                        print(f"⚠️ [警告] 第 1 行数据未找到预期的键 ({possible_keys})。")
                        print(f"   该行实际包含的键: {list(item.keys())}")
            
            except json.JSONDecodeError:
                continue

            if len(texts) >= args.num_samples:
                break
    
    # ------------------------------------------------

    if not texts:
        print(f"❌ Error: 也就是没有读到任何有效数据。请检查你的 jsonl 文件键名是否在 {possible_keys} 中。")
        return

    print(f"✅ Successfully loaded {len(texts)} samples.")
    print(f"Computing thresholds...")
    
    all_last_hiddens = []
    
    with torch.no_grad():
        for text in tqdm(texts):
            # 截断长度与训练时保持一致
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
            outputs = model(**inputs, output_hidden_states=True)
            # 获取最后一层的 hidden states
            hidden = outputs.hidden_states[-1].squeeze(0).float().cpu()
            all_last_hiddens.append(hidden)

    if not all_last_hiddens:
        print("Error: No hidden states computed.")
        return

    # 拼接所有样本的所有 Token
    full_hiddens = torch.cat(all_last_hiddens, dim=0) 
    
    print(f"Calculating Mean and Std on shape {full_hiddens.shape}...")
    mu = full_hiddens.mean(dim=0)
    sigma = full_hiddens.std(dim=0)
    
    tau_plus = mu + sigma
    tau_minus = mu - sigma
    
    save_data = {
        "tau_plus": tau_plus,
        "tau_minus": tau_minus
    }
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save(save_data, args.output_path)
    print(f"🎉 Thresholds successfully saved to {args.output_path}")

if __name__ == "__main__":
    compute_thresholds()