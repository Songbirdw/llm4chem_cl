import os
import torch
import sys
# 直接导入目标类
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

def apply_patch():
    print("[GeRe] 🚀 正在执行“原地手术”式 Patch (Method Injection)...")

    original_init = CustomSeq2SeqTrainer.__init__
    original_compute_loss = CustomSeq2SeqTrainer.compute_loss

    # --- 1. Init (保持不变) ---
    def gere_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        
        self.gere_path = os.environ.get("GERE_THRESHOLDS_PATH", None)
        self.gere_lambda = float(os.environ.get("GERE_LAMBDA", "1.0"))
        
        if self.gere_path and os.path.exists(self.gere_path):
            try:
                data = torch.load(self.gere_path, map_location="cpu")
                
                # 注册 Buffer (尝试剥离 DDP)
                target_obj = self.model
                if hasattr(self.model, "module"): target_obj = self.model.module
                if hasattr(target_obj, "base_model"): target_obj = target_obj.base_model
                
                device = self.model.device
                target_obj.register_buffer('gere_tau_plus', data['tau_plus'].to(device))
                target_obj.register_buffer('gere_tau_minus', data['tau_minus'].to(device))
                
                self.use_gere = True
                print(f"[GeRe] ✅ 成功启用! Lambda={self.gere_lambda}")
            except Exception as e:
                print(f"[GeRe] ❌ 加载失败: {e}")
                self.use_gere = False
        else:
            self.use_gere = False

    # --- 2. Compute Loss (修复 DDP 问题) ---
    def gere_compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if return_outputs:
            loss, outputs = original_compute_loss(self, model, inputs, return_outputs=True, **kwargs)
        else:
            loss, outputs = original_compute_loss(self, model, inputs, return_outputs=True, **kwargs)

        if getattr(self, "use_gere", False):
            # 1. 获取 Current Hidden States
            current_hiddens = None
            if outputs.hidden_states is not None:
                current_hiddens = outputs.hidden_states[-1]
            else:
                curr_outputs = model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    labels=inputs.get('labels'),
                    output_hidden_states=True
                )
                current_hiddens = curr_outputs.hidden_states[-1]

            # 2. 获取 Target Hidden States
            target_hiddens = None
            
            # 【修复核心】获取真正的底层模型 (Unwrap DDP)
            # 在多卡训练中，model 是 DistributedDataParallel，需要取 model.module
            peft_model = model
            if hasattr(model, "module"):
                peft_model = model.module
            
            with torch.no_grad():
                if hasattr(peft_model, "disable_adapter"):
                    with peft_model.disable_adapter():
                        # 注意：这里依然调用 model() 而不是 peft_model()
                        # 因为 DDP 的 forward 会处理设备分发，直接调内部模型可能导致设备不匹配
                        # disable_adapter 上下文是全局生效的 (修改了 LoRA 层的 state)
                        base_outputs = model(
                            input_ids=inputs['input_ids'],
                            attention_mask=inputs['attention_mask'],
                            output_hidden_states=True
                        )
                        target_hiddens = base_outputs.hidden_states[-1]
                else:
                    # 如果这行被打印出来，说明 DDP 解包还是有问题，或者模型不是 LoRA
                    if self.state.global_step % 10 == 0:
                        print(f"[GeRe Warning] 无法找到 disable_adapter 方法！Type: {type(model)}")

            if current_hiddens is not None and target_hiddens is not None:
                # 寻找阈值 buffer
                tau_plus = None
                
                # 遍历查找 (DDP -> LoRA -> Base)
                candidates = [peft_model]
                if hasattr(peft_model, "base_model"): candidates.append(peft_model.base_model)
                
                for obj in candidates:
                    if hasattr(obj, "gere_tau_plus"):
                        tau_plus = obj.gere_tau_plus
                        tau_minus = obj.gere_tau_minus
                        break
                
                if tau_plus is not None:
                    # 对齐维度
                    tau_plus = tau_plus.view(1, 1, -1)
                    tau_minus = tau_minus.view(1, 1, -1)
                    
                    h_pred = current_hiddens.float()
                    h_target = target_hiddens.float()
                    
                    is_pos = h_target > tau_plus
                    is_neg = h_target < tau_minus
                    is_neu = ~(is_pos | is_neg)
                    
                    tm_loss = torch.tensor(0.0, device=loss.device)
                    
                    if is_pos.any():
                        diff = tau_plus - h_pred
                        tm_loss += torch.relu(diff)[is_pos].mean()
                    if is_neg.any():
                        diff = h_pred - tau_minus
                        tm_loss += torch.relu(diff)[is_neg].mean()
                    if is_neu.any():
                        diff_upper = h_pred - tau_plus
                        diff_lower = tau_minus - h_pred
                        tm_loss += (torch.relu(diff_upper) + torch.relu(diff_lower))[is_neu].mean()
                    
                    # 打印调试信息 (仅在 rank 0 打印，避免刷屏)
                    # self.args.process_index == 0 是判断主进程的标准方法
                    if self.state.global_step % 5 == 0 and self.args.process_index == 0:
                        print(f"  [GeRe Debug] Step {self.state.global_step} | OrigLoss: {loss.item():.4f} | GeRePenalty: {tm_loss.item():.4f}")

                    loss += self.gere_lambda * tm_loss
                else:
                     if self.state.global_step % 10 == 0 and self.args.process_index == 0:
                        print("[GeRe Warning] 找不到阈值 buffer (gere_tau_plus)!")

        return (loss, outputs) if return_outputs else loss

    CustomSeq2SeqTrainer.__init__ = gere_init
    CustomSeq2SeqTrainer.compute_loss = gere_compute_loss
    
    print("[GeRe] ✅ 已成功修改 CustomSeq2SeqTrainer 类方法 (Global Patch)")