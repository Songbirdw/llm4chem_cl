# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from llamafactory.train.tuner import run_exp

# === 新增的 5 行 (及相关 import) ===
import sys
import os
sys.path.append(os.getcwd()) 
if os.environ.get("ENABLE_GERE", "0") == "1":
    print("🚀 [GeRe] 正在尝试启用 GeRe...")
    try:
        from gere_patch import apply_patch
        apply_patch()
    except Exception as e:
        print(f"❌ [GeRe Error] 启动失败！错误详情: {e}")
        sys.exit(1)
else:
    print("ℹ️ [GeRe] 未启用 GeRe，进行普通训练。")
# ================================

def main():
    run_exp()


def _mp_fn(index):
    # For xla_spawn (TPUs)
    run_exp()


if __name__ == "__main__":
    main()
