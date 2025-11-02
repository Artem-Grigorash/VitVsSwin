from typing import Optional

import torch.nn as nn
from peft import LoraConfig, get_peft_model


def apply_lora(model, model_name: str):
    try:

        target_modules: Optional[list[str]]
        name_l = model_name.lower()
        if "vit" in name_l:
            target_modules = ["out_proj", "mlp.0", "mlp.3", "heads.head"]
        elif "swin" in name_l:
            target_modules = ["mlp.0", "mlp.3", "heads.head", "head"]
        elif "resnet" in name_l:
            target_modules = None # will be selected automatically
        else:
            target_modules = None # will be selected automatically

        cfg = LoraConfig(
            r=64,
            lora_alpha=64,
            target_modules=target_modules,
        )

        lora_model = get_peft_model(model, cfg)
        return lora_model

    except Exception as e:
        # Provide helpful debugging context
        print("Failed to apply LoRA to model. Below is the model structure for reference:")
        print(model)
        raise e
