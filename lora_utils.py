from typing import Optional

import torch.nn as nn
from peft import LoraConfig, get_peft_model


def apply_lora(model, model_name: str):
    try:

        target_modules: list[str] | str | None
        name_l = model_name.lower()
        if "vit" in name_l:
            target_modules = ["out_proj", "mlp.0", "mlp.3", "heads.head"]
        elif "swin" in name_l:
            target_modules = ["mlp.0", "mlp.3", "heads.head", "head"]
        elif "clip" in name_l:
            target_modules = ["k_proj", "v_proj", "q_proj"]
        elif "resnet" in name_l:
            # target_modules = "all-linear"
            target_modules = []
            for mod_name, mod in model.named_modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    target_modules.append(mod_name)
            if not target_modules:
                raise ValueError("No Conv2d/Linear layers found to apply LoRA in ResNet.")

        else:
            target_modules = None  # will be selected automatically

        cfg = LoraConfig(
            r=32,
            lora_alpha=32,
            target_modules=target_modules,
        )

        lora_model = get_peft_model(model, cfg)

        if "clip" in name_l:
            if hasattr(lora_model, "classifier"):
                for p in lora_model.classifier.parameters():
                    p.requires_grad = True

        # print(lora_model)
        return lora_model

    except Exception as e:
        # Provide helpful debugging context
        print("Failed to apply LoRA to model. Below is the model structure for reference:")
        print(model)
        raise e
