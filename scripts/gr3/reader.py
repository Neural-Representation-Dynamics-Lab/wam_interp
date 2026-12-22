"""Qwen3-VL yes/no goal reader: one frame (or the previous frame and the current one) + one question -> margin = logit(Yes) - logit(No) at the answer position.
Fine-tuning follows AutoEval's success-detector recipe (github.com/zhouzypaul/auto_eval scripts/ft_paligemma.py: LoRA
r 8 on every attention and MLP projection, lr 2e-5, effective batch 16, colour jitter 0.1 and a random 240/256 crop),
on Qwen3-VL-2B instead of the gated PaliGemma-3B, with a two-way Yes/No cross-entropy instead of answer-text loss."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

REPO = "Qwen/Qwen3-VL-2B-Instruct"
PX = 448  # frames are upscaled to PX x PX


PAIR = "The first image is the previous frame and the second is the current frame. "


def prompt(q, n):
    return f"{PAIR if n == 2 else ''}{q} Answer with one word: Yes or No."


def load(device, lora):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(REPO, dtype=torch.bfloat16).to(device)
    proc = AutoProcessor.from_pretrained(REPO)
    proc.tokenizer.padding_side = "left"
    if lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0,
                         target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
        model = get_peft_model(model, cfg)
    ids = [proc.tokenizer.encode(a, add_special_tokens=False) for a in ("Yes", "No")]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Yes/No must be single tokens")
    return model, proc, [i[0] for i in ids]


def inputs(proc, imgs, qs, device):
    """imgs: one list of frames per example (1 frame, or [previous, current])."""
    texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * len(g) + [{"type": "text", "text": prompt(q, len(g))}]}],
                                      tokenize=False, add_generation_prompt=True) for g, q in zip(imgs, qs)]
    flat = [im.resize((PX, PX), Image.Resampling.BICUBIC) for g in imgs for im in g]
    return proc(text=texts, images=flat, padding=True, return_tensors="pt").to(device)


def logits2(model, x, yn):
    return model(**x).logits[:, -1][:, yn].float()  # [B, 2] (Yes, No)


@torch.no_grad()
def margins(model, proc, yn, imgs, qs, device, bs):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        l = logits2(model, inputs(proc, imgs[i:i + bs], qs[i:i + bs], device), yn)
        out.append((l[:, 0] - l[:, 1]).cpu().numpy())
    return np.concatenate(out)


AUG = v2.Compose([v2.ColorJitter(0.1, 0.1, 0.1, 0.1),
                  v2.RandomResizedCrop(PX, scale=((240 / 256) ** 2,) * 2, ratio=(1, 1))])


def augment(g):
    """Same random jitter and crop for every frame of one example: [K] PIL -> [K] PIL."""
    x = torch.stack([TF.pil_to_tensor(im.resize((PX, PX), Image.Resampling.BICUBIC)) for im in g])  # [K, 3, PX, PX]
    return [TF.to_pil_image(f) for f in AUG(x)]


def train(model, proc, yn, batches, device, lr, accum):
    """batches yields (frame lists, qs, labels bool [B]); one optimizer step per `accum` batches; returns per-batch losses."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-6)
    model.train()
    losses = []
    for n, (imgs, qs, y) in enumerate(batches, 1):
        imgs = [augment(g) for g in imgs]
        l = logits2(model, inputs(proc, imgs, qs, device), yn)  # [B, 2]
        loss = F.cross_entropy(l, torch.as_tensor(~y, dtype=torch.long, device=device))  # class 0 = Yes
        (loss / accum).backward()
        if n % accum == 0:
            opt.step()
            opt.zero_grad()
        losses.append(loss.item())
    return losses
