"""Frozen VLM comparisons. Model classes and processors load lazily.

The caller can provide a local snapshot at the given commit via snapshot=.
The numerical card comes from supervisor_inputs. Do not send query IDs,
scores for the opposite instant or ground truth to the model.
"""
from __future__ import annotations

from supervisor_inputs import require

PINS = {
    "qwen": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "molmo": ("allenai/Molmo3-8B", "db451fdf86e5802c4ec6f391409c698752b1391f"),
}


def load(name, snapshot=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    require(torch.cuda.is_bf16_supported(), "Need a BF16 CUDA device for this protocol")
    repo, rev = PINS[name]
    source = snapshot if snapshot is not None else repo
    common = {"local_files_only": True} if snapshot is not None else {"revision": rev}
    processor = AutoProcessor.from_pretrained(source, **common)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        source, **common, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    return processor, model


def score(processor, model, batch):
    """Each row is (RGB montage, text). Keys are deliberately absent."""
    from PIL import Image
    import torch

    chats = [[dict(role="user", content=[dict(type="image", image=Image.fromarray(pixels)),
                                         dict(type="text", text=question)])]
             for pixels, question in batch]
    options = [processor.tokenizer.encode(k, add_special_tokens=False) for k in ("Yes", "No")]
    require(all(len(k) == 1 for k in options) and options[0] != options[1], "Ambiguous options")
    yes, no = [v[0] for v in options]
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            chats, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", padding=True, enable_thinking=False,
        ).to("cuda")
        require(inputs.input_ids.shape[0] == len(batch) and inputs.attention_mask[:, -1].bool().all(),
                "Wrong padding or batch")
        pred = model.generate(**inputs, max_new_tokens=1, do_sample=False, num_beams=1,
                              return_dict_in_generate=True, output_scores=True)
        logits = pred.scores[0].float()
        require(torch.isfinite(logits[:, [yes, no]]).all(), "Nonfinite logit")
        greedy = logits.argmax(dim=1)
        diff = logits[:, yes] - logits[:, no]
        return [dict(delta=float(d), binary=int(d > 0),
                     free=1 if g == yes else 0 if g == no else -1, tokens=int(tokens))
                for d, g, tokens in zip(diff.tolist(), greedy.tolist(),
                                        inputs.attention_mask.sum(1).tolist(), strict=True)]
