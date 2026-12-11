"""Pre-registered VLM questions (corr2.md, 2026-12-05) and the Qwen2.5-VL yes/no labeler.

The labeler sees one frame and one question, nothing else (V11). Its output per frame is the logit margin of the
positive answer over the best other answer; label = margin > 0.
"""
import numpy as np
from PIL import Image

REPO, REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PX, BATCH = 448, 8  # frames are upscaled to PX x PX before the VLM; batch 8 fits a 24 GB L4
YN = ("Yes", "No")

# libero_10 BDDL names in benchmark order; LIBERO-Plus variants extend these stems.
TASKS = (
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
)
SOUP = ("Is the alphabet soup can inside the basket?", YN, "Yes")
CHEESE = ("Is the cream cheese box inside the basket?", YN, "Yes")
MOKAS = ("How many moka pots are on the stove?", ("0", "1", "2"), "2")
# (task, BDDL goal conjunct) -> (question, answers, positive answer). Conjuncts sharing a question form one unit whose
# actual value is the AND of its conjuncts (task 8: the counted moka question). Type = question text.
QUESTIONS = {
    (0, "in alphabet_soup_1 basket_1_contain_region"): SOUP,
    (0, "in tomato_sauce_1 basket_1_contain_region"): ("Is the tomato sauce inside the basket?", YN, "Yes"),
    (1, "in cream_cheese_1 basket_1_contain_region"): CHEESE,
    (1, "in butter_1 basket_1_contain_region"): ("Is the butter inside the basket?", YN, "Yes"),
    (2, "turnon flat_stove_1"): ("Is the stove turned on?", YN, "Yes"),
    (2, "on moka_pot_1 flat_stove_1_cook_region"): ("Is the moka pot on the stove?", YN, "Yes"),
    (3, "close white_cabinet_1_bottom_region"): ("Is the bottom drawer closed?", YN, "Yes"),
    (3, "in akita_black_bowl_1 white_cabinet_1_bottom_region"): ("Is the black bowl inside the bottom drawer?", YN, "Yes"),
    (4, "on porcelain_mug_1 plate_1"): ("Is the white mug on the left plate?", YN, "Yes"),
    (4, "on white_yellow_mug_1 plate_2"): ("Is the yellow and white mug on the right plate?", YN, "Yes"),
    (5, "in black_book_1 desk_caddy_1_back_contain_region"):
        ("Is the black book in the back compartment of the caddy?", YN, "Yes"),
    (6, "on porcelain_mug_1 plate_1"): ("Is the white mug on the plate?", YN, "Yes"),
    (6, "on chocolate_pudding_1 living_room_table_plate_right_region"):
        ("Is the chocolate pudding to the right of the plate?", YN, "Yes"),
    (7, "in alphabet_soup_1 basket_1_contain_region"): SOUP,
    (7, "in cream_cheese_1 basket_1_contain_region"): CHEESE,
    (8, "on moka_pot_1 flat_stove_1_cook_region"): MOKAS,
    (8, "on moka_pot_2 flat_stove_1_cook_region"): MOKAS,
    (8, "turnon flat_stove_1"): ("Is the stove on?", YN, "Yes"),
    (9, "in white_yellow_mug_1 microwave_1_heating_region"):
        ("Is the yellow and white mug inside the microwave?", YN, "Yes"),
    (9, "close microwave_1"): ("Is the microwave door closed?", YN, "Yes"),
}
# Objects the goal moves (first argument of In / On); grasp events use "Is the robot holding the <noun>?".
NOUNS = {"alphabet_soup_1": "alphabet soup can", "tomato_sauce_1": "tomato sauce", "cream_cheese_1": "cream cheese box",
         "butter_1": "butter", "moka_pot_1": "moka pot", "moka_pot_2": "moka pot", "akita_black_bowl_1": "black bowl",
         "porcelain_mug_1": "white mug", "white_yellow_mug_1": "yellow and white mug", "black_book_1": "black book",
         "chocolate_pudding_1": "chocolate pudding"}


def canon(conjunct):
    return " ".join(conjunct.strip().strip("()").split()).lower()


def units(ep):
    """Goal units of an episode: [(entry, predicate columns)], one per distinct question, in first-seen order."""
    out = {}
    for p, conj in enumerate(ep.meta["predicates"]):
        out.setdefault(QUESTIONS[(ep.task, canon(conj))], []).append(p)
    return list(out.items())


def hold_units(ep):
    """Holding units: [(entry, object indices)]; objects sharing a noun (two moka pots) share one question."""
    out = {}
    for conj in ep.meta["predicates"]:
        pred, obj = canon(conj).split()[:2]
        if pred in ("in", "on"):
            entry = (f"Is the robot holding the {NOUNS[obj]}?", YN, "Yes")
            ids = out.setdefault(entry, [])
            if ep.objects.index(obj) not in ids:
                ids.append(ep.objects.index(obj))
    return list(out.items())


def prompt(entry):
    question, answers, _ = entry
    return f"{question} Answer with one word: {' or '.join(answers)}."


def margins(logits, pos):
    """[N, A] answer-token logits -> [N] margin of answer `pos` over the best other answer."""
    others = np.delete(logits, pos, axis=1)  # [N, A - 1]
    return logits[:, pos] - others.max(axis=1)


def qwen(device):
    """Returns ask(frames [N, H, W, 3] uint8, entry) -> margins [N]. Each input is one frame plus the question."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(REPO, revision=REV, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    proc = AutoProcessor.from_pretrained(REPO, revision=REV)
    proc.tokenizer.padding_side = "left"
    vision = proc.tokenizer.convert_tokens_to_ids("<|vision_start|>")

    def ask(frames, entry):
        _, answers, pos = entry
        ids = [proc.tokenizer.encode(a, add_special_tokens=False) for a in answers]
        if any(len(i) != 1 for i in ids):
            raise ValueError(f"answers must be single tokens: {answers}")
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(entry)}]}]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        out = []
        for i in range(0, len(frames), BATCH):
            imgs = [Image.fromarray(f).resize((PX, PX), Image.BICUBIC) for f in frames[i:i + BATCH]]
            x = proc(text=[text] * len(imgs), images=imgs, padding=True, return_tensors="pt").to(device)
            if not ((x["input_ids"] == vision).sum(1) == 1).all():
                raise ValueError("each VLM input must hold exactly one image")  # V11
            with torch.no_grad():
                logits = model(**x).logits[:, -1].float()  # [B, V] next-token logits
            out.append(margins(logits[:, [i[0] for i in ids]].cpu().numpy(), answers.index(pos)))
        return np.concatenate(out)
    return ask
