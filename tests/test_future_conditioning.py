"""CPU checks for the Faster-WAM future-conditioning ablations (Roadmap E7)."""

import copy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from wam_interp.interventions.future_conditioning import (
    PARTIAL_PERCENTS, FastWAMFutureAblation, FasterWAMFutureAblation, FutureAblationPolicy, LingBotVAFutureAblation,
    LongWAMFutureAblation, OpenWAMFutureAblation, mask_columns, share_positions, split_share,
)
from wam_interp.types import InferenceResult

VIDEO_LEN, ACTION_LEN = 6, 2  # 3 latent frames of 2 tokens


class TinyMoT:
    """Cache at layers 0 and 2: current tokens hold their position, future tokens hold the noise seed."""

    num_layers = 4
    condition_layer_set = frozenset({0, 2})

    def _resolve_attention_masks(self, attention_mask, expected_seq_len):
        return [attention_mask] * self.num_layers if isinstance(attention_mask, torch.Tensor) else list(attention_mask)

    def prefill_video_cache(self, *, seed):
        current = torch.arange(2.0).view(1, 2, 1).expand(1, 2, 3)
        kv = torch.cat([current, torch.full((1, 4, 3), float(seed))], dim=1)
        return [{"k": kv, "v": kv.clone()} if layer in self.condition_layer_set else None
                for layer in range(self.num_layers)]

    def forward_action_with_video_cache(self, *, action_tokens, video_kv_cache, attention_mask, video_seq_len):
        self.seen = {"masks": attention_mask, "cache": video_kv_cache}
        masks = self._resolve_attention_masks(attention_mask, video_seq_len + action_tokens.shape[1])
        return sum(video_kv_cache[layer]["v"][0, masks[layer][video_seq_len, :video_seq_len]].mean()
                   for layer in sorted(self.condition_layer_set))


class TinyAdapter:
    def __init__(self):
        self.model = SimpleNamespace(mot=TinyMoT(), _wam_interp_metadata={"checkpoint": "ckpt", "resolved_config": {}})
        self.base_mask = torch.ones(VIDEO_LEN + ACTION_LEN, VIDEO_LEN + ACTION_LEN, dtype=torch.bool)

    def predict_action(self, request, recorder=None):
        mot = self.model.mot
        cache = mot.prefill_video_cache(seed=request.seed)
        out = mot.forward_action_with_video_cache(action_tokens=torch.zeros(1, ACTION_LEN, 1), video_kv_cache=cache,
                                                  attention_mask=[self.base_mask] * mot.num_layers,
                                                  video_seq_len=VIDEO_LEN)
        return InferenceResult(actions=torch.full((32, 7), float(out)),
                               metadata={"checkpoint": "ckpt", "resolved_config": {}, "seed": request.seed})


@dataclass
class Request:
    seed: int


def make_policy(condition="normal", probes=()):
    adapter = TinyAdapter()
    ablation = FasterWAMFutureAblation(adapter.model, latent_frames=3)
    return adapter, ablation, FutureAblationPolicy(adapter, ablation, condition, probes=probes, resample_offset=100)


@pytest.mark.parametrize("condition, columns", [("future_mask", (2, 6)), ("current_mask", (0, 2)),
                                                ("future1_mask", (2, 4)), ("future2_mask", (4, 6))])
def test_masks_drop_keys_only_from_action_rows_of_condition_layers(condition, columns):
    adapter, _, policy = make_policy(condition)
    policy.predict_action(Request(seed=7))
    masks = adapter.model.mot.seen["masks"]
    for layer, mask in enumerate(masks):
        if layer not in adapter.model.mot.condition_layer_set:
            assert mask is adapter.base_mask
            continue
        assert not mask[VIDEO_LEN:, columns[0]:columns[1]].any()
        assert mask[:VIDEO_LEN].all() and mask[VIDEO_LEN:, VIDEO_LEN:].all()
        kept = [c for c in range(VIDEO_LEN) if not columns[0] <= c < columns[1]]
        assert mask[VIDEO_LEN:, kept].all()
    assert adapter.base_mask.all()


def test_partial_mask_drops_only_its_columns_from_action_rows():
    adapter, ablation, policy = make_policy("future1_mask_50")
    policy.predict_action(Request(seed=7))
    dropped = ablation.columns("future1_mask_50", VIDEO_LEN).tolist()
    assert len(dropped) == 1 and 2 <= dropped[0] < 4
    for layer in adapter.model.mot.condition_layer_set:
        mask = adapter.model.mot.seen["masks"][layer]
        kept = [c for c in range(VIDEO_LEN + ACTION_LEN) if c not in dropped]
        assert not mask[VIDEO_LEN:, dropped].any() and mask[VIDEO_LEN:, kept].all() and mask[:VIDEO_LEN].all()


def test_partial_masks_are_nested_and_match_across_frames():
    _, ablation, _ = make_policy()
    frame = 98
    columns = {(name, p): ablation.columns(f"{name}_{p}", 3 * frame).tolist()
               for name in ("current_mask", "future1_mask") for p in PARTIAL_PERCENTS}
    for p in PARTIAL_PERCENTS:
        assert len(columns["future1_mask", p]) == int(p * frame / 100 + 0.5)
        assert [c + frame for c in columns["current_mask", p]] == columns["future1_mask", p]
        assert all(frame <= c < 2 * frame for c in columns["future1_mask", p])
    for smaller, larger in zip(PARTIAL_PERCENTS, PARTIAL_PERCENTS[1:]):
        assert set(columns["future1_mask", smaller]) < set(columns["future1_mask", larger])


def test_resample_keeps_current_positions_and_swaps_in_donor_future():
    adapter, _, policy = make_policy()
    policy.run(Request(seed=7), "resample")
    for layer in adapter.model.mot.seen["cache"]:
        if layer is not None:
            assert torch.equal(layer["k"][0, :2, 0], torch.tensor([0.0, 1.0]))
            assert (layer["v"][0, 2:] == 107).all()


def test_probes_measure_action_change_and_drop_run_level_metadata():
    _, _, policy = make_policy(probes=("normal", "future_mask"))
    result = policy.predict_action(Request(seed=7))
    record = result.metadata["future_ablation"]
    assert record["condition"] == "normal"
    assert record["action_abs_diff"]["normal"] == {"chunk": 0.0, "executed": 0.0}
    assert record["action_abs_diff"]["future_mask"]["chunk"] > 0
    assert result.metadata["seed"] == 7 and "checkpoint" not in result.metadata
    assert "resolved_config" not in result.metadata


def test_unknown_condition_is_rejected():
    adapter = TinyAdapter()
    with pytest.raises(ValueError, match="Unknown condition"):
        FutureAblationPolicy(adapter, FasterWAMFutureAblation(adapter.model, latent_frames=3), "zero_future")


def test_policy_can_be_deep_copied():
    _, _, policy = make_policy("future_mask")
    assert copy.deepcopy(policy).condition == "future_mask"


class TinyFastWAM:
    """Joint mask as on Fast-WAM's IDM path: every row sees every key."""

    def _build_mot_attention_mask(self, video_seq_len, action_seq_len, video_tokens_per_frame, device):
        total = video_seq_len + action_seq_len
        return torch.ones(total, total, dtype=torch.bool, device=device)


def fastwam_mask(condition, video_len=VIDEO_LEN, frame=2):
    model = TinyFastWAM()
    ablation = FastWAMFutureAblation(model)
    ablation.condition = condition
    return model._build_mot_attention_mask(video_seq_len=video_len, action_seq_len=ACTION_LEN,
                                           video_tokens_per_frame=frame, device=torch.device("cpu"))


@pytest.mark.parametrize("condition", ["future_mask", "current_mask", "future1_mask", "future2_mask",
                                       "current_mask_50", "future1_mask_50"])
def test_fastwam_masks_drop_keys_only_from_action_rows(condition):
    mask = fastwam_mask(condition)
    columns = mask_columns(condition, 2)
    dropped = list(range(VIDEO_LEN))[columns] if isinstance(columns, slice) else columns.tolist()
    kept = [c for c in range(VIDEO_LEN + ACTION_LEN) if c not in dropped]
    assert dropped and not mask[VIDEO_LEN:, dropped].any()
    assert mask[VIDEO_LEN:, kept].all() and mask[:VIDEO_LEN].all()


def test_fastwam_normal_leaves_the_mask_alone_on_both_paths():
    assert fastwam_mask("normal").all()
    assert fastwam_mask("normal", video_len=2).all()


def test_fastwam_rejects_a_mask_without_future_frames_and_resample():
    with pytest.raises(ValueError, match="two future latent frames"):
        fastwam_mask("future_mask", video_len=2)
    with pytest.raises(ValueError, match="no 'resample' condition"):
        fastwam_mask("resample")



class TinyLongWAM:
    """Joint mask as on Long-WAM's IDM path: four history and two imagined latent frames, every row sees every key."""

    num_clean_frames = 4

    def _build_mot_attention_mask(self, video_seq_len, action_seq_len, video_tokens_per_frame, device,
                                  num_imagine_frames=0):
        total = video_seq_len + action_seq_len
        return torch.ones(total, total, dtype=torch.bool, device=device)


def longwam_mask(condition, imagined=2, frames=6, tokens=2):
    model = TinyLongWAM()
    ablation = LongWAMFutureAblation(model)
    ablation.condition = condition
    return model._build_mot_attention_mask(video_seq_len=tokens * frames, action_seq_len=ACTION_LEN,
                                           video_tokens_per_frame=tokens, device=torch.device("cpu"),
                                           num_imagine_frames=imagined)


@pytest.mark.parametrize("condition, columns", [("future_mask", (8, 12)), ("past_mask", (4, 8))])
def test_longwam_masks_drop_frames_only_from_action_rows(condition, columns):
    mask = longwam_mask(condition)
    kept = [c for c in range(12 + ACTION_LEN) if not columns[0] <= c < columns[1]]
    assert not mask[12:, columns[0]:columns[1]].any()
    assert mask[12:, kept].all() and mask[:12].all()


def test_shares_are_parsed_nested_and_complete():
    assert split_share("future_mask") == ("future_mask", 100) and split_share("past_mask_90") == ("past_mask", 90)
    for condition in ("future_mask_0", "future_mask_100", "past_mask_x", "current_mask_90", "normal"):
        with pytest.raises(ValueError, match="condition"):
            split_share(condition)
    assert split_share("current_mask_50", masks=OpenWAMFutureAblation.masks) == ("current_mask", 50)
    with pytest.raises(ValueError, match="OpenWAM has no 'past_mask' condition"):
        split_share("past_mask", "OpenWAM", OpenWAMFutureAblation.masks)
    for frame in (98, 32):
        shares = [share_positions(percent, frame).tolist() for percent in range(1, 101)]
        assert all(set(a) <= set(b) for a, b in zip(shares, shares[1:]))
        assert len(shares[89]) == int(0.9 * frame + 0.5) and shares[-1] == list(range(frame))


@pytest.mark.parametrize("name, first", [("future_mask", 4), ("past_mask", 2)])
def test_longwam_share_hides_the_same_positions_of_each_frame_from_action_rows_only(name, first):
    tokens = 98
    mask, video = longwam_mask(f"{name}_90", tokens=tokens), 6 * tokens
    positions = share_positions(90, tokens).tolist()
    hidden = [frame * tokens + p for frame in (first, first + 1) for p in positions]
    assert (~mask[video:]).sum() == ACTION_LEN * len(hidden) == ACTION_LEN * 2 * 88
    assert not mask[video:, hidden].any() and mask[:video].all()


def test_longwam_normal_leaves_the_mask_alone_and_other_shapes_are_rejected():
    assert longwam_mask("normal").all() and longwam_mask("normal", imagined=0, frames=4).all()
    with pytest.raises(ValueError, match="imagined"):
        longwam_mask("future_mask", imagined=0, frames=4)
    with pytest.raises(ValueError, match="no 'resample' condition"):
        longwam_mask("resample")


FRAME, CHUNK = 2, 4  # tokens per latent frame, latent frames per chunk


class TinyAttention:
    """LingBot-VA's cached self-attention: a pass writes its tokens into free slots and reads every valid slot."""

    def __init__(self, slots=40):
        self.attn_caches = {"pos": {"mask": torch.zeros(slots, dtype=torch.bool), "id": torch.full((slots,), -1),
                                    "is_pred": torch.zeros(slots, dtype=torch.bool)}}
        self.attn_op = lambda query, key, value: key
        self.read = []

    def write(self, count, is_pred):
        cache = self.attn_caches["pos"]
        slots = (~cache["mask"]).nonzero().squeeze(-1)[:count]
        new_id = cache["id"][cache["mask"]].max() + 1 if cache["mask"].any() else 0
        cache["mask"][slots], cache["id"][slots], cache["is_pred"][slots] = True, new_id, is_pred
        return slots

    def forward(self, count, update_cache):
        cache = self.attn_caches["pos"]
        slots = self.write(count, update_cache == 1)
        valid = cache["mask"].nonzero().squeeze(-1)
        self.read.append(self.attn_op(None, valid[None], valid[None])[0].tolist())
        if update_cache == 0:
            cache["mask"][slots] = False


class TinyLingBotVA:
    """A runtime whose cache holds ``observed`` executed chunks and the predicted video of the next one."""

    def __init__(self, observed):
        self.config = SimpleNamespace(frame_chunk_size=CHUNK)
        self.frame_st_id = observed * CHUNK
        self.attentions = [TinyAttention(), TinyAttention()]
        self.transformer = SimpleNamespace(forward=self.forward)
        for attention in self.attentions:
            for _ in range(observed):
                attention.write(FRAME * CHUNK, False)
                attention.write(CHUNK, False)
            attention.write(FRAME * CHUNK, True)

    def _cache_attentions(self):
        return self.attentions

    def forward(self, input_dict, update_cache=0, cache_name="pos", action_mode=False):
        for attention in self.attentions:
            attention.forward(CHUNK if action_mode else FRAME * CHUNK, update_cache)

    def slots(self, chunk_id):
        cache = self.attentions[0].attn_caches["pos"]
        return (cache["mask"] & (cache["id"] == chunk_id)).nonzero().squeeze(-1).tolist()


@pytest.mark.parametrize("observed, condition, hidden", [
    (2, "future_mask", lambda model: model.slots(4)), (2, "past_mask", lambda model: model.slots(2)),
    (0, "future_mask", lambda model: model.slots(0)[FRAME:]), (0, "past_mask", lambda model: model.slots(0)[:FRAME]),
])
def test_lingbot_masks_hide_one_video_chunk_from_the_action_passes(observed, condition, hidden):
    model = TinyLingBotVA(observed)
    ablation = LingBotVAFutureAblation(model)
    before = {name: value.clone() for name, value in model.attentions[0].attn_caches["pos"].items()}
    hidden, everything = hidden(model), before["mask"].nonzero().squeeze(-1).tolist()
    assert len(hidden) in (FRAME, (CHUNK - 1) * FRAME, CHUNK * FRAME)

    ablation.condition = condition
    model.transformer.forward({}, update_cache=0, action_mode=True)
    for attention in model.attentions:
        action = [slot for slot in attention.read[-1] if slot not in everything]
        assert len(action) == CHUNK
        assert sorted(attention.read[-1]) == sorted(set(everything) - set(hidden) | set(action))
        cache, valid = attention.attn_caches["pos"], before["mask"]
        assert torch.equal(cache["mask"], valid)  # the entries the next chunk reads are the normal ones
        assert all(torch.equal(cache[name][valid], before[name][valid]) for name in ("id", "is_pred"))
        assert attention.attn_op(None, "key", None) == "key"  # the attention itself is put back

    model.transformer.forward({}, update_cache=0, action_mode=False)
    assert set(everything) <= set(model.attentions[0].read[-1])
    model.transformer.forward({}, update_cache=2, action_mode=True)
    assert set(everything) <= set(model.attentions[0].read[-1])


@pytest.mark.parametrize("observed, name, first", [(2, "future_mask", 0), (2, "past_mask", 0), (0, "future_mask", 1),
                                                   (0, "past_mask", 0)])
def test_lingbot_share_hides_the_same_position_of_each_frame(observed, name, first):
    model = TinyLingBotVA(observed)
    ablation = LingBotVAFutureAblation(model)
    chunk = model.slots(2 if observed and name == "past_mask" else 4 if observed else 0)
    frames = range(first, CHUNK if observed or name == "future_mask" else 1)
    position, = share_positions(50, FRAME).tolist()
    hidden = {chunk[frame * FRAME + position] for frame in frames}
    valid = set(model.attentions[0].attn_caches["pos"]["mask"].nonzero().squeeze(-1).tolist())

    ablation.condition = f"{name}_50"
    model.transformer.forward({}, update_cache=0, action_mode=True)
    for attention in model.attentions:
        read = set(attention.read[-1])
        assert valid - read == hidden and len(read - valid) == CHUNK


def test_lingbot_last_action_pass_is_masked_and_normal_reads_everything():
    model = TinyLingBotVA(observed=2)
    ablation = LingBotVAFutureAblation(model)
    video = model.slots(4)
    ablation.condition = "future_mask"
    model.transformer.forward({}, update_cache=1, action_mode=True)  # writes the predicted actions
    assert not set(video) & set(model.attentions[0].read[-1]) and len(model.slots(5)) == CHUNK
    assert set(model.slots(5)) <= set(model.attentions[0].read[-1])

    model = TinyLingBotVA(observed=2)
    ablation = LingBotVAFutureAblation(model)
    model.transformer.forward({}, update_cache=0, action_mode=True)
    assert set(model.slots(4)) <= set(model.attentions[0].read[-1])
    ablation.condition = "resample"
    with pytest.raises(ValueError, match="no 'resample' condition"):
        model.transformer.forward({}, update_cache=0, action_mode=True)


def openwam_mask(condition, frames=3, tokens=120, mode="mutual"):
    """The joint mask of an OpenWAM checkpoint, one observed latent frame first, as the adapter's hook edits it."""
    video = frames * tokens
    mask = torch.ones(video + ACTION_LEN, video + ACTION_LEN, dtype=torch.bool)
    mask[:tokens, tokens:] = False  # the observed frame reads only itself
    if mode == "video_sees_action":
        mask[video:, tokens:video] = False
    adapter = SimpleNamespace(attention_mask_hook=None)
    OpenWAMFutureAblation(adapter).condition = condition
    layout = {"s_video": video, "s_action": ACTION_LEN, "video_tokens_per_frame": tokens, "mode": mode}
    return mask, adapter.attention_mask_hook(mask.clone(), layout)


@pytest.mark.parametrize("condition, frames", [("future_mask", (1, 2)), ("current_mask", (0,)),
                                               ("future_mask_71", (1, 2)), ("current_mask_71", (0,))])
def test_openwam_masks_hide_the_same_positions_of_each_frame_from_action_rows_only(condition, frames):
    before, after = openwam_mask(condition)
    positions = share_positions(71 if condition.endswith("71") else 100, 120).tolist()
    hidden = [frame * 120 + p for frame in frames for p in positions]
    assert len(positions) == (85 if condition.endswith("71") else 120)
    assert not after[360:, hidden].any() and (~after[360:]).sum() == ACTION_LEN * len(hidden)
    assert torch.equal(after[:360], before[:360])


def test_openwam_normal_leaves_the_mask_alone_and_other_cases_are_rejected():
    before, after = openwam_mask("normal")
    assert torch.equal(before, after)
    with pytest.raises(ValueError, match="generated latent frame"):
        openwam_mask("future_mask", frames=1)
    with pytest.raises(ValueError, match="does not see"):
        openwam_mask("future_mask", mode="video_sees_action")
    with pytest.raises(ValueError, match="no 'past_mask' condition"):
        openwam_mask("past_mask")
    with pytest.raises(ValueError, match="already has"):
        OpenWAMFutureAblation(SimpleNamespace(attention_mask_hook=print))
