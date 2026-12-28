"""Part 6: what part 5 left out of the same experiment (see e1e3.scripted): LingBot-VA on all four kinds of change, Fast-WAM and
OpenWAM on background and sensor noise.

    python -m e1e3.rest --model lingbot_va
"""
from . import scripted


def episodes_of(proto, model):
    return scripted.episodes_of(proto, model, "rest")


if __name__ == "__main__":
    scripted.main("rest")
