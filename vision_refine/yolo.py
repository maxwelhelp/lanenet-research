"""Insert the trained refiner in front of the stock Detect/Segment26 head."""
from dataclasses import replace

from .depth_bank import DepthRefiner
from .refiner import RefineConfig, Refiner


def refine_p4(head, inputs):
    features = list(inputs[0])
    features[1] = head.p4_refiner(features[1])
    return (features, *inputs[1:])


def attach(model, config):
    if config is None:
        return model
    head = model.model[-1]
    if hasattr(head, "p4_refiner"):
        raise ValueError("attach expects a stock head without a refiner")
    if len(head.cv2) != 3 or list(head.stride.int().tolist()) != [8, 16, 32]:
        raise ValueError("expected stock YOLO26 P3/P4/P5")
    width = head.cv2[1][0].conv.in_channels
    head.p4_refiner = (Refiner(width, config) if config.bank == "none" else
                       DepthRefiner(width, config))
    head.register_forward_pre_hook(refine_p4)
    return model


def configurations():
    dense = RefineConfig(kind="dense")
    moe = RefineConfig()
    loop = replace(moe, steps=2)
    lanes = RefineConfig(kind="lanes")
    return {
        "base": None,
        "dense1": dense,
        "dense2": replace(dense, steps=2),
        "attnres2": replace(dense, steps=2, bank="read"),
        "scatter1": replace(dense, steps=1, bank="scatter"),
        "scatter2": replace(dense, steps=2, bank="scatter"),
        "moe1": moe,
        "moe2": loop,
        "untied2": replace(loop, untied=True),
        "fixed2": replace(loop, route="fixed"),
        "feedback2": replace(loop, route="feedback"),
        "situ2": replace(loop, activation="situ"),
        "balanced2": replace(loop, activation="situ", balancing=True),
        "no-norm2": replace(loop, aggregate_norm=False),
        "latent-router2": replace(loop, router_input="latent"),
        "no-shared2": replace(loop, use_shared=False),
        "lanes1": lanes,
        "lanes2": replace(lanes, steps=2),
        "mixed2": replace(lanes, kind="lanes-mixed", steps=2),
        "history2": replace(loop, history="read"),
        "write2": replace(loop, history="write"),
        "spatial2": replace(loop, spatial="fresh"),
        "spatial-fixed2": replace(loop, spatial="fixed"),
    }
