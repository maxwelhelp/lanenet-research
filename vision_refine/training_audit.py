"""Prove the pretrained image extractor and task head actually receive updates."""
from collections import defaultdict
import json

import torch


class TrainingAudit:
    def __init__(self):
        self.steps = 0
        self.initial = {}
        self.rows = {}
        self.parameters = {}
        self.hook = None

    @staticmethod
    def group(name):
        layer = int(name.split(".")[1])
        if layer < 11:
            return "backbone"
        if layer < 23:
            return "neck"
        return "refinement" if ".p4_refiner." in name else "head"

    def start(self, trainer):
        for name, parameter in trainer.model.named_parameters():
            if parameter.requires_grad:
                self.parameters[name] = parameter
                self.initial[name] = parameter.detach().cpu().clone()
        self.hook = trainer.optimizer.register_step_post_hook(self.step)

    def step(self, _optimizer, _args, _kwargs):
        self.steps += 1

    @torch.no_grad()
    def save(self, trainer):
        groups = defaultdict(lambda: dict(trainable=0, changed=0, max_abs_change=0.0))
        for name, parameter in self.parameters.items():
            delta = (parameter.detach().cpu() - self.initial[name]).abs()
            group = groups[self.group(name)]
            group["trainable"] += parameter.numel()
            group["changed"] += int(delta.count_nonzero())
            group["max_abs_change"] = max(group["max_abs_change"], float(delta.max()))
        self.rows[trainer.epoch + 1] = dict(optimizer_steps=self.steps, groups=dict(groups))
        path = trainer.save_dir / "updates.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows, indent=2) + "\n")
        tmp.replace(path)

    def finish(self, trainer):
        if self.hook is not None:
            self.hook.remove()
        result = self.rows[trainer.epochs]
        assert result["optimizer_steps"] > 0
        for group in ("backbone", "neck", "head"):
            if result["groups"][group]["changed"] == 0:
                raise RuntimeError(f"end-to-end control failed: {group} weights did not change")
        if trainer.refine_config is not None and result["groups"]["refinement"]["changed"] == 0:
            raise RuntimeError("the refinement weights did not change")

    def register(self, trainer):
        trainer.add_callback("on_train_start", self.start)
        trainer.add_callback("on_fit_epoch_end", self.save)
        trainer.add_callback("on_train_end", self.finish)
