
import torch.nn as nn


def run_post_optimizer_step_hooks(model: nn.Module) -> int:
    """Run module-level post-optimizer hooks and return number of calls."""
    calls = 0
    for module in model.modules():
        hook = getattr(module, "post_optimizer_step", None)
        if callable(hook):
            hook()
            calls += 1
    return calls
