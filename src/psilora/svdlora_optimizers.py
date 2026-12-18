import torch


class SVDLoRAFISTA(torch.optim.Optimizer):
    """Toy-path SVDLoRA optimizer with FISTA-style lookahead.

    This preserves historical behavior while adding broader step API support:
    - `step()` with pre-populated gradients
    - `step(closure)` where closure returns `loss`
    - `step(closure)` where closure returns `(loss, project_back_callable)`
    """

    def __init__(self, params, lr=1e-3, **kwargs):
        defaults = dict(lr=lr, **kwargs)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        project_back = None

        if closure is not None:
            closure = torch.enable_grad()(closure)
            closure_output = closure()
            if isinstance(closure_output, tuple):
                if len(closure_output) != 2:
                    raise ValueError(
                        "Closure tuple output must be `(loss, project_back_callable)`."
                    )
                loss, project_back = closure_output
                if not callable(project_back):
                    raise ValueError(
                        "Second closure tuple element must be a callable project_back."
                    )
            else:
                loss = closure_output

        # Save last iterate after projection, run heavy-ball momentum (a la FISTA)
        for group in self.param_groups:
            t_k = group.get("t_k", 1.0)
            group["t_k"] = (1 + (1 + 4 * t_k * t_k) ** 0.5) / 2
            alpha = (t_k - 1) / group["t_k"]

            for p in group["params"]:
                if "prev" not in self.state[p]:
                    self.state[p]["prev"] = p.data.clone()
                delta = p.data - self.state[p]["prev"]  # x_{k} - x_{k-1}
                self.state[p]["prev"] = p.data.clone()  # save x_{k}
                p.add_(
                    delta, alpha=alpha
                )  # y_{k} = x_{k} + alpha_{k-1} * (x_{k} - x_{k-1})

        # Preserve existing behavior: momentum path is currently disabled.
        for group in self.param_groups:
            group["momentum"] = 0.0
            momentum = group.get("momentum", 0.0)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["meow"] = p.data.clone()
                if "momentum_buffer" not in self.state[p]:
                    self.state[p]["momentum_buffer"] = torch.clone(p.grad).detach()

                if momentum > 0:
                    buf = self.state[p]["momentum_buffer"]
                    p.sub_(buf, alpha=group["lr"])
                else:
                    p.sub_(p.grad, alpha=group["lr"])

        if project_back is not None:
            project_back()

        return loss
