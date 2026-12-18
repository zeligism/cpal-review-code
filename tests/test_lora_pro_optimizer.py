import torch

from src.models import LoRALinear
from src.psilora.optimizers import AdamWWithLoRAPro
from src.psilora.optimizers.lora_pro import LoRAProOptimizerBase


def test_lora_pro_sylvester_solver_handles_rank8_transpose_view() -> None:
    torch.manual_seed(19)
    rank = 8
    eye = torch.eye(rank)
    left_factor = torch.randn(rank, rank)
    right_factor = torch.randn(rank, rank)
    left = left_factor @ left_factor.T + eye.mul(1e-2)
    right = right_factor @ right_factor.T + eye.mul(1e-2)
    rhs = torch.randn(rank, rank)

    solution = LoRAProOptimizerBase._solve_sylvester(left, right, rhs)

    assert torch.isfinite(solution).all()
    assert torch.allclose(left @ solution + solution @ right, rhs, atol=1e-5, rtol=1e-5)


def test_lora_pro_adamw_step_handles_glue_rank8_grad_adjustment() -> None:
    torch.manual_seed(23)
    model = LoRALinear(in_features=11, out_features=13, rank=8, bias=False)
    optimizer = AdamWWithLoRAPro(
        model.parameters(),
        model_context=model,
        lr=2e-4,
        weight_decay=0.0,
        lora_pro_eps=1e-6,
    )

    loss = model(torch.randn(5, 11)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert torch.isfinite(model.lora_A).all()
    assert torch.isfinite(model.lora_B).all()
    assert optimizer.fallback_step_count == 0
