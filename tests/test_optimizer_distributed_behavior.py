
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.models import LoRALinear
from src.psilora.optimizers import PSILORA_MODULE_KEY, PSILoraOptimizer, ScaledPSILoraOptimizer


REPO_ROOT = Path(__file__).resolve().parents[1]
_GLOO_RUNTIME_CHECKED = False
_GLOO_RUNTIME_AVAILABLE = False
_GLOO_RUNTIME_ERROR = ""


def _require_gloo() -> None:
    global _GLOO_RUNTIME_CHECKED, _GLOO_RUNTIME_AVAILABLE, _GLOO_RUNTIME_ERROR

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo backend is required.")

    if _GLOO_RUNTIME_CHECKED:
        if not _GLOO_RUNTIME_AVAILABLE:
            pytest.skip(f"Gloo runtime unavailable: {_GLOO_RUNTIME_ERROR}")
        return

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    preflight_dir = Path(tempfile.mkdtemp(prefix="psilora_gloo_preflight_"))
    init_file = preflight_dir / "dist_init"
    init_file.touch()
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{init_file}",
            rank=0,
            world_size=1,
        )
        _GLOO_RUNTIME_AVAILABLE = True
    except Exception as err:  # pragma: no cover - environment-dependent
        _GLOO_RUNTIME_AVAILABLE = False
        _GLOO_RUNTIME_ERROR = str(err)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        _GLOO_RUNTIME_CHECKED = True

    if not _GLOO_RUNTIME_AVAILABLE:
        pytest.skip(f"Gloo runtime unavailable: {_GLOO_RUNTIME_ERROR}")


def _select_master_port() -> str:
    # Avoid opening sockets in-process so this works under restricted sandboxes.
    return str(20000 + (os.getpid() % 20000))


def _run_distributed_worker(
    worker_fn,
    *,
    world_size: int,
    init_file: Path,
    output_dir: Path,
    timeout_s: float = 120.0,
) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    ctx = mp.get_context("spawn")
    processes = []
    for rank in range(world_size):
        proc = ctx.Process(
            target=worker_fn,
            args=(rank, world_size, str(init_file), str(output_dir)),
        )
        proc.start()
        processes.append(proc)

    for proc in processes:
        proc.join(timeout=timeout_s)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)
            raise AssertionError(f"Distributed worker (pid={proc.pid}) timed out.")
        if proc.exitcode != 0:
            raise AssertionError(f"Distributed worker (pid={proc.pid}) failed with exit code {proc.exitcode}.")


def _ddp_hook_cache_worker(rank: int, world_size: int, init_file: str, output_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )

    torch.manual_seed(17)
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    ddp_model = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = PSILoraOptimizer(
        ddp_model.parameters(),
        model_context=ddp_model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    inputs = torch.randn(5, 4)
    loss = ddp_model(inputs).pow(2).mean()
    loss.backward()

    module_keys = list(optimizer.lora_modules.keys())
    cache_populated = all(
        key in optimizer.inputs
        and key in optimizer.grad_outputs
        and optimizer.is_stale_grad_outputs[key] is False
        for key in module_keys
    )

    optimizer.step()

    cache_cleared = all(
        key not in optimizer.inputs
        and key not in optimizer.grad_outputs
        and optimizer.is_stale_grad_outputs[key] is True
        for key in module_keys
    )

    payload = {
        "cache_populated": cache_populated,
        "cache_cleared": cache_cleared,
        "fallback_step_count": optimizer.fallback_step_count,
        "lora_A": model.lora_A.detach().cpu(),
        "lora_B": model.lora_B.detach().cpu(),
    }
    torch.save(payload, Path(output_dir) / f"rank_{rank}.pt")
    dist.destroy_process_group()


def _scaled_metric_reduce_worker(rank: int, world_size: int, init_file: str, output_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )

    torch.manual_seed(23)
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=1.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(6, 4) + float(rank)
    loss = model(inputs).pow(2).mean()
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key]
    cached_grad_output = optimizer.grad_outputs[module_key]
    local_input_stat = float(cached_input.square().sum().item())
    local_grad_output_stat = float(cached_grad_output.square().sum().item())

    optimizer.step()

    metric_in = optimizer.state[model.lora_A]["metric"].detach().cpu()
    metric_out = optimizer.state[model.lora_B]["metric"].detach().cpu()
    payload = {
        "local_input_stat": local_input_stat,
        "local_grad_output_stat": local_grad_output_stat,
        "fallback_step_count": optimizer.fallback_step_count,
        "metric_in": metric_in,
        "metric_out": metric_out,
    }
    torch.save(payload, Path(output_dir) / f"rank_{rank}.pt")
    dist.destroy_process_group()


def _scaled_lowrank_metric_reduce_worker(rank: int, world_size: int, init_file: str, output_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )

    torch.manual_seed(29)
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.0),
        damping=1e-3,
        init_metric_scale=0.0,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=1.0,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(6, 4) + float(rank)
    loss = model(inputs).pow(2).mean()
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().to(torch.float32)
    local_metric_in = cached_input.T @ cached_input / cached_input.shape[0]
    local_metric_out = cached_grad_output.T @ cached_grad_output * cached_input.shape[0]

    optimizer.step()

    metric_in_A = optimizer.state[model.lora_A]["metric_A"].detach().cpu()
    metric_out_A = optimizer.state[model.lora_B]["metric_A"].detach().cpu()
    payload = {
        "local_metric_in": local_metric_in.cpu(),
        "local_metric_out": local_metric_out.cpu(),
        "fallback_step_count": optimizer.fallback_step_count,
        "metric_in_correction": metric_in_A.T @ metric_in_A,
        "metric_out_correction": metric_out_A.T @ metric_out_A,
        "metric_in_diag": optimizer.state[model.lora_A]["metric_diag"].detach().cpu(),
        "metric_out_diag": optimizer.state[model.lora_B]["metric_diag"].detach().cpu(),
    }
    torch.save(payload, Path(output_dir) / f"rank_{rank}.pt")
    dist.destroy_process_group()


def _build_tiny_local_clm_assets(root: Path) -> tuple[Path, Path, Path]:
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    pytest.importorskip("datasets")

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    train_file = root / "train.txt"
    validation_file = root / "validation.txt"

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "tiny": 3,
        "corpus": 4,
        "for": 5,
        "ddp": 6,
        "smoke": 7,
        "test": 8,
        "[UNK]": 9,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="[UNK]",
    )
    fast_tokenizer.save_pretrained(model_dir)

    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=32,
            n_ctx=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.save_pretrained(model_dir)

    text = "tiny corpus for ddp smoke test\n"
    train_file.write_text(text * 16, encoding="utf-8")
    validation_file.write_text(text * 8, encoding="utf-8")
    return model_dir, train_file, validation_file


def test_ddp_psilora_hook_cache_lifecycle_and_rank_parity(tmp_path: Path) -> None:
    _require_gloo()

    init_file = tmp_path / "ddp_init"
    init_file.touch()
    output_dir = tmp_path / "ddp_hook"
    output_dir.mkdir(parents=True, exist_ok=True)

    _run_distributed_worker(
        _ddp_hook_cache_worker,
        world_size=2,
        init_file=init_file,
        output_dir=output_dir,
    )

    rank0 = torch.load(output_dir / "rank_0.pt", map_location="cpu")
    rank1 = torch.load(output_dir / "rank_1.pt", map_location="cpu")

    assert rank0["cache_populated"] and rank1["cache_populated"]
    assert rank0["cache_cleared"] and rank1["cache_cleared"]
    assert rank0["fallback_step_count"] == 0
    assert rank1["fallback_step_count"] == 0
    assert torch.allclose(rank0["lora_A"], rank1["lora_A"], atol=1e-7, rtol=0.0)
    assert torch.allclose(rank0["lora_B"], rank1["lora_B"], atol=1e-7, rtol=0.0)


def test_scaled_psilora_metric_reduction_matches_across_ranks(tmp_path: Path) -> None:
    _require_gloo()

    init_file = tmp_path / "scaled_init"
    init_file.touch()
    output_dir = tmp_path / "scaled_reduce"
    output_dir.mkdir(parents=True, exist_ok=True)

    _run_distributed_worker(
        _scaled_metric_reduce_worker,
        world_size=2,
        init_file=init_file,
        output_dir=output_dir,
    )

    rank0 = torch.load(output_dir / "rank_0.pt", map_location="cpu")
    rank1 = torch.load(output_dir / "rank_1.pt", map_location="cpu")

    assert rank0["local_input_stat"] != pytest.approx(rank1["local_input_stat"])
    assert rank0["local_grad_output_stat"] != pytest.approx(rank1["local_grad_output_stat"])
    assert rank0["fallback_step_count"] == 0
    assert rank1["fallback_step_count"] == 0
    assert torch.allclose(rank0["metric_in"], rank1["metric_in"], atol=1e-6, rtol=0.0)
    assert torch.allclose(rank0["metric_out"], rank1["metric_out"], atol=1e-6, rtol=0.0)


def test_scaled_psilora_lowrank_metric_reduction_matches_across_ranks(tmp_path: Path) -> None:
    _require_gloo()

    init_file = tmp_path / "scaled_lowrank_init"
    init_file.touch()
    output_dir = tmp_path / "scaled_lowrank_reduce"
    output_dir.mkdir(parents=True, exist_ok=True)

    _run_distributed_worker(
        _scaled_lowrank_metric_reduce_worker,
        world_size=2,
        init_file=init_file,
        output_dir=output_dir,
    )

    rank0 = torch.load(output_dir / "rank_0.pt", map_location="cpu")
    rank1 = torch.load(output_dir / "rank_1.pt", map_location="cpu")
    expected_metric_in = (rank0["local_metric_in"] + rank1["local_metric_in"]) / 2.0
    expected_metric_out = (rank0["local_metric_out"] + rank1["local_metric_out"]) / 2.0

    assert not torch.allclose(rank0["local_metric_in"], rank1["local_metric_in"], atol=1e-6, rtol=0.0)
    assert rank0["fallback_step_count"] == 0
    assert rank1["fallback_step_count"] == 0
    assert torch.allclose(rank0["metric_in_correction"], rank1["metric_in_correction"], atol=2e-5, rtol=2e-5)
    assert torch.allclose(rank0["metric_out_correction"], rank1["metric_out_correction"], atol=2e-5, rtol=2e-5)
    assert torch.allclose(rank0["metric_in_diag"], rank1["metric_in_diag"], atol=2e-5, rtol=2e-5)
    assert torch.allclose(rank0["metric_out_diag"], rank1["metric_out_diag"], atol=2e-5, rtol=2e-5)
    assert torch.allclose(rank0["metric_in_diag"], expected_metric_in.diag(), atol=2e-5, rtol=2e-5)
    assert torch.allclose(rank0["metric_out_diag"], expected_metric_out.diag(), atol=2e-5, rtol=2e-5)


def test_hf_clm_scaled_psilora_ddp_smoke(tmp_path: Path) -> None:
    _require_gloo()

    model_dir, train_file, validation_file = _build_tiny_local_clm_assets(tmp_path / "assets")
    output_dir = tmp_path / "hf_smoke_out"
    master_port = _select_master_port()

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "2",
        "--master_port",
        master_port,
        str(REPO_ROOT / "src" / "run_clm.py"),
        "--model_name_or_path",
        str(model_dir),
        "--train_file",
        str(train_file),
        "--validation_file",
        str(validation_file),
        "--target_modules",
        "c_attn,c_proj",
        "--do_train",
        "--max_steps",
        "1",
        "--max_train_samples",
        "8",
        "--per_device_train_batch_size",
        "1",
        "--block_size",
        "16",
        "--lr_scheduler_type",
        "constant",
        "--warmup_ratio",
        "0.0",
        "--save_strategy",
        "no",
        "--logging_strategy",
        "steps",
        "--logging_steps",
        "1",
        "--report_to",
        "none",
        "--dataloader_num_workers",
        "0",
        "--seed",
        "1234",
        "--output_dir",
        str(output_dir),
        "--optim",
        "sgd",
        "--learning_rate",
        "5e-2",
        "--momentum",
        "0.9",
        "--weight_decay",
        "0.0",
        "--max_grad_norm",
        "1.0",
        "--adapter_method",
        "lora",
        "--adapter_optimizer",
        "scaled_psilora",
        "--lora_rank",
        "4",
        "--lora_alpha",
        "4",
        "--psilora_lookahead_iters",
        "0",
        "--psilora_prox_reg",
        "1e-2",
        "--psilora_damping",
        "1e-5",
        "--psilora_beta1",
        "0.9",
        "--psilora_beta2",
        "0.99",
        "--psilora_metric_power",
        "0.5",
        "--psilora_kfac_metric",
        "--learning_rate_for_non_lora",
        "1e-3",
        "--use_cpu",
        "--ddp_backend",
        "gloo",
    ]

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")

    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if completed.returncode != 0:
        stdout_tail = "\n".join((completed.stdout or "").splitlines()[-60:])
        stderr_tail = "\n".join((completed.stderr or "").splitlines()[-60:])
        raise AssertionError(
            "Distributed CLM smoke run failed.\n"
            f"Return code: {completed.returncode}\n"
            f"stdout tail:\n{stdout_tail}\n"
            f"stderr tail:\n{stderr_tail}"
        )

    assert (output_dir / "train_results.json").exists()
    assert (output_dir / "trainer_state.json").exists()


def _packed_ddp_parity_worker(rank: int, world_size: int, init_file: str, output_dir: str) -> None:
    from unittest.mock import patch

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        results = {}
        for metric_type in ("diagonal", "lowrank"):
            torch.manual_seed(101)
            packed_model = torch.nn.Sequential(
                LoRALinear(in_features=6, out_features=5, rank=2, bias=False),
                LoRALinear(in_features=5, out_features=4, rank=2, bias=False),
                LoRALinear(in_features=4, out_features=3, rank=2, bias=False),
            )
            with torch.no_grad():
                for layer in packed_model:
                    layer.lora_B.normal_(0.0, 0.1)
            ref_model = torch.nn.Sequential(
                LoRALinear(in_features=6, out_features=5, rank=2, bias=False),
                LoRALinear(in_features=5, out_features=4, rank=2, bias=False),
                LoRALinear(in_features=4, out_features=3, rank=2, bias=False),
            )
            ref_model.load_state_dict(packed_model.state_dict())
            for model in (packed_model, ref_model):
                for name, param in model.named_parameters():
                    param.requires_grad_(name.endswith(("lora_A", "lora_B")))

            common_kwargs = dict(
                lr=0.05,
                lookahead_iters=0,
                prox_reg=1e-2,
                betas=(0.0, 0.95),
                damping=1e-3,
                metric_type=metric_type,
                kfac_metric=True,
                metric_power=0.5,
                precondition_frequency=3,
                loss_reduction="mean",
                max_grad_norm=0.0,
            )
            packed_opt = ScaledPSILoraOptimizer(
                packed_model.parameters(),
                model_context=packed_model,
                metric_comm_mode="auto",
                **common_kwargs,
            )
            ref_opt = ScaledPSILoraOptimizer(
                ref_model.parameters(),
                model_context=ref_model,
                metric_comm_mode="all_reduce",
                **common_kwargs,
            )

            gen = torch.Generator().manual_seed(500 + rank)
            packed_counts = []
            ref_counts = []
            orig_all_reduce = dist.all_reduce

            for step_idx in range(4):
                x = torch.randn(7, 6, generator=gen)
                y = torch.randn(7, 3, generator=gen)

                for model, opt, counts in (
                    (packed_model, packed_opt, packed_counts),
                    (ref_model, ref_opt, ref_counts),
                ):
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(model(x), y)
                    loss.backward()
                    call_counter = [0]

                    def counted_all_reduce(*args, _counter=call_counter, **kwargs):
                        _counter[0] += 1
                        return orig_all_reduce(*args, **kwargs)

                    with patch.object(dist, "all_reduce", counted_all_reduce):
                        opt.step()
                    counts.append(call_counter[0])

            max_param_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(packed_model.parameters(), ref_model.parameters())
            )
            assert "_ddp_metric_flat" in packed_opt._scratch_buffers
            assert "_ddp_proj_flat" in packed_opt._scratch_buffers
            for pstate in packed_opt.state.values():
                assert "_ddp_metric_flat" not in pstate
                assert "_ddp_proj_flat" not in pstate
            results[metric_type] = {
                "packed_counts": packed_counts,
                "ref_counts": ref_counts,
                "max_param_diff": max_param_diff,
            }

        torch.save(results, Path(output_dir) / f"rank_{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_scaled_psilora_packed_ddp_reduces_collectives_to_two_and_matches_reference(tmp_path: Path) -> None:
    _require_gloo()
    init_file = tmp_path / "packed_ddp_init"
    init_file.touch()
    output_dir = tmp_path / "packed_ddp_out"
    output_dir.mkdir(parents=True, exist_ok=True)

    _run_distributed_worker(
        _packed_ddp_parity_worker,
        world_size=2,
        init_file=init_file,
        output_dir=output_dir,
    )

    for rank in range(2):
        res = torch.load(output_dir / f"rank_{rank}.pt", map_location="cpu")
        # 3 LoRA modules * 4 collectives/step = 12 unpacked -> 2 packed collectives/step for diagonal
        assert res["diagonal"]["ref_counts"] == [12, 12, 12, 12]
        assert res["diagonal"]["packed_counts"] == [2, 2, 2, 2]
        assert res["diagonal"]["max_param_diff"] < 1e-6
        # Non-refresh steps (steps 1, 2, 4 at freq=3) also drop from 12 to 2 collectives/step!
        assert res["lowrank"]["packed_counts"][0] == 2
        assert res["lowrank"]["packed_counts"][1] == 2
        assert res["lowrank"]["packed_counts"][3] == 2
        assert res["lowrank"]["ref_counts"][0] == 12
        assert res["lowrank"]["max_param_diff"] < 1e-5

