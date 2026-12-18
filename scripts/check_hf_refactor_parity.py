#!/usr/bin/env python3

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_BASELINE_REF = "HEAD"
DEFAULT_SEED = 1234
DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-7

RUNTIME_KEY_SUFFIXES = (
    "_runtime",
    "_samples_per_second",
    "_steps_per_second",
    "_tokens_per_second",
)
RUNTIME_KEYS = {
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "train_tokens_per_second",
}
WEIGHT_FILE_NAMES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.safetensors",
    "pytorch_model.bin",
)
CONFIG_FILE_NAMES = (
    "adapter_config.json",
    "config.json",
    "generation_config.json",
)


@dataclass(frozen=True)
class AssetBundle:
    glue_model_dir: Path
    clm_model_dir: Path
    seq2seq_model_dir: Path
    glue_train_file: Path
    glue_validation_file: Path
    clm_train_file: Path
    clm_validation_file: Path
    seq2seq_train_file: Path
    seq2seq_validation_file: Path


@dataclass(frozen=True)
class CaseSpec:
    name: str
    runner: str
    extra_args: tuple[str, ...]


@dataclass
class RunResult:
    returncode: int
    command: list[str]
    stdout_path: Path
    stderr_path: Path


CASE_SPECS: dict[str, CaseSpec] = {
    "glue_lora_adamw": CaseSpec(
        name="glue_lora_adamw",
        runner="glue",
        extra_args=(
            "--optim",
            "adamw_torch",
            "--learning_rate",
            "1e-4",
            "--adam_beta1",
            "0.9",
            "--adam_beta2",
            "0.99",
            "--adam_epsilon",
            "1e-8",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
        ),
    ),
    "glue_svdlora_adamw": CaseSpec(
        name="glue_svdlora_adamw",
        runner="glue",
        extra_args=(
            "--optim",
            "adamw_torch",
            "--learning_rate",
            "1e-4",
            "--adam_beta1",
            "0.9",
            "--adam_beta2",
            "0.99",
            "--adam_epsilon",
            "1e-8",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "svdlora",
            "--adapter_optimizer",
            "default",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
        ),
    ),
    "clm_lora_pro_adamw": CaseSpec(
        name="clm_lora_pro_adamw",
        runner="clm",
        extra_args=(
            "--optim",
            "adamw_torch",
            "--learning_rate",
            "5e-4",
            "--adam_beta1",
            "0.9",
            "--adam_beta2",
            "0.99",
            "--adam_epsilon",
            "1e-8",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "lora_pro",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
        ),
    ),
    "clm_precond_lora_sgd": CaseSpec(
        name="clm_precond_lora_sgd",
        runner="clm",
        extra_args=(
            "--optim",
            "sgd",
            "--learning_rate",
            "1e-2",
            "--momentum",
            "0.9",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "precond_lora",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--psilora_prox_reg",
            "1e-2",
        ),
    ),
    "seq2seq_lora_one_adamw": CaseSpec(
        name="seq2seq_lora_one_adamw",
        runner="seq2seq",
        extra_args=(
            "--optim",
            "adamw_torch",
            "--learning_rate",
            "1e-3",
            "--adam_beta1",
            "0.9",
            "--adam_beta2",
            "0.99",
            "--adam_epsilon",
            "1e-8",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "lora_one",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--lora_one_init_batch_size",
            "1",
            "--lora_one_init_iters",
            "2",
            "--lora_one_gamma",
            "32",
        ),
    ),
    "seq2seq_psilora_sgd": CaseSpec(
        name="seq2seq_psilora_sgd",
        runner="seq2seq",
        extra_args=(
            "--optim",
            "sgd",
            "--learning_rate",
            "5e-3",
            "--momentum",
            "0.9",
            "--weight_decay",
            "0.0",
            "--max_grad_norm",
            "1.0",
            "--adapter_method",
            "lora",
            "--adapter_optimizer",
            "psilora",
            "--lora_rank",
            "4",
            "--lora_alpha",
            "4",
            "--psilora_lookahead_iters",
            "0",
            "--psilora_prox_reg",
            "1e-2",
            "--learning_rate_for_non_lora",
            "1e-3",
        ),
    ),
    "seq2seq_scaled_psilora_sgd": CaseSpec(
        name="seq2seq_scaled_psilora_sgd",
        runner="seq2seq",
        extra_args=(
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
        ),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs current HF runner behavior for refactor parity."
    )
    parser.add_argument(
        "--baseline-ref",
        default=DEFAULT_BASELINE_REF,
        help="Git ref used for the baseline run. Defaults to HEAD.",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        help="Optional case names. Accepts either repeated values or a comma-separated list.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Directory used for generated assets, worktrees, runs, and parity_report.json.",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Keep the detached baseline worktree in addition to the generated report, runs, and assets.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help=f"Relative tolerance for numeric and tensor comparisons. Defaults to {DEFAULT_RTOL}.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help=f"Absolute tolerance for numeric and tensor comparisons. Defaults to {DEFAULT_ATOL}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed used for runner commands and deterministic environment setup. Defaults to {DEFAULT_SEED}.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    selected_cases = parse_case_selection(args.cases)

    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="hf_refactor_parity_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    report_path = work_dir / "parity_report.json"
    report: dict[str, Any] = {
        "baseline_ref": args.baseline_ref,
        "repo_root": str(repo_root),
        "work_dir": str(work_dir),
        "cases": [],
    }

    baseline_repo = work_dir / "baseline_worktree"

    try:
        assets = prepare_assets(work_dir)
        prepare_baseline_worktree(repo_root, baseline_repo, args.baseline_ref)

        env = build_runner_env(args.seed)
        runs_dir = work_dir / "runs"
        for case_name in selected_cases:
            spec = CASE_SPECS[case_name]
            case_report = run_and_compare_case(
                spec=spec,
                current_repo=repo_root,
                baseline_repo=baseline_repo,
                assets=assets,
                runs_dir=runs_dir,
                env=env,
                seed=args.seed,
                rtol=args.rtol,
                atol=args.atol,
            )
            report["cases"].append(case_report)
            write_json(report_path, finalize_report(report))

        report = finalize_report(report)
        write_json(report_path, report)
        print_summary(report)
        return 0 if report["summary"]["failed"] == 0 and report["summary"]["mismatched"] == 0 else 1
    finally:
        if not args.keep_artifacts:
            safe_remove_worktree(repo_root, baseline_repo)


def parse_case_selection(raw_cases: list[str] | None) -> list[str]:
    if not raw_cases:
        return list(CASE_SPECS.keys())

    flattened: list[str] = []
    for item in raw_cases:
        flattened.extend(part.strip() for part in item.split(",") if part.strip())

    unknown = sorted(set(flattened) - set(CASE_SPECS))
    if unknown:
        raise SystemExit(f"Unknown cases: {', '.join(unknown)}")
    return flattened


def build_runner_env(seed: int = DEFAULT_SEED) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = str(seed)
    return env


def prepare_assets(work_dir: Path) -> AssetBundle:
    assets_dir = work_dir / "assets"
    datasets_dir = assets_dir / "datasets"
    models_dir = assets_dir / "models"

    datasets_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    glue_train = datasets_dir / "glue_train.csv"
    glue_validation = datasets_dir / "glue_validation.csv"
    clm_train = datasets_dir / "clm_train.txt"
    clm_validation = datasets_dir / "clm_validation.txt"
    seq2seq_train = datasets_dir / "seq2seq_train.json"
    seq2seq_validation = datasets_dir / "seq2seq_validation.json"

    write_glue_dataset(glue_train, glue_validation)
    write_clm_dataset(clm_train, clm_validation)
    write_seq2seq_dataset(seq2seq_train, seq2seq_validation)
    create_tiny_model_assets(models_dir)

    return AssetBundle(
        glue_model_dir=models_dir / "tiny_roberta_seqcls",
        clm_model_dir=models_dir / "tiny_gpt2_clm",
        seq2seq_model_dir=models_dir / "tiny_t5_seq2seq",
        glue_train_file=glue_train,
        glue_validation_file=glue_validation,
        clm_train_file=clm_train,
        clm_validation_file=clm_validation,
        seq2seq_train_file=seq2seq_train,
        seq2seq_validation_file=seq2seq_validation,
    )


def write_glue_dataset(train_path: Path, validation_path: Path) -> None:
    rows = [
        ("sentence", "label"),
        ("a calm green apple fell from the tree", "0"),
        ("the tiny robot learned a new trick", "1"),
        ("rain covered the city before sunrise", "0"),
        ("our model checkpoint fits in a backpack", "1"),
        ("the answer hides inside the notebook margin", "0"),
        ("gradient hooks stayed stable for one more step", "1"),
        ("a short benchmark avoids startup noise", "0"),
        ("adapter weights should match exactly", "1"),
    ]
    csv_text = "\n".join(",".join(escape_csv_cell(cell) for cell in row) for row in rows) + "\n"
    train_path.write_text(csv_text, encoding="utf-8")
    validation_path.write_text(csv_text, encoding="utf-8")


def escape_csv_cell(value: str) -> str:
    if "," in value or '"' in value or "\n" in value:
        return '"' + value.replace('"', '""') + '"'
    return value


def write_clm_dataset(train_path: Path, validation_path: Path) -> None:
    text = (
        "Small language modeling corpora are enough for a one step parity check.\n"
        "The baseline and refactor should produce the same adapter update.\n"
        "Deterministic seeds and identical tiny checkpoints keep the comparison honest.\n"
        "We only need enough tokens to fill a few short blocks for training.\n"
    )
    train_path.write_text(text * 8, encoding="utf-8")
    validation_path.write_text(text * 4, encoding="utf-8")


def write_seq2seq_dataset(train_path: Path, validation_path: Path) -> None:
    records = {
        "data": [
            {
                "id": "0",
                "question": "What color is the apple?",
                "context": "The apple is green and sits beside a blue cup.",
                "answers": {"text": ["green"], "answer_start": [13]},
            },
            {
                "id": "1",
                "question": "What does the robot learn?",
                "context": "The robot learns a new trick after the final test batch.",
                "answers": {"text": ["a new trick"], "answer_start": [17]},
            },
            {
                "id": "2",
                "question": "Where is the answer hidden?",
                "context": "The answer is hidden inside the notebook margin near the title.",
                "answers": {"text": ["inside the notebook margin"], "answer_start": [21]},
            },
            {
                "id": "3",
                "question": "What should match exactly?",
                "context": "For parity, the adapter weights should match exactly across runs.",
                "answers": {"text": ["adapter weights"], "answer_start": [16]},
            },
            {
                "id": "4",
                "question": "Why is the benchmark short?",
                "context": "The benchmark is short so startup noise does not dominate the result.",
                "answers": {"text": ["startup noise does not dominate the result"], "answer_start": [27]},
            },
            {
                "id": "5",
                "question": "How many training steps do we run?",
                "context": "We run one training step because the goal is parity, not convergence.",
                "answers": {"text": ["one"], "answer_start": [7]},
            },
            {
                "id": "6",
                "question": "What keeps the comparison honest?",
                "context": "Deterministic seeds keep the comparison honest for the refactor check.",
                "answers": {"text": ["Deterministic seeds"], "answer_start": [0]},
            },
            {
                "id": "7",
                "question": "What is being compared?",
                "context": "The current tree is compared against a baseline git ref.",
                "answers": {"text": ["The current tree"], "answer_start": [0]},
            },
        ]
    }
    write_json(train_path, records)
    write_json(validation_path, records)


def create_tiny_model_assets(models_dir: Path) -> None:
    try:
        from transformers import (
            AutoTokenizer,
            GPT2Config,
            GPT2LMHeadModel,
            RobertaConfig,
            RobertaForSequenceClassification,
            T5Config,
            T5ForConditionalGeneration,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Missing runtime dependencies for model generation. Install transformers, torch, and tokenizers."
        ) from exc

    roberta_dir = models_dir / "tiny_roberta_seqcls"
    gpt2_dir = models_dir / "tiny_gpt2_clm"
    t5_dir = models_dir / "tiny_t5_seq2seq"

    def _is_ready(model_dir: Path) -> bool:
        return (
            (model_dir / "config.json").exists()
            and (model_dir / "tokenizer_config.json").exists()
        )

    if _is_ready(roberta_dir) and _is_ready(gpt2_dir) and _is_ready(t5_dir):
        return

    remake_dir(roberta_dir)
    remake_dir(gpt2_dir)
    remake_dir(t5_dir)

    roberta_tokenizer = load_base_tokenizer(AutoTokenizer, "roberta-base")
    roberta_model = RobertaForSequenceClassification(
        RobertaConfig(
            vocab_size=len(roberta_tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_labels=2,
            max_position_embeddings=128,
            pad_token_id=roberta_tokenizer.pad_token_id,
            bos_token_id=roberta_tokenizer.bos_token_id,
            eos_token_id=roberta_tokenizer.eos_token_id,
        )
    )
    roberta_model.save_pretrained(roberta_dir)
    roberta_tokenizer.save_pretrained(roberta_dir)

    gpt2_tokenizer = load_base_tokenizer(AutoTokenizer, "gpt2")
    if gpt2_tokenizer.pad_token is None:
        gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token
    gpt2_model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(gpt2_tokenizer),
            n_positions=64,
            n_ctx=64,
            n_embd=32,
            n_layer=1,
            n_head=4,
            bos_token_id=gpt2_tokenizer.bos_token_id,
            eos_token_id=gpt2_tokenizer.eos_token_id,
            pad_token_id=gpt2_tokenizer.pad_token_id,
        )
    )
    gpt2_model.save_pretrained(gpt2_dir)
    gpt2_tokenizer.save_pretrained(gpt2_dir)

    t5_tokenizer = load_base_tokenizer(AutoTokenizer, "google-t5/t5-small")
    t5_model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(t5_tokenizer),
            d_model=64,
            d_ff=128,
            d_kv=16,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=4,
            decoder_start_token_id=t5_tokenizer.pad_token_id,
            pad_token_id=t5_tokenizer.pad_token_id,
            eos_token_id=t5_tokenizer.eos_token_id,
        )
    )
    t5_model.save_pretrained(t5_dir)
    t5_tokenizer.save_pretrained(t5_dir)


def load_base_tokenizer(auto_tokenizer_cls: Any, model_id: str) -> Any:
    try:
        return auto_tokenizer_cls.from_pretrained(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer '{model_id}'. Cache it locally or allow downloading it once before running this harness."
        ) from exc


def remake_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def prepare_baseline_worktree(repo_root: Path, baseline_repo: Path, baseline_ref: str) -> None:
    safe_remove_worktree(repo_root, baseline_repo)
    baseline_repo.parent.mkdir(parents=True, exist_ok=True)
    run_subprocess(
        ["git", "worktree", "add", "--detach", str(baseline_repo), baseline_ref],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )


def safe_remove_worktree(repo_root: Path, worktree_path: Path) -> None:
    if not worktree_path.exists():
        return
    run_subprocess(
        ["git", "worktree", "remove", "--force", str(worktree_path)],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    shutil.rmtree(worktree_path, ignore_errors=True)
    run_subprocess(
        ["git", "worktree", "prune"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )


def run_and_compare_case(
    spec: CaseSpec,
    current_repo: Path,
    baseline_repo: Path,
    assets: AssetBundle,
    runs_dir: Path,
    env: dict[str, str],
    seed: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    baseline_output_dir = runs_dir / "baseline" / spec.name
    current_output_dir = runs_dir / "current" / spec.name

    remake_dir(baseline_output_dir)
    remake_dir(current_output_dir)

    baseline_command = build_case_command(spec, baseline_output_dir, assets, seed=seed)
    current_command = build_case_command(spec, current_output_dir, assets, seed=seed)

    baseline_run = execute_case(
        repo_root=baseline_repo,
        command=baseline_command,
        output_dir=baseline_output_dir,
        env=env,
    )
    current_run = execute_case(
        repo_root=current_repo,
        command=current_command,
        output_dir=current_output_dir,
        env=env,
    )

    case_report: dict[str, Any] = {
        "name": spec.name,
        "baseline_output_dir": str(baseline_output_dir),
        "current_output_dir": str(current_output_dir),
        "baseline_command": baseline_command,
        "current_command": current_command,
        "baseline_returncode": baseline_run.returncode,
        "current_returncode": current_run.returncode,
        "baseline_stdout": str(baseline_run.stdout_path),
        "baseline_stderr": str(baseline_run.stderr_path),
        "current_stdout": str(current_run.stdout_path),
        "current_stderr": str(current_run.stderr_path),
        "differences": [],
        "status": "matched",
    }

    if baseline_run.returncode != 0 or current_run.returncode != 0:
        case_report["status"] = "run_failed"
        if baseline_run.returncode != 0:
            case_report["differences"].append(
                f"Baseline run failed with return code {baseline_run.returncode}."
            )
        if current_run.returncode != 0:
            case_report["differences"].append(
                f"Current run failed with return code {current_run.returncode}."
            )
        return case_report

    differences = compare_case_outputs(
        baseline_output_dir=baseline_output_dir,
        current_output_dir=current_output_dir,
        rtol=rtol,
        atol=atol,
    )
    case_report["differences"] = differences
    if differences:
        case_report["status"] = "mismatch"
    return case_report


def build_case_command(
    spec: CaseSpec,
    output_dir: Path,
    assets: AssetBundle,
    *,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    if spec.runner == "glue":
        command = build_glue_command(output_dir, assets, seed=seed)
    elif spec.runner == "clm":
        command = build_clm_command(output_dir, assets, seed=seed)
    elif spec.runner == "seq2seq":
        command = build_seq2seq_command(output_dir, assets, seed=seed)
    else:
        raise ValueError(f"Unsupported runner '{spec.runner}'.")
    command.extend(spec.extra_args)
    return command


def build_glue_command(output_dir: Path, assets: AssetBundle, *, seed: int = DEFAULT_SEED) -> list[str]:
    return [
        sys.executable,
        "src/run_glue.py",
        "--model_name_or_path",
        str(assets.glue_model_dir),
        "--train_file",
        str(assets.glue_train_file),
        "--validation_file",
        str(assets.glue_validation_file),
        "--target_modules",
        "query,value",
        "--do_train",
        "--max_steps",
        "1",
        "--max_train_samples",
        "8",
        "--per_device_train_batch_size",
        "2",
        "--max_seq_length",
        "32",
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
        str(seed),
        "--output_dir",
        str(output_dir),
    ]


def build_clm_command(output_dir: Path, assets: AssetBundle, *, seed: int = DEFAULT_SEED) -> list[str]:
    return [
        sys.executable,
        "src/run_clm.py",
        "--model_name_or_path",
        str(assets.clm_model_dir),
        "--train_file",
        str(assets.clm_train_file),
        "--validation_file",
        str(assets.clm_validation_file),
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
        str(seed),
        "--output_dir",
        str(output_dir),
    ]


def build_seq2seq_command(output_dir: Path, assets: AssetBundle, *, seed: int = DEFAULT_SEED) -> list[str]:
    return [
        sys.executable,
        "src/run_seq2seq_qa.py",
        "--model_name_or_path",
        str(assets.seq2seq_model_dir),
        "--train_file",
        str(assets.seq2seq_train_file),
        "--validation_file",
        str(assets.seq2seq_validation_file),
        "--target_modules",
        "q,v",
        "--context_column",
        "context",
        "--question_column",
        "question",
        "--answer_column",
        "answers",
        "--do_train",
        "--max_steps",
        "1",
        "--max_train_samples",
        "8",
        "--per_device_train_batch_size",
        "1",
        "--max_seq_length",
        "32",
        "--max_answer_length",
        "8",
        "--doc_stride",
        "8",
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
        str(seed),
        "--output_dir",
        str(output_dir),
    ]


def execute_case(
    repo_root: Path,
    command: list[str],
    output_dir: Path,
    env: dict[str, str],
) -> RunResult:
    stdout_path = output_dir / "stdout.log"
    stderr_path = output_dir / "stderr.log"
    completed = run_subprocess(
        command,
        cwd=repo_root,
        env=env,
        capture_output=True,
        check=False,
    )
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    return RunResult(
        returncode=completed.returncode,
        command=command,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )


def compare_case_outputs(
    baseline_output_dir: Path,
    current_output_dir: Path,
    rtol: float,
    atol: float,
) -> list[str]:
    differences: list[str] = []

    compare_json_with_tolerance(
        baseline_output_dir / "train_results.json",
        current_output_dir / "train_results.json",
        differences,
        prefix="train_results",
        left_transform=clean_runtime_metrics,
        right_transform=clean_runtime_metrics,
        rtol=rtol,
        atol=atol,
    )

    compare_json_with_tolerance(
        baseline_output_dir / "trainer_state.json",
        current_output_dir / "trainer_state.json",
        differences,
        prefix="trainer_state",
        left_transform=project_trainer_state,
        right_transform=project_trainer_state,
        rtol=rtol,
        atol=atol,
    )

    compare_config_files(baseline_output_dir, current_output_dir, differences)
    compare_weight_files(baseline_output_dir, current_output_dir, differences, rtol=rtol, atol=atol)
    return differences


def compare_json_with_tolerance(
    left_path: Path,
    right_path: Path,
    differences: list[str],
    prefix: str,
    left_transform: Any,
    right_transform: Any,
    rtol: float,
    atol: float,
) -> None:
    if not left_path.exists():
        differences.append(f"{prefix}: missing baseline file '{left_path.name}'.")
        return
    if not right_path.exists():
        differences.append(f"{prefix}: missing current file '{right_path.name}'.")
        return

    left_value = left_transform(load_json(left_path))
    right_value = right_transform(load_json(right_path))
    compare_structures(left_value, right_value, differences, prefix, rtol=rtol, atol=atol)


def compare_config_files(
    baseline_output_dir: Path,
    current_output_dir: Path,
    differences: list[str],
) -> None:
    for file_name in CONFIG_FILE_NAMES:
        baseline_path = baseline_output_dir / file_name
        current_path = current_output_dir / file_name
        if not baseline_path.exists() and not current_path.exists():
            continue
        if not baseline_path.exists():
            differences.append(f"config:{file_name}: missing baseline file.")
            continue
        if not current_path.exists():
            differences.append(f"config:{file_name}: missing current file.")
            continue
        baseline_json = load_json(baseline_path)
        current_json = load_json(current_path)
        if baseline_json != current_json:
            differences.append(f"config:{file_name}: JSON content differs.")


def compare_weight_files(
    baseline_output_dir: Path,
    current_output_dir: Path,
    differences: list[str],
    rtol: float,
    atol: float,
) -> None:
    found_weight = False
    for file_name in WEIGHT_FILE_NAMES:
        baseline_path = baseline_output_dir / file_name
        current_path = current_output_dir / file_name
        if not baseline_path.exists() and not current_path.exists():
            continue
        found_weight = True
        if not baseline_path.exists():
            differences.append(f"weights:{file_name}: missing baseline file.")
            continue
        if not current_path.exists():
            differences.append(f"weights:{file_name}: missing current file.")
            continue
        compare_state_dict_files(
            baseline_path=baseline_path,
            current_path=current_path,
            differences=differences,
            rtol=rtol,
            atol=atol,
        )
    if not found_weight:
        differences.append("weights: no model or adapter weight file found in either output directory.")


def compare_state_dict_files(
    baseline_path: Path,
    current_path: Path,
    differences: list[str],
    rtol: float,
    atol: float,
) -> None:
    baseline_state = load_state_dict(baseline_path)
    current_state = load_state_dict(current_path)

    baseline_keys = set(baseline_state)
    current_keys = set(current_state)
    if baseline_keys != current_keys:
        missing_from_current = sorted(baseline_keys - current_keys)
        missing_from_baseline = sorted(current_keys - baseline_keys)
        if missing_from_current:
            differences.append(
                f"weights:{baseline_path.name}: keys missing from current: {', '.join(missing_from_current[:10])}"
            )
        if missing_from_baseline:
            differences.append(
                f"weights:{baseline_path.name}: keys missing from baseline: {', '.join(missing_from_baseline[:10])}"
            )
        return

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Missing torch dependency required for weight comparison.") from exc

    for key in sorted(baseline_state):
        left_value = baseline_state[key]
        right_value = current_state[key]
        if torch.is_tensor(left_value) and torch.is_tensor(right_value):
            if left_value.shape != right_value.shape:
                differences.append(
                    f"weights:{baseline_path.name}:{key}: shape mismatch {tuple(left_value.shape)} != {tuple(right_value.shape)}"
                )
                continue
            if left_value.dtype != right_value.dtype:
                differences.append(
                    f"weights:{baseline_path.name}:{key}: dtype mismatch {left_value.dtype} != {right_value.dtype}"
                )
                continue
            try:
                torch.testing.assert_close(
                    left_value.cpu(),
                    right_value.cpu(),
                    rtol=rtol,
                    atol=atol,
                    check_device=False,
                )
            except AssertionError as exc:
                differences.append(f"weights:{baseline_path.name}:{key}: {exc}")
        elif left_value != right_value:
            differences.append(f"weights:{baseline_path.name}:{key}: non-tensor value differs.")


def clean_runtime_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if not should_ignore_runtime_key(key)}


def project_trainer_state(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "global_step": payload.get("global_step"),
        "epoch": payload.get("epoch"),
        "log_history": [clean_runtime_metrics(item) for item in payload.get("log_history", [])],
    }


def should_ignore_runtime_key(key: str) -> bool:
    return key in RUNTIME_KEYS or any(key.endswith(suffix) for suffix in RUNTIME_KEY_SUFFIXES)


def compare_structures(
    left: Any,
    right: Any,
    differences: list[str],
    prefix: str,
    rtol: float,
    atol: float,
) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        left_keys = set(left)
        right_keys = set(right)
        if left_keys != right_keys:
            missing_left = sorted(right_keys - left_keys)
            missing_right = sorted(left_keys - right_keys)
            if missing_left:
                differences.append(f"{prefix}: missing baseline keys: {', '.join(missing_left)}")
            if missing_right:
                differences.append(f"{prefix}: missing current keys: {', '.join(missing_right)}")
            return
        for key in sorted(left):
            compare_structures(left[key], right[key], differences, f"{prefix}.{key}", rtol, atol)
        return

    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            differences.append(f"{prefix}: list length differs ({len(left)} != {len(right)}).")
            return
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            compare_structures(left_item, right_item, differences, f"{prefix}[{index}]", rtol, atol)
        return

    if is_numeric(left) and is_numeric(right):
        if not values_close(float(left), float(right), rtol=rtol, atol=atol):
            differences.append(f"{prefix}: {left!r} != {right!r}")
        return

    if left != right:
        differences.append(f"{prefix}: {left!r} != {right!r}")


def is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_close(left: float, right: float, rtol: float, atol: float) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    if math.isinf(left) or math.isinf(right):
        return left == right
    return abs(left - right) <= atol + rtol * max(abs(left), abs(right))


def load_state_dict(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("Missing safetensors dependency required for weight comparison.") from exc
        return load_file(str(path), device="cpu")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Missing torch dependency required for weight comparison.") from exc

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def finalize_report(report: dict[str, Any]) -> dict[str, Any]:
    cases = report.get("cases", [])
    matched = sum(case.get("status") == "matched" for case in cases)
    mismatched = sum(case.get("status") == "mismatch" for case in cases)
    failed = sum(case.get("status") == "run_failed" for case in cases)
    report["summary"] = {
        "total": len(cases),
        "matched": matched,
        "mismatched": mismatched,
        "failed": failed,
    }
    return report


def print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print(
        f"Parity summary: matched={summary['matched']} mismatched={summary['mismatched']} failed={summary['failed']} total={summary['total']}"
    )
    for case in report["cases"]:
        print(f"[{case['status']}] {case['name']}")
        for difference in case.get("differences", []):
            print(f"  - {difference}")
    print(f"Report: {report['work_dir']}/parity_report.json")


def run_subprocess(
    command: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=capture_output,
        check=check,
    )


if __name__ == "__main__":
    raise SystemExit(main())
