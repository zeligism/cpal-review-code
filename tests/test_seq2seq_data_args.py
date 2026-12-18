
import pytest

pytest.importorskip("datasets")
pytest.importorskip("evaluate")
run_seq2seq_qa = pytest.importorskip("run_seq2seq_qa", exc_type=ImportError)


DataTrainingArguments = run_seq2seq_qa.DataTrainingArguments


def test_seq2seq_data_args_new_fields_default_values() -> None:
    args = DataTrainingArguments(dataset_name="squad")
    assert args.return_overflowing_tokens is True
    assert args.no_answer_text == ""


def test_seq2seq_data_args_new_fields_allow_overrides() -> None:
    args = DataTrainingArguments(
        dataset_name="squad",
        return_overflowing_tokens=False,
        no_answer_text="[NO_ANSWER]",
    )
    assert args.return_overflowing_tokens is False
    assert args.no_answer_text == "[NO_ANSWER]"
