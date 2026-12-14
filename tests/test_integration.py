import functools
import subprocess
from pathlib import Path

import pandas as pd
import pyteomics.mztab
import pytest
import yaml
from click.testing import CliRunner

from casanovo import casanovo
from casanovo import cascadia

TEST_DIR = Path(__file__).resolve().parent


def test_train_and_run_cascadia(
    mzml_small_ms1,
    tsv_small_ms1,
    tiny_config,
    tmp_path,
    mzml_small_ms2,
    tsv_small_ms2,
):
    run = functools.partial(
        CliRunner().invoke, cascadia.main, catch_exceptions=False
    )

    pretrain_args = [
        "train",
        str(mzml_small_ms2),
        "--validation_peak_path",
        str(mzml_small_ms2),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        "pretrain",
        "--train_annotation_path",
        str(tsv_small_ms2),
        "--validation_annotation_path",
        str(tsv_small_ms2),
        "--pretrain",
    ]

    result = run(pretrain_args)

    pretrain_model = tmp_path / "pretrain.epoch=29-step=120.ckpt"
    pretrain_best_model = tmp_path / "pretrain.best.ckpt"

    assert (
        result.exit_code == 0
    ), f"Pretraining CLI failed (exit={result.exit_code}):\n{result.output}"

    assert pretrain_model.exists()
    assert pretrain_best_model.exists()

    pretrain_output_rootname = "pretrain_test"
    pretrain_output_filename = (
        tmp_path / pretrain_output_rootname
    ).with_suffix(".mztab")

    pretrain_predict_args = [
        "sequence",
        "--model",
        str(pretrain_model),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        pretrain_output_rootname,
        str(mzml_small_ms2),
    ]

    result = run(pretrain_predict_args)

    print("\n=== Contents of tmp_path ===")
    for path in sorted(tmp_path.rglob("*")):
        if path.is_file():
            print(path.relative_to(tmp_path))
    print("=========================\n")

    assert (
        result.exit_code == 0
    ), f"Pretrained prediction failed:\n{result.output}"
    assert pretrain_output_filename.is_file()

    # Fine-tune the pretrained model on DIA data.
    with tiny_config.open("r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    original_max_epochs = config_data.get("max_epochs")

    try:
        # Increase max_epochs so fine-tuning trains for additional epochs.
        if original_max_epochs is not None:
            config_data["max_epochs"] = original_max_epochs + 10
        else:
            config_data["max_epochs"] = 10

        with tiny_config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f, sort_keys=False)

        finetune_args = [
            "train",
            str(mzml_small_ms1),
            "--validation_peak_path",
            str(mzml_small_ms1),
            "--validation_peak_path",
            str(mzml_small_ms1),
            "--config",
            tiny_config,
            "--output_dir",
            str(tmp_path),
            "--output_root",
            "finetune",
            "--train_annotation_path",
            str(tsv_small_ms1),
            "--validation_annotation_path",
            str(tsv_small_ms1),
            "--model",
            str(pretrain_model),
            "--load_all_states",
        ]

        result = run(finetune_args)

        finetune_best_model = tmp_path / "finetune.best.ckpt"

        assert (
            result.exit_code == 0
        ), f"Fine-tuning CLI failed (exit={result.exit_code}):\n{result.output}"

        assert finetune_best_model.exists()

    finally:
        # Restore the original config regardless of whether the test passes.
        if original_max_epochs is None:
            config_data.pop("max_epochs", None)
        else:
            config_data["max_epochs"] = original_max_epochs

        with tiny_config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f, sort_keys=False)

    finetune_output_rootname = "finetune_test"
    finetune_output_filename = (
        tmp_path / finetune_output_rootname
    ).with_suffix(".mztab")

    finetune_predict_args = [
        "sequence",
        "--model",
        str(finetune_best_model),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        finetune_output_rootname,
        str(mzml_small_ms1),
    ]

    result = run(finetune_predict_args)

    assert (
        result.exit_code == 0
    ), f"Fine-tuned prediction failed:\n{result.output}"
    assert finetune_output_filename.is_file()


def test_auxilliary_cli_cascadia(tmp_path, monkeypatch):
    """Test the secondary CLI commands."""
    run = functools.partial(
        CliRunner().invoke, cascadia.main, catch_exceptions=False
    )

    monkeypatch.chdir(tmp_path)
    run("configure")
    assert Path("casanovo.yaml").exists()

    run(["configure", "-o", "test.yaml"])
    assert Path("test.yaml").exists()

    with pytest.raises(FileExistsError):
        run(["configure", "-o", "test.yaml"])

    res = run("version")
    assert res.output


def test_train_and_run(
    mgf_small,
    mzml_small,
    tiny_config,
    tiny_config_db,
    tmp_path,
    monkeypatch,
    mgf_medium,
    tiny_fasta_file,
):
    # We can use this to explicitly test different versions.
    monkeypatch.setattr(casanovo, "__version__", "3.0.1")

    # Run a command.
    run = functools.partial(
        CliRunner().invoke, casanovo.main, catch_exceptions=False
    )

    # Run Casanovo to train a tiny model.
    train_args = [
        "train",
        str(mgf_small),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        "train",
    ]

    result = run(train_args)
    model_file = tmp_path / "train.epoch=29-step=30.ckpt"
    best_model = tmp_path / "train.best.ckpt"
    assert result.exit_code == 0
    assert model_file.exists()
    assert best_model.exists()

    # Resume training from previous checkpoint.
    with tiny_config.open("r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    original_max_epochs = config_data.get("max_epochs")

    try:
        # max_epochs needs to be increased to train further.
        if original_max_epochs is not None:
            config_data["max_epochs"] = original_max_epochs + 10
        else:
            config_data["max_epochs"] = 10
        with tiny_config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f, sort_keys=False)

        train_args = [
            "train",
            str(mgf_small),
            "--config",
            tiny_config,
            "--output_dir",
            str(tmp_path),
            "--output_root",
            "train_resuming",
            "--model",
            str(model_file),
            "--load_all_states",
        ]

        result = run(train_args)
        best_model = tmp_path / "train_resuming.best.ckpt"
        assert result.exit_code == 0
        assert best_model.exists()
    finally:
        if original_max_epochs is None:
            config_data.pop("max_epochs", None)
        else:
            config_data["max_epochs"] = original_max_epochs

        with tiny_config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f, sort_keys=False)

    # Run Casanovo in de novo prediction mode.
    output_rootname = "test"
    output_filename = (tmp_path / output_rootname).with_suffix(".mztab")
    predict_args = [
        "sequence",
        "--model",
        str(model_file),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        output_rootname,
        str(mgf_small),
        str(mzml_small),
    ]

    result = run(predict_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    with pytest.raises(FileExistsError):
        result = run(predict_args)

    force_predict_args = predict_args.copy()
    force_predict_args.insert(1, "--force_overwrite")
    result = run(force_predict_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    # Verify that the output file is correct.
    mztab = pyteomics.mztab.MzTab(str(output_filename))
    # Verify that both input peak files are listed in the metadata.
    for i, filename in enumerate(["small.mgf", "small.mzml"], 1):
        assert f"ms_run[{i}]-location" in mztab.metadata
        assert mztab.metadata[f"ms_run[{i}]-location"].endswith(filename)

    # Verify that the spectrum predictions are correct and indexed
    # according to the peak input file type.
    psms = mztab.spectrum_match_table
    assert psms.loc[1, "sequence"] == "LESLLEK"
    assert psms.loc[1, "spectra_ref"] == "ms_run[1]:index=0"
    assert psms.loc[2, "sequence"] == "PEPTLDEK"
    assert psms.loc[2, "spectra_ref"] == "ms_run[1]:index=1"
    assert psms.loc[3, "sequence"] == "PEPTLDEK"
    assert (
        psms.loc[3, "spectra_ref"]
        == "ms_run[2]:merged=11 frame=12 scanStart=763 scanEnd=787"
    )
    assert psms.loc[4, "sequence"] == "LESLLEK"
    assert psms.loc[4, "spectra_ref"] == "ms_run[2]:scan=17"

    # Run Casanovo in de novo evaluation mode.
    output_rootname = "test-eval"
    output_filename = (tmp_path / output_rootname).with_suffix(".mztab")
    eval_args = [
        "sequence",
        "--model",
        str(model_file),
        "--config",
        tiny_config,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        output_rootname,
        str(mgf_small),
        "--evaluate",
    ]

    result = run(eval_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    with pytest.raises(FileExistsError):
        result = run(eval_args)

    force_eval_args = eval_args.copy()
    force_eval_args.insert(1, "--force_overwrite")
    result = run(force_eval_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    # Verify that the output file is correct.
    mztab = pyteomics.mztab.MzTab(str(output_filename))
    filename = "small.mgf"
    # Verify that the input annotated peak file is listed in the metadata.
    assert "ms_run[1]-location" in mztab.metadata
    assert mztab.metadata["ms_run[1]-location"].endswith(filename)

    # Verify that the spectrum predictions are correct and indexed
    # according to the peak input file type.
    psms = mztab.spectrum_match_table
    assert psms.loc[1, "sequence"] == "LESLLEK"
    assert psms.loc[1, "spectra_ref"] == "ms_run[1]:index=0"
    assert psms.loc[2, "sequence"] == "PEPTLDEK"
    assert psms.loc[2, "spectra_ref"] == "ms_run[1]:index=1"

    # Validate the mzTab output file.
    validate_args = [
        "java",
        "-jar",
        f"{TEST_DIR}/jmzTabValidator.jar",
        "--check",
        f"inFile={output_filename}",
    ]

    validate_result = subprocess.run(
        validate_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert validate_result.returncode == 0
    assert not any(
        [
            line.startswith("[Error-")
            for line in validate_result.stdout.splitlines()
        ]
    )

    assert output_filename.is_file()

    # Run Casanovo in database prediction mode.
    output_rootname = "db"
    output_filename = (tmp_path / output_rootname).with_suffix(".mztab")
    output_db_file = (tmp_path / output_rootname).with_suffix(".tsv")

    # Keep tokenizer settings compatible with the trained checkpoint.
    with tiny_config_db.open("r", encoding="utf-8") as f:
        db_config_data = yaml.safe_load(f)
    db_config_data["replace_isoleucine_with_leucine"] = True
    with tiny_config_db.open("w", encoding="utf-8") as f:
        yaml.safe_dump(db_config_data, f, sort_keys=False)

    search_args = [
        "db-search",
        "--model",
        str(model_file),
        "--config",
        tiny_config_db,
        "--output_dir",
        str(tmp_path),
        "--output_root",
        output_rootname,
        "--export",
        str(mgf_medium),
        str(tiny_fasta_file),
    ]

    result = run(search_args)

    assert result.exit_code == 0
    assert output_filename.exists()
    assert output_db_file.exists()

    with pytest.raises(FileExistsError):
        result = run(search_args)

    force_search_args = search_args.copy()
    force_search_args.insert(1, "--force_overwrite")
    result = run(force_search_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    # Verify that the output file is correct.
    mztab = pyteomics.mztab.MzTab(str(output_filename))

    psms = mztab.spectrum_match_table
    assert list(psms.sequence) == [
        "ATSIPAR",
        "VTLSCR",
        "LLIYGASTR",
        "EIVMTQSPPTLSLSPGER",
        "MEAPAQLLFLLLLWLPDTTR",
        "ASQSVSSSYLTWYQQKPGQAPR",
        "FSGSGSGTDFTLTISSLQPEDFAVYYCQQDYNLP",
    ]

    mods = psms["modifications"]
    expected_mods = [
        None,
        "5-Carbamidomethyl (C):UNIMOD:4",
        None,
        None,
        None,
        None,
        "27-Carbamidomethyl (C):UNIMOD:4",
    ]
    for actual, expected in zip(mods, expected_mods, strict=True):
        if expected is None:
            assert pd.isna(actual)
        else:
            assert actual == expected

    # Validate the mzTab output file.
    validate_args = [
        "java",
        "-jar",
        f"{TEST_DIR}/jmzTabValidator.jar",
        "--check",
        f"inFile={output_filename}",
    ]

    validate_result = subprocess.run(
        validate_args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert validate_result.returncode == 0
    assert not any(
        [
            line.startswith("[Error-")
            for line in validate_result.stdout.splitlines()
        ]
    )


def test_auxilliary_cli(tmp_path, mgf_small, monkeypatch):
    """Test the secondary CLI commands."""
    run = functools.partial(
        CliRunner().invoke, casanovo.main, catch_exceptions=False
    )

    monkeypatch.chdir(tmp_path)
    run("configure")
    assert Path("casanovo.yaml").exists()

    run(["configure", "-o", "test.yaml"])
    assert Path("test.yaml").exists()

    with pytest.raises(FileExistsError):
        run(["configure", "-o", "test.yaml"])

    with (
        open("casanovo.yaml", encoding="utf-8") as f_in,
        open("small.yaml", "w", encoding="utf-8") as f_out,
    ):
        config = yaml.safe_load(f_in)
        config["max_epochs"] = 1
        config["n_layers"] = 1
        yaml.dump(config, f_out)

    train_args = [
        "train",
        "--validation_peak_path",
        str(mgf_small),
        "--config",
        "small.yaml",
        "--output_dir",
        str(tmp_path),
        "--output_root",
        "train",
        str(mgf_small),
    ]

    result = run(train_args)
    assert result.exit_code == 0

    res = run("version")
    assert res.output
