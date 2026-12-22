"""Test configuration loading"""

from pathlib import Path

import pytest
import yaml

from casanovo.config import Config


def test_default():
    """Test that loading the default works"""
    config = Config()
    assert config.random_seed == 454
    assert config["random_seed"] == 454
    assert config.accelerator == "auto"
    assert config.file == "default"


@pytest.mark.parametrize(
    "config_file",
    sorted((Path(__file__).parents[2] / "casanovo").glob("config*.yaml")),
    ids=lambda path: path.name,
)
def test_shipped_configs(config_file):
    """Every config shipped with Casanovo loads and its tokens parse."""
    from depthcharge.tokenizers import PeptideTokenizer

    config = Config(config_file)
    tokenizer = PeptideTokenizer(residues=config.residues)
    # A token the ProForma parser rejects would crash any decode that
    # predicts it.
    for token in config.residues:
        peptide = f"{token}G" if token.endswith("-") else token
        tokenizer.tokenize([peptide])


def test_config_yaml_reads_use_utf8(monkeypatch, tiny_config):
    real_open = Path.open

    def _utf8_guarded_open(self, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if (
            "r" in mode
            and "b" not in mode
            and self.suffix in {".yaml", ".yml"}
        ):
            assert kwargs.get("encoding") == "utf-8"
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _utf8_guarded_open)

    Config(tiny_config)


def test_override(tmp_path, tiny_config):
    for content in ("", "null", "~"):
        filename = tmp_path / "config_empty.yml"
        filename.write_text(content, encoding="utf-8")

        with pytest.raises(KeyError, match="Missing expected config option"):
            Config(str(filename))

    for content in ("[]", "false", "0", "''"):
        filename = tmp_path / "config_list.yml"
        filename.write_text(content, encoding="utf-8")

        with pytest.raises(TypeError, match="must define a mapping"):
            Config(str(filename))

    # Test expected config option is missing.
    filename = str(tmp_path / "config_missing.yml")
    with (
        open(tiny_config, "r", encoding="utf-8") as f_in,
        open(filename, "w", encoding="utf-8") as f_out,
    ):
        cfg = yaml.safe_load(f_in)
        # Remove config option.
        del cfg["random_seed"]
        yaml.safe_dump(cfg, f_out)

    with pytest.raises(KeyError):
        Config(filename)

    # Test invalid config option is present.
    filename = str(tmp_path / "config_invalid.yml")
    with (
        open(tiny_config, "r", encoding="utf-8") as f_in,
        open(filename, "w", encoding="utf-8") as f_out,
    ):
        cfg = yaml.safe_load(f_in)
        # Insert invalid config option.
        cfg["random_seed_"] = 354
        yaml.safe_dump(cfg, f_out)

    with pytest.raises(KeyError):
        Config(filename)


def test_deprecated(tmp_path, tiny_config):
    filename = str(tmp_path / "config_deprecated.yml")
    with (
        open(tiny_config, "r", encoding="utf-8") as f_in,
        open(filename, "w", encoding="utf-8") as f_out,
    ):
        cfg = yaml.safe_load(f_in)
        # Insert remapped deprecated config option.
        cfg["max_iters"] = 1
        yaml.safe_dump(cfg, f_out)

    with pytest.warns(DeprecationWarning):
        Config(filename)

    with (
        open(tiny_config, "r", encoding="utf-8") as f_in,
        open(filename, "w", encoding="utf-8") as f_out,
    ):
        cfg = yaml.safe_load(f_in)
        # Insert non-remapped deprecated config option.
        cfg["save_top_k"] = 5
        yaml.safe_dump(cfg, f_out)

    with pytest.warns(DeprecationWarning):
        Config(filename)

    with (
        open(tiny_config, "r", encoding="utf-8") as f_in,
        open(filename, "w", encoding="utf-8") as f_out,
    ):
        cfg = yaml.safe_load(f_in)
        # A pre-CTC config still sets label smoothing and beams.
        cfg["train_label_smoothing"] = 0.01
        cfg["n_beams"] = 5
        yaml.safe_dump(cfg, f_out)

    with (
        pytest.warns(DeprecationWarning, match="train_label_smoothing"),
        pytest.warns(DeprecationWarning, match="n_beams"),
    ):
        config = Config(filename)
    assert "train_label_smoothing" not in config._params
    assert "n_beams" not in config._params


def test_val_check_interval(tmp_path, tiny_config):
    """val_check_interval accepts an int or a float in [0, 1]."""

    def _write(value):
        filename = str(tmp_path / "config_vci.yml")
        with (
            open(tiny_config, "r", encoding="utf-8") as f_in,
            open(filename, "w", encoding="utf-8") as f_out,
        ):
            cfg = yaml.safe_load(f_in)
            cfg["val_check_interval"] = value
            yaml.safe_dump(cfg, f_out)
        return filename

    config = Config(_write(50))
    assert config.val_check_interval == 50
    assert isinstance(config.val_check_interval, int)

    config = Config(_write(0.25))
    assert config.val_check_interval == 0.25
    assert isinstance(config.val_check_interval, float)

    assert Config().val_check_interval == 50_000
    assert Config(_write(0.0)).val_check_interval == 0.0

    for bad in (1.5, 0, True):
        with pytest.raises(TypeError, match="val_check_interval"):
            Config(_write(bad))


def test_bad_ranges(tmp_path, tiny_config):
    """Reversed isotope ranges and nonpositive frame counts are rejected."""

    def _write(**values):
        filename = str(tmp_path / "config_ranges.yml")
        with (
            open(tiny_config, "r", encoding="utf-8") as f_in,
            open(filename, "w", encoding="utf-8") as f_out,
        ):
            cfg = yaml.safe_load(f_in)
            cfg.update(values)
            yaml.safe_dump(cfg, f_out)
        return filename

    assert Config(_write(isotope_error_range=[1, 1])).isotope_error_range == (
        1,
        1,
    )
    with pytest.raises(ValueError, match="isotope_error_range"):
        Config(_write(isotope_error_range=[3, 0]))
    with pytest.raises(ValueError, match="must be positive"):
        Config(_write(decoder_frames=-1, max_peptide_len=-1))
    with pytest.raises(ValueError, match="inter_ctc_weight"):
        Config(_write(inter_ctc_weight=2.0))
    with pytest.raises(ValueError, match="below max_peptide_len"):
        Config(_write(decoder_frames=10, max_peptide_len=20))
