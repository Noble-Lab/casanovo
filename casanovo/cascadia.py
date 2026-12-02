import datetime
import functools
import hashlib
import logging
import os
import re
import shutil
import sys
import time
import urllib.parse
import warnings
from pathlib import Path
from typing import Optional, Tuple, List

import appdirs
import github
import requests
import rich_click as click
import tqdm

from . import __version__, utils
from .config import Config
from .denovo import ModelRunner
from .shared_loading import (
    _SharedFileIOParams,
    _SharedParams,
    _is_valid_model,
    _setup_output,
    setup_model,
)

logger = logging.getLogger(__name__)

click.rich_click.USE_MARKDOWN = True
click.rich_click.STYLE_HELPTEXT = ""
click.rich_click.SHOW_ARGUMENTS = True

_CKPT_CASCADIA = re.compile(
    r"^cascadia_([a-z0-9][a-z0-9-]*)_v([0-9]+)-([0-9]+)-([0-9]+)\.ckpt$"
)


@click.group(context_settings=dict(help_option_names=["-h", "--help"]))
def main() -> None:
    """
    Cascadia
    ========
    Cascadia is a state-of-the-art deep learning tool designed for de
    novo peptide sequencing with DIA data. Powered by a transformer
    neural network, Cascadia "translates" peaks in MS/MS spectra into
    amino acid sequences.

    Links:

    - Documentation: https://cascadia.readthedocs.io/en/latest/index.html
    - Official code repository: https://github.com/Noble-Lab/cascadia

    If you use Cascadia in your work, please cite:
    - Sanders, Justin, et al.
    ‘A Transformer Model for de Novo Sequencing of
    Data-Independent Acquisition Mass Spectrometry Data’. bioRxiv, Cold Spring
    Harbor Laboratory, 2024, [https://doi.org/10.1101/2024.06.03.597251]().
    """
    return


@main.command(cls=_SharedParams)
@click.argument(
    "train_peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--train_annotation_path",
    help="""
    Annotation TSV for the training peak files (columns: filename, sequence,
    charge, precursor_mz, retention_time). Only the rows in this file are
    used to build training examples.
    """,
    required=True,
    multiple=False,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "-p",
    "--validation_peak_path",
    help="""
    An annotated mzML file for validation, like from MassIVE-KB. Use this
    option multiple times to specify multiple files. Loss from these files
    contributes to the aggregate valid_CELoss used for checkpoint selection.
    """,
    required=False,
    multiple=True,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--validation_annotation_path",
    help="""
    Annotation TSV for the validation peak files.
    Required when validation files need a TSV for their
    labels (e.g. DIA). Keep it separate from the training TSV so validation
    peptides never appear in training examples, even when the same mzML
    files are used for both. This is a user responsibility.
    """,
    required=False,
    multiple=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "-t",
    "--tracking_peak_path",
    help="""
    An annotated mzML file used to monitor validation loss during training
    without influencing checkpoint selection (useful for detecting
    catastrophic forgetting). Use this option multiple times to specify
    multiple files.
    """,
    required=False,
    multiple=True,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--tracking_annotation_path",
    help="""
    Annotation TSV for the tracking peak files.
    Only used for tracking files that need a TSV for
    their labels.
    """,
    required=False,
    multiple=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--load_all_states",
    help="""
    Flag to indicate whether all states are loaded when re-starting 
    training, or only the weights. Defaults to False.
    """,
    required=False,
    default=False,
    is_flag=True,
)
@click.option(
    "--pretrain",
    help="""
    Flag to indicate whether we are pretraining.
    """,
    required=False,
    default=False,
    is_flag=True,
)
def train(
    train_peak_path: Tuple[str],
    validation_peak_path: Optional[Tuple[str]],
    tracking_peak_path: Optional[Tuple[str]],
    train_annotation_path: Optional[str],
    validation_annotation_path: Optional[str],
    tracking_annotation_path: Optional[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    load_all_states: bool,
    pretrain: bool,
) -> None:
    """Train a Cascadia model on your own DIA data.

    TRAIN_PEAK_PATH must be one or more mzML files. Peptide annotations
    are read from the TSV file given by annotation paths with
    the associated files.
    """

    _is_valid_model(model, load_all_states)

    output_path, output_root_name = _setup_output(
        output_dir, output_root, force_overwrite, verbosity, "cascadia"
    )

    start_time = time.time()
    utils.log_system_info(model="Cascadia", version=__version__)

    config, model = setup_model(
        model,
        config,
        output_path,
        output_root_name,
        True,
        _CKPT_CASCADIA,
        __version__,
    )

    with ModelRunner(
        config,
        model,
        output_path,
        output_root_name if output_root is not None else None,
        not force_overwrite,
        pretrain,
        casanovo=False,
    ) as runner:
        logger.info("Training a model from:")
        for peak_file in train_peak_path:
            logger.info("  %s", peak_file)

        if len(validation_peak_path) == 0:
            validation_peak_path = train_peak_path

        if validation_annotation_path is None:
            validation_annotation_path = train_annotation_path

        logger.info("Using the following validation files:")
        for peak_file in validation_peak_path:
            logger.info("  %s", peak_file)

        if tracking_peak_path:
            logger.info("Using the following tracking-only validation files:")
            for peak_file in tracking_peak_path:
                logger.info("  %s", peak_file)

        if train_annotation_path:
            logger.info("Using the following training annotation file:")
            logger.info("  %s", train_annotation_path)

        if validation_annotation_path:
            logger.info("Using the following validation annotation file:")
            logger.info("  %s", validation_annotation_path)

        runner.train(
            train_peak_path,
            validation_peak_path,
            model if load_all_states else None,
            tracking_peak_path,
            train_annotation_path=train_annotation_path,
            validation_annotation_path=validation_annotation_path,
            tracking_annotation_path=tracking_annotation_path,
        )

        utils.log_run_report(start_time=start_time, end_time=time.time())


@main.command(cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
def sequence(
    peak_path: Tuple[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
) -> None:
    output_path, output_root_name = _setup_output(
        output_dir, output_root, force_overwrite, verbosity, "cascadia"
    )

    start_time = time.time()
    utils.log_system_info(model="Cascadia", version=__version__)

    if not force_overwrite:
        utils.check_dir_file_exists(output_path, f"{output_root_name}.mztab")

    config, model = setup_model(
        model,
        config,
        output_path,
        output_root_name,
        False,
        _CKPT_CASCADIA,
        __version__,
    )

    with ModelRunner(
        config,
        model,
        output_path,
        output_root_name if output_root is not None else None,
        False,
        casanovo=False,
    ) as runner:
        for peak_file in peak_path:
            logger.info("  %s", peak_file)

        results_path = output_path / f"{output_root_name}.mztab"
        runner.predict(peak_path, str(results_path), evaluate=False)
        utils.log_annotate_report(
            runner.writer.psms,
            start_time=start_time,
            end_time=time.time(),
            n_missing_predictions=runner.model.n_missing_predictions,
        )


@main.command(cls=_SharedParams)
@click.argument(
    "train_peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--train_annotation_path",
    help="""
    Annotation TSV for the training peak files (columns: filename, sequence,
    charge, precursor_mz, retention_time). Only the rows in this file are
    used to build training examples.
    """,
    required=True,
    multiple=False,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "-p",
    "--validation_peak_path",
    help="""
    An annotated mzML file for validation, like from MassIVE-KB. Use this
    option multiple times to specify multiple files. Loss from these files
    contributes to the aggregate valid_CELoss used for checkpoint selection.
    """,
    required=False,
    multiple=True,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--validation_annotation_path",
    help="""
    Annotation TSV for the validation peak files.
    Required when validation files need a TSV for their
    labels (e.g. DIA). Keep it separate from the training TSV so validation
    peptides never appear in training examples, even when the same mzML
    files are used for both. This is a user responsibility.
    """,
    required=False,
    multiple=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "-t",
    "--tracking_peak_path",
    help="""
    An annotated mzML file used to monitor validation loss during training
    without influencing checkpoint selection (useful for detecting
    catastrophic forgetting). Use this option multiple times to specify
    multiple files.
    """,
    required=False,
    multiple=True,
    type=click.Path(exists=True, dir_okay=True),
)
@click.option(
    "--tracking_annotation_path",
    help="""
    Annotation TSV for the tracking peak files.
    Only used for tracking files that need a TSV for
    their labels.
    """,
    required=False,
    multiple=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--load_all_states",
    help="""
    Flag to indicate whether all states are loaded when re-starting 
    training, or only the weights. Defaults to False.
    """,
    required=False,
    default=False,
    is_flag=True,
)
@click.option(
    "--pretrain",
    help="""
    Flag to indicate whether we are pretraining.
    """,
    required=False,
    default=False,
    is_flag=True,
)
def train(
    train_peak_path: Tuple[str],
    validation_peak_path: Optional[Tuple[str]],
    tracking_peak_path: Optional[Tuple[str]],
    train_annotation_path: Optional[str],
    validation_annotation_path: Optional[str],
    tracking_annotation_path: Optional[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
    load_all_states: bool,
    pretrain: bool,
) -> None:
    """Train a Cascadia model on your own DIA data.

    TRAIN_PEAK_PATH must be one or more mzML files. Peptide annotations
    are read from the TSV file given by annotation paths with
    the associated files.
    """

    _is_valid_model(model, load_all_states)

    output_path, output_root_name = _setup_output(
        output_dir, output_root, force_overwrite, verbosity, "cascadia"
    )

    start_time = time.time()
    utils.log_system_info(model="Cascadia", version=__version__)

    config, model = setup_model(
        model,
        config,
        output_path,
        output_root_name,
        True,
        _CKPT_CASCADIA,
        __version__,
    )

    with ModelRunner(
        config,
        model,
        output_path,
        output_root_name if output_root is not None else None,
        not force_overwrite,
        pretrain,
        casanovo=False,
    ) as runner:
        logger.info("Training a model from:")
        for peak_file in train_peak_path:
            logger.info("  %s", peak_file)

        if len(validation_peak_path) == 0:
            validation_peak_path = train_peak_path

        logger.info("Using the following validation files:")
        for peak_file in validation_peak_path:
            logger.info("  %s", peak_file)

        if tracking_peak_path:
            logger.info("Using the following tracking-only validation files:")
            for peak_file in tracking_peak_path:
                logger.info("  %s", peak_file)

        if train_annotation_path:
            logger.info("Using the following training annotation file:")
            logger.info("  %s", train_annotation_path)

        if validation_annotation_path:
            logger.info("Using the following validation annotation file:")
            logger.info("  %s", validation_annotation_path)

        runner.train(
            train_peak_path,
            validation_peak_path,
            model if load_all_states else None,
            tracking_peak_path,
            train_annotation_path=train_annotation_path,
            validation_annotation_path=validation_annotation_path,
            tracking_annotation_path=tracking_annotation_path,
        )

        utils.log_run_report(start_time=start_time, end_time=time.time())


@main.command(cls=_SharedParams)
@click.argument(
    "peak_path",
    required=True,
    nargs=-1,
    type=click.Path(exists=True, dir_okay=True),
)
def sequence(
    peak_path: Tuple[str],
    model: Optional[str],
    config: Optional[str],
    output_dir: Optional[str],
    output_root: Optional[str],
    verbosity: str,
    force_overwrite: bool,
) -> None:
    output_path, output_root_name = _setup_output(
        output_dir, output_root, force_overwrite, verbosity, "cascadia"
    )

    start_time = time.time()
    utils.log_system_info(model="Cascadia", version=__version__)

    if not force_overwrite:
        utils.check_dir_file_exists(output_path, f"{output_root_name}.mztab")

    config, model = setup_model(
        model,
        config,
        output_path,
        output_root_name,
        False,
        _CKPT_CASCADIA,
        __version__,
    )

    with ModelRunner(
        config,
        model,
        output_path,
        output_root_name if output_root is not None else None,
        False,
        casanovo=False,
    ) as runner:
        for peak_file in peak_path:
            logger.info("  %s", peak_file)

        results_path = output_path / f"{output_root_name}.mztab"
        runner.predict(peak_path, str(results_path), evaluate=False)
        utils.log_annotate_report(
            runner.writer.psms,
            start_time=start_time,
            end_time=time.time(),
            n_missing_predictions=runner.model.n_missing_predictions,
        )


@main.command(cls=_SharedFileIOParams)
def configure(
    output_dir: str, output_root: str, verbosity: str, force_overwrite: bool
) -> None:
    """
    Generate a Cascadia configuration file to customize.

    The Cascadia configuration file is in the YAML format.
    """
    output_path, _ = _setup_output(
        output_dir, output_root, force_overwrite, verbosity, "cascadia"
    )
    utils.log_system_info(model="Cascadia", version=__version__)
    config_fname = output_root if output_root is not None else "casanovo"
    config_fname = Path(config_fname).with_suffix(".yaml")

    if not force_overwrite:
        utils.check_dir_file_exists(output_path, str(config_fname))

    config_path = str(output_path / config_fname)
    Config.copy_default(config_path)
    logger.info(f"Wrote {config_path}")


@main.command()
def version() -> None:
    """Get the Cascadia version information."""
    _setup_output(None, None, True, "info", "cascadia")
    utils.log_system_info(model="Cascadia", version=__version__)


if __name__ == "__main__":
    main()
