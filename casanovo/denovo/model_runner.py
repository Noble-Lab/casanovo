"""Training and testing functionality for the de novo peptide sequencing
model."""

import concurrent.futures
import contextlib
import copy
import ctypes
import glob
import logging
import math
import os
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import lightning.pytorch as pl
import lightning.pytorch.loggers
import numpy as np
import threadpoolctl
import torch
import tqdm
from depthcharge.tokenizers import PeptideTokenizer
from depthcharge.tokenizers.peptides import MskbPeptideTokenizer
from lightning.pytorch.accelerators import CPUAccelerator
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader

from .. import utils
from ..config import Config
from ..data import db_utils, ms_io, psm
from ..denovo.dataloaders import DeNovoDataModule
from ..denovo.evaluate import (
    aa_match_batch,
    aa_match_metrics,
    precision_coverage,
)
from ..denovo.model import DbSpec2Pep, Spec2Pep

logger = logging.getLogger("casanovo")


class ModelRunner:
    """A class to run Casanovo models.

    Parameters
    ----------
    config : Config object
        The casanovo configuration.
    model_filename : str, optional
        The model filename is required for eval and de novo modes,
        but not for training a model from scratch.
    output_dir : Path | None, optional
        The directory where checkpoint files will be saved. If `None` no
        checkpoint files will be saved and a warning will be triggered.
    output_rootname : str | None, optional
        The root name for checkpoint files (e.g., checkpoints or
        results). If `None` no base name will be used for checkpoint
        files.
    overwrite_ckpt_check: bool, optional
        Whether to check output_dir (if not `None`) for conflicting
        checkpoint files.
    """

    def __init__(
        self,
        config: Config,
        model_filename: Optional[str] = None,
        output_dir: Optional[Path | None] = None,
        output_rootname: Optional[str | None] = None,
        overwrite_ckpt_check: Optional[bool] = True,
    ) -> None:
        """Initialize a ModelRunner."""
        self.config = config
        self.model_filename = model_filename
        self.output_dir = output_dir
        self.output_rootname = output_rootname
        self.overwrite_ckpt_check = overwrite_ckpt_check

        # Initialized later.
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.loaders = None
        self.writer = None
        self.average_precision = None

        if output_dir is None:
            self.callbacks = []
            logger.warning(
                "Checkpoint directory not set in ModelRunner, no "
                "checkpoint files will be saved."
            )
            return

        prefix = f"{output_rootname}." if output_rootname is not None else ""
        curr_filename = prefix + "{epoch}-{step}"
        best_filename = prefix + "best"
        if overwrite_ckpt_check:
            utils.check_dir_file_exists(
                output_dir,
                [
                    f"{curr_filename.format(epoch='*', step='*')}.ckpt",
                    f"{best_filename}.ckpt",
                ],
            )

        # Configure checkpoints.
        self.callbacks = [
            ModelCheckpoint(
                dirpath=output_dir,
                save_on_train_epoch_end=True,
                filename=curr_filename,
                enable_version_counter=False,
            ),
            ModelCheckpoint(
                dirpath=output_dir,
                monitor="valid_CELoss",
                filename=best_filename,
                enable_version_counter=False,
            ),
        ]

    def __enter__(self):
        """Enter the context manager."""
        self.tmp_dir = tempfile.TemporaryDirectory()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Cleanup on exit."""
        self.tmp_dir.cleanup()
        self.tmp_dir = None
        if self.writer is not None:
            self.writer.save()

    def db_search(
        self,
        peak_path: Iterable[str],
        fasta_path: str,
        results_path: str,
    ) -> None:
        """
        Perform database search with Casanovo.

        Parameters
        ----------
        peak_path : Iterable[str]
            The paths with the MS data files for database search.
        fasta_path : str
            The path with the FASTA file for database search.
        results_path : str
            Sequencing results file path.
        """
        self.writer = ms_io.MztabWriter(results_path)
        self.writer.set_metadata(
            self.config,
            model=str(self.model_filename),
            config_filename=self.config.file,
        )
        self.writer.set_database(str(fasta_path))
        self.initialize_trainer(train=True, enable_progress_bar=False)
        self.initialize_tokenizer()
        self.initialize_model(train=False, db_search=True)
        self.model.out_writer = self.writer
        self.model.protein_database = db_utils.ProteinDatabase(
            fasta_path,
            self.config.enzyme,
            self.config.digestion,
            self.config.missed_cleavages,
            self.config.min_peptide_len,
            self.config.max_peptide_len,
            self.config.max_mods,
            self.config.precursor_mass_tol,
            self.config.isotope_error_range,
            self.config.allowed_fixed_mods,
            self.config.allowed_var_mods,
            self.model.tokenizer,
        )
        test_paths = self._get_input_paths(peak_path, False, "test")
        self.writer.set_ms_run(test_paths)
        self.initialize_data_module(test_paths=test_paths)
        self.loaders.protein_database = self.model.protein_database
        self.loaders.setup(stage="test", annotated=False)
        self.trainer.predict(self.model, self.loaders.db_dataloader())

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
        ckpt_path: Optional[str] = None,
        tracking_peak_path: Iterable[str] = (),
    ) -> None:
        """
        Train the Casanovo model.

        Parameters
        ----------
        train_peak_path : iterable of str
            The path to the MS data files for training.
        valid_peak_path : iterable of str
            The path to the MS data files for validation. These files
            contribute to the aggregate ``valid_CELoss`` used for
            checkpoint selection.
        ckpt_path : str, optional
            Path to a checkpoint file to resume training from. When provided,
            training will resume from the saved optimizer state, learning rate
            scheduler, and epoch. If None, training starts fresh (default).
        tracking_peak_path : iterable of str, optional
            Additional MS data files whose loss is logged per-file for
            monitoring purposes (e.g. detecting catastrophic forgetting)
            but is excluded from the aggregate used for checkpoint
            selection.
        """
        self.initialize_trainer(train=True)
        self.initialize_tokenizer()
        self.initialize_model(train=True)

        train_paths = self._get_input_paths(train_peak_path, True, "train")
        valid_paths = self._get_input_paths(valid_peak_path, True, "valid")
        tracking_paths = (
            self._get_input_paths(tracking_peak_path, True, "tracking")
            if tracking_peak_path
            else []
        )
        self.initialize_data_module(
            train_paths, valid_paths, tracking_paths=tracking_paths
        )
        self.loaders.setup()

        # Store per-file validation metadata on the model so validation_step
        # can log per-file losses. trainer.datamodule is None when dataloaders
        # are passed directly to trainer.fit(), so we attach metadata here.
        self.model.val_stems = self.loaders.val_stems
        self.model.n_main_loaders = self.loaders.n_main_loaders

        if ckpt_path is None:
            self.trainer.fit(
                self.model,
                self.loaders.train_dataloader(),
                self.loaders.val_dataloader(),
            )
        else:
            self.trainer.fit(
                self.model,
                self.loaders.train_dataloader(),
                self.loaders.val_dataloader(),
                ckpt_path=ckpt_path,
                weights_only=False,
            )

    def log_metrics(self, test_dataloader: DataLoader) -> None:
        """
        Log peptide and amino acid precision, and average precision.

        Calculate and log the peptide precision, amino acid precision,
        and amino acid recall based off of model predictions and spectrum
        annotations. In evaluation mode the ground truth sequence and the
        precision and coverage at each prediction are attached to the PSMs
        for export as additional mzTab columns, and the average precision
        is stored for the end-of-run report.

        Parameters
        ----------
        test_dataloader : DataLoader
            Index containing the annotated spectra used to generate
            model predictions.
        """
        pred_seqs, true_seqs, pred_i = [], [], 0
        psms, scores = [], []

        for batch in test_dataloader:
            for peak_file, scan_id, true_seq in zip(
                batch["peak_file"],
                batch["scan_id"],
                self.tokenizer.detokenize(batch["seq"], join=False),
            ):
                true_seqs.append(true_seq)
                if pred_i < len(self.writer.psms) and self.writer.psms[
                    pred_i
                ].spectrum_id == (peak_file, scan_id):
                    curr_pred = self.tokenizer.tokenize(
                        self.writer.psms[pred_i].sequence, to_strings=True
                    )[0]
                    if self.tokenizer.reverse:
                        curr_pred = curr_pred[::-1]

                    pred_seqs.append(curr_pred)
                    psms.append(self.writer.psms[pred_i])
                    scores.append(self.writer.psms[pred_i].peptide_score)
                    pred_i += 1
                else:
                    pred_seqs.append(None)
                    psms.append(None)
                    scores.append(None)

        aa_matches_batch, n_aa_true, n_aa_pred = aa_match_batch(
            true_seqs, pred_seqs, self.tokenizer.residues
        )
        aa_precision, aa_recall, pep_precision = aa_match_metrics(
            aa_matches_batch, n_aa_true, n_aa_pred
        )
        pep_matches = [match[1] for match in aa_matches_batch]

        # Rank scored predictions to build the precision-coverage curve and
        # attach the ground truth, precision, and coverage to each PSM so
        # they can be exported as additional mzTab columns.
        scored = [
            i
            for i, score in enumerate(scores)
            if score is not None and not math.isnan(score)
        ]
        self.average_precision = 0.0
        if scored:
            order, coverage, precision = precision_coverage(
                [scores[i] for i in scored],
                [pep_matches[i] for i in scored],
                len(true_seqs),
            )
            # Average precision is the area under the precision-coverage
            # curve: the precision at each rank weighted by its coverage
            # increment (1 / n_spectra).
            self.average_precision = float(
                np.sum(precision * np.diff(np.r_[0.0, coverage]))
            )
            for rank, scored_idx in enumerate(order):
                i = scored[scored_idx]
                psms[i].ground_truth_sequence = (
                    "".join(true_seqs[i]) if true_seqs[i] else ""
                )
                psms[i].precision = float(precision[rank])
                psms[i].coverage = float(coverage[rank])

        if self.config["top_match"] > 1:
            logger.warning(
                "The behavior for calculating evaluation metrics is undefined "
                "when the 'top_match' configuration option is set to a value "
                "greater than 1."
            )

        logger.info("Peptide Precision: %.2f%%", 100 * pep_precision)
        logger.info("Amino Acid Precision: %.2f%%", 100 * aa_precision)
        logger.info("Amino Acid Recall: %.2f%%", 100 * aa_recall)

    def predict(
        self,
        peak_path: Iterable[str],
        results_path: str,
        evaluate: bool = False,
        n_cpus: int = 1,
    ) -> None:
        """
        Predict peptide sequences with a trained Casanovo model.

        Can also evaluate model during prediction if provided with
        annotated peak files.

        Parameters
        ----------
        peak_path : Iterable[str]
            The path with the MS data files for predicting peptide
            sequences.
        results_path : str
            Sequencing results file path.
        evaluate: bool
            whether to run model evaluation in addition to inference
            Note: peak_path must point to annotated MS data files when
            running model evaluation. Files that are not an annotated
            peak file format will be ignored if evaluate is set to true.
        n_cpus : int
            The number of prediction threads on CPU, each with one
            PyTorch thread.
        """
        self.writer = ms_io.MztabWriter(results_path)
        self.writer.set_metadata(
            self.config,
            model=str(self.model_filename),
            config_filename=self.config.file,
        )

        self.initialize_trainer(train=False)
        self.initialize_tokenizer()
        self.initialize_model(train=False)
        self.model.out_writer = self.writer

        test_paths = self._get_input_paths(peak_path, False, "test")
        self.writer.set_ms_run(test_paths)
        self.initialize_data_module(test_paths=test_paths)

        try:
            self.loaders.setup(stage="test", annotated=evaluate)
        except StopIteration as e:
            # Raised by depthcharge when every spectrum was skipped.
            if evaluate:
                error_message = (
                    "No annotated spectra could be read from the input peak "
                    "files. This happens when a peak file is unannotated, or "
                    "when every spectrum was skipped for another reason "
                    "(invalid precursor charge, too few peaks, ...). See the "
                    "preceding 'Skipped N spectra' warning for the last error "
                    "that was encountered."
                )
                logger.error(error_message)
                raise TypeError(error_message) from e

            error_message = (
                "No valid spectra could be read from the input peak files. "
                "See the preceding 'Skipped N spectra' warning for the last "
                "error that was encountered."
            )
            logger.error(error_message)
            raise ValueError(error_message) from e
        except (KeyError, OSError, TypeError) as e:
            if evaluate:
                error_message = (
                    "Error creating annotated spectrum dataloaders. This may "
                    "be the result of having an unannotated peak file present "
                    "in the validation peak file path list. Check that the input "
                    "spectrum files are annotated, and if they are that the "
                    "format is correct."
                )

                logger.error(error_message)
                raise TypeError(error_message) from e

            raise

        predict_dataloader = self.loaders.predict_dataloader()
        if n_cpus > 1 and not self._can_predict_in_threads():
            logger.warning(
                "Ignoring %d CPUs: several threads need the CPU accelerator "
                "and 32-bit precision.",
                n_cpus,
            )
            n_cpus = 1
        if n_cpus > 1:
            self._predict_in_threads(predict_dataloader, n_cpus)
        else:
            self.trainer.predict(self.model, predict_dataloader)

        if evaluate:
            self.log_metrics(predict_dataloader)

    def _can_predict_in_threads(self) -> bool:
        """
        Check whether prediction can run in several threads.

        Returns
        -------
        bool
            True on the CPU accelerator with 32-bit precision.
        """
        return (
            isinstance(self.trainer.accelerator, CPUAccelerator)
            and self.config.precision == "32-true"
        )

    def _predict_in_threads(
        self, dataloader: DataLoader, n_threads: int
    ) -> None:
        """
        Predict peptides in several threads with one PyTorch thread each.

        Beam search multiplies small matrices, so several single-threaded
        predictions are faster than one prediction with many threads.

        Parameters
        ----------
        dataloader : DataLoader
            The spectra to predict.
        n_threads : int
            The number of prediction threads.
        """
        self.model.eval()
        self.model.on_predict_start()
        # Loading the batches during prediction slows the threads.
        batches = list(dataloader)
        thread_data = threading.local()

        def predict(batch):
            if not hasattr(thread_data, "model"):
                # Beam search keeps state on the model. The copy shares the
                # weights, but not this state.
                thread_data.model = copy.copy(self.model)
            return _predict_batch(thread_data.model, batch)

        n_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        pool = concurrent.futures.ThreadPoolExecutor(
            n_threads, initializer=torch.init_num_threads
        )
        try:
            # The BLAS library has its own thread pool.
            with threadpoolctl.threadpool_limits(1), _keep_freed_memory():
                for psms, n_missing in tqdm.tqdm(
                    pool.map(predict, batches),
                    total=len(batches),
                    desc="Predicting",
                    unit="batch",
                ):
                    self.model.on_predict_batch_end(psms)
                    self.model.n_missing_predictions += n_missing
        finally:
            pool.shutdown(cancel_futures=True)
            torch.set_num_threads(n_torch_threads)

    def initialize_trainer(
        self, train: bool, *, enable_progress_bar: bool = True
    ) -> None:
        """
        Initialize the Pytorch Lightning Trainer.

        Parameters
        ----------
        train : bool
            Determines whether to set the trainer up for model training
            or evaluation / inference.
        enable_progress_bar : bool
            Whether to show Lightning's progress bar. Disabled for database
            search, which shows its own "Scoring candidates" bar.
        """
        trainer_cfg = dict(
            accelerator=self.config.accelerator,
            devices=1,
            enable_checkpointing=False,
            precision=self.config.precision,
            logger=False,
            enable_progress_bar=enable_progress_bar,
        )

        if train:
            if self.config.devices is None:
                devices = "auto"
            else:
                devices = self.config.devices

            # Configure loggers.
            loggers = []
            if self.config.log_metrics or self.config.tb_summarywriter:
                if not self.output_dir:
                    logger.warning(
                        "Output directory not set in model runner. "
                        "No loss file or Tensorboard will be created."
                    )
                else:
                    csv_log_dir = "csv_logs"
                    tb_log_dir = "tensorboard"

                    if self.config.log_metrics:
                        if self.overwrite_ckpt_check:
                            utils.check_dir_file_exists(
                                self.output_dir, csv_log_dir
                            )

                        loggers.append(
                            lightning.pytorch.loggers.CSVLogger(
                                self.output_dir, version=csv_log_dir, name=None
                            )
                        )

                    if self.config.tb_summarywriter:
                        if self.overwrite_ckpt_check:
                            utils.check_dir_file_exists(
                                self.output_dir, tb_log_dir
                            )

                        loggers.append(
                            lightning.pytorch.loggers.TensorBoardLogger(
                                self.output_dir, version=tb_log_dir, name=None
                            )
                        )

                    if len(loggers) > 0:
                        self.callbacks.append(
                            LearningRateMonitor(
                                log_momentum=True, log_weight_decay=True
                            ),
                        )

            # A float val_check_interval requires an epoch-based cadence.
            val_check_interval = self.config.val_check_interval
            check_val_every_n_epoch = (
                1 if isinstance(val_check_interval, float) else None
            )
            additional_cfg = dict(
                devices=devices,
                val_check_interval=val_check_interval,
                max_epochs=self.config.max_epochs,
                num_sanity_val_steps=self.config.num_sanity_val_steps,
                accumulate_grad_batches=self.config.accumulate_grad_batches,
                gradient_clip_val=self.config.gradient_clip_val,
                gradient_clip_algorithm=self.config.gradient_clip_algorithm,
                callbacks=self.callbacks,
                check_val_every_n_epoch=check_val_every_n_epoch,
                enable_checkpointing=True,
                logger=loggers,
                strategy=self._get_strategy(),
            )

            trainer_cfg.update(additional_cfg)

        self.trainer = pl.Trainer(**trainer_cfg)

    def initialize_tokenizer(self) -> None:
        """Initialize the peptide tokenizer."""
        if self.config.massivekb_tokenizer:
            tokenizer_clss = MskbPeptideTokenizer
        else:
            tokenizer_clss = PeptideTokenizer

        self.tokenizer = tokenizer_clss(
            residues=self.config.residues,
            replace_isoleucine_with_leucine=self.config.replace_isoleucine_with_leucine,
            replace_n_and_q_deamidated_with_d_and_e=self.config.replace_n_and_q_deamidated_with_d_and_e,
            reverse=True,
            start_token=None,
            stop_token="$",
        )

    def initialize_model(self, train: bool, db_search: bool = False) -> None:
        """Initialize the Casanovo model.

        Parameters
        ----------
        train : bool
            Determines whether to set the model up for model training or
            evaluation / inference.
        db_search : bool
            Determines whether to use the DB search model subclass.
        """
        try:
            tokenizer = self.tokenizer
        except AttributeError:
            raise RuntimeError(
                "The tokenizer must be initialized prior to the model"
            )

        model_params = dict(
            min_peptide_len=self.config.min_peptide_len,
            top_match=self.config.top_match,
            n_beams=self.config.n_beams,
            n_log=self.config.n_log,
            max_charge=self.config.max_charge,
            dim_model=self.config.dim_model,
            n_head=self.config.n_head,
            dim_feedforward=self.config.dim_feedforward,
            n_layers=self.config.n_layers,
            dropout=self.config.dropout,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            train_label_smoothing=self.config.train_label_smoothing,
            calculate_precision=self.config.calculate_precision,
            out_writer=self.writer,
            tokenizer=tokenizer,
        )

        # Reconfigurable non-architecture related parameters for a
        # loaded model.
        loaded_model_params = dict(
            min_peptide_len=self.config.min_peptide_len,
            max_peptide_len=self.config.max_peptide_len,
            top_match=self.config.top_match,
            n_beams=self.config.n_beams,
            n_log=self.config.n_log,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            train_label_smoothing=self.config.train_label_smoothing,
            calculate_precision=self.config.calculate_precision,
            out_writer=self.writer,
        )

        if self.model_filename is None:
            if db_search:
                logger.error("A model file must be provided for DB search")
                raise ValueError("A model file must be provided for DB search")
            # Train a model from scratch if no model file is provided.
            if train:
                self.model = Spec2Pep(**model_params)
                return
            # Else we're not training, so a model file must be provided.
            else:
                logger.error("A model file must be provided")
                raise ValueError("A model file must be provided")
        # Else a model file is provided (to continue training or for
        # inference).

        if not Path(self.model_filename).exists():
            logger.error(
                "Could not find the model weights at file %s",
                self.model_filename,
            )
            raise FileNotFoundError("Could not find the model weights file")

        # First try loading model details from the weights file,
        # otherwise use the provided configuration.
        device = torch.empty(1).device  # Use the default device.
        model_clss = DbSpec2Pep if db_search else Spec2Pep
        try:
            self.model = model_clss.load_from_checkpoint(
                self.model_filename,
                map_location=device,
                weights_only=False,
                **loaded_model_params,
            )
            # Use tokenizer initialized from config file instead of loaded
            # from checkpoint file.
            ckpt_tokenizer = self.model.hparams.get("tokenizer")
            self.model.tokenizer = tokenizer
            self._remap_decoder_vocab(ckpt_tokenizer, tokenizer)

            architecture_params = set(model_params.keys()) - set(
                loaded_model_params.keys()
            )
            for param in architecture_params:
                if model_params[param] != self.model.hparams[param]:
                    if param == "tokenizer":
                        self._verify_tokenizer(
                            model_params[param], self.model.hparams[param]
                        )
                    else:
                        logger.warning(
                            "Mismatching %s parameter in model checkpoint (%s) vs"
                            " config file (%s); using the checkpoint.",
                            param,
                            self.model.hparams[param],
                            model_params[param],
                        )
        except RuntimeError:
            # This only doesn't work if the weights are from an older
            # version.
            try:
                self.model = model_clss.load_from_checkpoint(
                    self.model_filename,
                    map_location=device,
                    weights_only=False,
                    **model_params,
                )
                ckpt_tokenizer = self.model.hparams.get("tokenizer")
                self.model.tokenizer = tokenizer
                self._remap_decoder_vocab(ckpt_tokenizer, tokenizer)

            except RuntimeError:
                raise RuntimeError(
                    "Weights file incompatible with the current version of "
                    "Casanovo."
                )

        self._validate_vocab_compatibility()

    def initialize_data_module(
        self,
        train_paths: Sequence[str] | None = None,
        valid_paths: Sequence[str] | None = None,
        test_paths: Sequence[str] | None = None,
        tracking_paths: Sequence[str] | None = None,
    ) -> None:
        """Initialize the data module.

        Parameters
        ----------
        train_paths : str, optional
            Spectrum paths for model training.
        valid_paths : str, optional
            Spectrum paths for validation (contribute to aggregate
            ``valid_CELoss`` used for checkpoint selection).
        test_paths : str, optional
            Spectrum paths for evaluation or inference.
        tracking_paths : str, optional
            Additional validation paths logged per-file for monitoring
            only; excluded from the aggregate ``valid_CELoss``.
        """
        try:
            n_devices = self.trainer.num_devices
            train_batch_size = self.config.train_batch_size // n_devices
            eval_batch_size = self.config.predict_batch_size // n_devices
        except AttributeError:
            raise RuntimeError(
                "The trainer must be initialized prior to the data module"
            )

        try:
            tokenizer = self.tokenizer
        except AttributeError:
            raise RuntimeError(
                "The tokenizer must be initialized prior to the data module"
            )

        lance_dir = (
            Path(self.tmp_dir.name)
            if self.config.lance_dir is None
            else self.config.lance_dir
        )
        self.loaders = DeNovoDataModule(
            train_paths=train_paths,
            valid_paths=valid_paths,
            test_paths=test_paths,
            tracking_paths=tracking_paths,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            min_peaks=self.config.min_peaks,
            max_peaks=self.config.max_peaks,
            min_mz=self.config.min_mz,
            max_mz=self.config.max_mz,
            min_intensity=self.config.min_intensity,
            remove_precursor_tol=self.config.remove_precursor_tol,
            max_charge=self.config.max_charge,
            tokenizer=tokenizer,
            shuffle=self.config.shuffle,
            shuffle_buffer_size=self.config.shuffle_buffer_size,
            n_workers=self.config.n_workers,
            lance_dir=lance_dir,
        )

    @staticmethod
    def _verify_tokenizer(
        checkpoint: PeptideTokenizer, config: PeptideTokenizer
    ) -> None:
        """Verify that two tokenizers are equivalent"""
        if checkpoint.residues != config.residues:
            mismatch_reason = "residues and/or residue masses"
        elif checkpoint.index != config.index:
            mismatch_reason = "residue indices"
        else:
            return

        logger.warning(
            "Mismatching %s in model checkpoint tokenizer vs config file tokenizer;"
            " using the checkpoint tokenizer.",
            mismatch_reason,
        )

    def _get_input_paths(
        self,
        peak_path: Iterable[str],
        annotated: bool,
        mode: str,
    ) -> List[str]:
        """
        Get the spectrum input paths.

        Parameters
        ----------
        peak_path : Iterable[str]
            The peak files/directories to check.
        annotated : bool
            Are the spectra expected to be annotated?
        mode : str
            Either "train", "valid", or "test" to specify the Lance file
            name.

        Returns
        -------
        List[str]
            The input spectrum paths for the specified mode.
        """
        ext = (".mgf", ".lance")
        if not annotated:
            ext += (".mzml", ".mzxml", ".d")

        filenames = _get_peak_filenames(peak_path, ext)
        if not filenames:
            error_message = f"Could not find {mode} peak files"
            logger.error(error_message + " from %s", peak_path)
            raise FileNotFoundError(error_message)

        is_lance = any([Path(f).suffix.lower() == ".lance" for f in filenames])
        if is_lance and len(filenames) > 1:
            error_message = f"Multiple {mode} spectrum Lance files specified"
            logger.error(error_message)
            raise ValueError(error_message)

        return filenames

    def _get_strategy(self) -> Union[str, DDPStrategy]:
        """
        Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can
        work for CPU-only, but definitely fails using MPS (the Apple
        Silicon chip) due to Gloo.

        Returns
        -------
        Union[str, DDPStrategy]
            The strategy parameter for the Trainer.
        """
        if self.config.accelerator in ("cpu", "mps"):
            return "auto"
        elif self.config.devices == 1:
            return "auto"
        elif torch.cuda.device_count() > 1:
            return DDPStrategy(find_unused_parameters=False, static_graph=True)
        else:
            return "auto"

    def _validate_vocab_compatibility(self) -> None:
        """
        Check that the model vocabulary is compatible with the tokenizer.

        Raises
        ------
        ValueError
            If the model checkpoint tokenizer does not exactly match the
            current config tokenizer, or if vocab sizes differ.
        """
        checkpoint_tokenizer = self.model.hparams.get("tokenizer")
        if checkpoint_tokenizer is not None and (
            checkpoint_tokenizer.residues != self.tokenizer.residues
            or checkpoint_tokenizer.index != self.tokenizer.index
        ):
            raise ValueError(
                "The model checkpoint tokenizer does not match the current "
                "config tokenizer. Ensure your config's `residues` and token "
                "ordering exactly match those used during training."
            )

        model_vocab_size = self.model.vocab_size
        tokenizer_vocab_size = len(self.tokenizer) + 1
        if model_vocab_size != tokenizer_vocab_size:
            raise ValueError(
                "The model was trained with a vocabulary of size "
                f"{model_vocab_size}, but the current config defines "
                f"a vocabulary of size {tokenizer_vocab_size}. Ensure your "
                "config's `residues` and token ordering match those used "
                "during training."
            )

    def _remap_decoder_vocab(
        self,
        ckpt_tokenizer: Optional[PeptideTokenizer],
        new_tokenizer: PeptideTokenizer,
    ) -> None:
        """Remap the decoder embedding and output layers to a new vocabulary.

        Called after loading a checkpoint whose tokenizer vocabulary differs
        from the config tokenizer (e.g. when fine-tuning with additional PTM
        tokens). Rows for tokens present in both vocabularies are copied by
        name; rows for new tokens are initialized from ``config.new_token_init``
        (a dict mapping new token -> existing token to copy from). After this
        call the decoder layers and ``model.vocab_size`` reflect the new vocab.

        Parameters
        ----------
        ckpt_tokenizer : PeptideTokenizer or None
            The tokenizer stored in the checkpoint. If None the function
            returns immediately.
        new_tokenizer : PeptideTokenizer
            The tokenizer built from the current config file.
        """
        if ckpt_tokenizer is None:
            return
        # Build index dicts: token -> integer position in the embedding table.
        ckpt_vocab = ckpt_tokenizer.index
        new_vocab = new_tokenizer.index
        ckpt_set = set(ckpt_vocab)
        new_set = set(new_vocab)
        if ckpt_set == new_set:
            return

        # Identify which tokens are added or removed relative to the checkpoint.
        new_tokens = new_set - ckpt_set
        removed_tokens = ckpt_set - new_set
        if removed_tokens:
            logger.warning(
                "Checkpoint tokens absent from new config (dropped): %s",
                sorted(removed_tokens),
            )

        # Every new token must have an initialization source in the config.
        new_token_init: dict = self.config.new_token_init or {}
        missing_init = new_tokens - set(new_token_init)
        if missing_init:
            raise ValueError(
                f"New tokens {sorted(missing_init)} have no initialization "
                "source. Add entries to the 'new_token_init' config field, "
                'e.g.  "K[Acetyl]": "K"'
            )

        logger.info(
            "Remapping decoder vocabulary: %d -> %d tokens",
            len(ckpt_vocab) + 1,
            len(new_vocab) + 1,
        )

        def _remap_rows(old: torch.Tensor) -> torch.Tensor:
            """Return a new tensor with rows remapped by token name.

            Row 0 (padding) is preserved as-is. Every other row is either
            copied from the matching checkpoint position (known token) or
            copied from the initialization-source token (new token).
            """
            new_n = len(new_vocab) + 1
            out = torch.zeros(
                new_n, *old.shape[1:], dtype=old.dtype, device=old.device
            )
            # Row 0 is the padding embedding; keep it unchanged.
            out[0] = old[0]
            for tok, new_idx in new_vocab.items():
                if tok in ckpt_vocab:
                    out[new_idx] = old[ckpt_vocab[tok]]
                else:
                    # New token: copy weights from the configured source token.
                    init_src = new_token_init[tok]
                    if init_src not in ckpt_vocab:
                        raise ValueError(
                            f"Init source {init_src!r} for new token "
                            f"{tok!r} is not in checkpoint vocabulary"
                        )
                    out[new_idx] = old[ckpt_vocab[init_src]]
            return out

        new_n_tokens = len(new_vocab) + 1
        decoder = self.model.decoder

        # Replace the input embedding table (token -> vector).
        old_emb = decoder.token_encoder.weight.data
        new_emb = _remap_rows(old_emb)
        decoder.token_encoder = torch.nn.Embedding(
            new_n_tokens,
            old_emb.shape[1],
            padding_idx=decoder.token_encoder.padding_idx,
        ).to(old_emb.device)
        decoder.token_encoder.weight.data.copy_(new_emb)

        # Replace the output projection (vector -> logit per token).
        # Capture bias BEFORE replacing the layer to avoid reading
        # the new (zero-initialized) bias instead of the checkpoint bias.
        old_w = decoder.final.weight.data
        old_b = (
            decoder.final.bias.data.clone()
            if decoder.final.bias is not None
            else None
        )
        new_w = _remap_rows(old_w)
        decoder.final = torch.nn.Linear(
            old_w.shape[1], new_n_tokens, bias=old_b is not None
        ).to(old_w.device)
        decoder.final.weight.data.copy_(new_w)
        if old_b is not None:
            decoder.final.bias.data.copy_(_remap_rows(old_b))

        # Keep vocab_size and the checkpoint's hyperparameter record in sync
        # with the new layers so downstream comparisons and checkpoint saves
        # see the updated vocabulary.
        self.model.vocab_size = new_n_tokens
        self.model.hparams["tokenizer"] = new_tokenizer


def _get_peak_filenames(
    paths: Iterable[str], supported_ext: Iterable[str]
) -> List[str]:
    """
    Get all matching peak file names from the path pattern.

    Performs cross-platform path expansion akin to the Unix shell (glob,
    expand user, expand vars).

    Parameters
    ----------
    paths : Iterable[str]
        The path pattern(s).
    supported_ext : Iterable[str]
        Extensions of supported peak file formats.

    Returns
    -------
    List[str]
        The peak file names matching the path pattern.
    """
    found_files = set()
    for path in paths:
        path = os.path.expanduser(path)
        path = os.path.expandvars(path)
        for fname in glob.glob(path, recursive=True):
            if Path(fname).suffix.lower() in supported_ext:
                found_files.add(fname)
            else:
                warnings.warn(
                    f"Ignoring unsupported peak file: {fname}", RuntimeWarning
                )

    if len(found_files) == 0:
        warnings.warn(
            f"No supported peak files found under path(s): {list(paths)}",
            RuntimeWarning,
        )

    return sorted(list(found_files))


@contextlib.contextmanager
def _keep_freed_memory():
    """
    Keep freed memory in the process while the threads predict.

    By default, glibc gives large blocks back to the operating system,
    and the threads then lose time to page faults. This has no effect
    with other C libraries.
    """
    try:
        libc = ctypes.CDLL(None)
        libc.gnu_get_libc_version  # Only glibc has this function.
        mallopt = libc.mallopt
    except (AttributeError, OSError, TypeError):
        yield
        return
    # The mallopt parameters and their glibc defaults.
    m_trim_threshold, m_mmap_max = -1, -4
    mallopt(m_mmap_max, 0)
    mallopt(m_trim_threshold, 256 * 1024**2)
    try:
        yield
    finally:
        mallopt(m_mmap_max, 65536)
        mallopt(m_trim_threshold, 128 * 1024)


def _predict_batch(
    model: Spec2Pep, batch: Dict[str, torch.Tensor]
) -> Tuple[List[psm.PepSpecMatch], int]:
    """
    Predict the peptides of one batch in a prediction thread.

    Parameters
    ----------
    model : Spec2Pep
        The model of the prediction thread.
    batch : Dict[str, torch.Tensor]
        A batch from the predict DataLoader.

    Returns
    -------
    Tuple[List[psm.PepSpecMatch], int]
        The predicted PSMs and the number of spectra without a prediction.
    """
    model.n_missing_predictions = 0
    with torch.inference_mode():
        psms = model.predict_step(batch)
    # Parse the peptides here, so that the main thread does not parse them
    # all. It skips empty peptides and raises parse errors itself.
    for spec_match in psms:
        if spec_match.sequence:
            with contextlib.suppress(Exception):
                spec_match.aa_sequence
    return psms, model.n_missing_predictions
