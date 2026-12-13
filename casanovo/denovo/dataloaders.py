"""Data loaders for the de novo sequencing task."""

import functools
import logging
import math
import os
import pathlib
from collections import Counter
from typing import Optional, Sequence, Iterator

from brainpy import isotopic_variants
import lightning.pytorch as pl
import numpy as np
import polars as plr
import pyteomics
import pyarrow as pa
import spectrum_utils.spectrum as sus
import torch.utils.data._utils.collate
from depthcharge.data import (
    AnnotatedSpectrumDataset,
    CustomField,
    SpectrumDataset,
    preprocessing,
)
from depthcharge.tokenizers import PeptideTokenizer
from torch.utils.data import DataLoader
from torch.utils.data.datapipes.iter.combinatorics import ShufflerIterDataPipe

logger = logging.getLogger(__name__)

PROTON = 1.007276

_RESIDUE_DELTAS = {
    "C[Carbamidomethyl]": ("C", {"C": 2, "H": 3, "N": 1, "O": 1}),
    "C[Cysteinyl]": ("C", {"C": 3, "H": 5, "N": 1, "O": 2, "S": 1}),
    "M[Oxidation]": ("M", {"O": 1}),
    "N[Deamidated]": ("N", {"H": -1, "N": -1, "O": 1}),
    "Q[Deamidated]": ("Q", {"H": -1, "N": -1, "O": 1}),
}

_NTERM_DELTAS = {
    "[Acetyl]-": {"C": 2, "H": 2, "O": 1},
    "[Ammonia-loss]-": {"H": -3, "N": -1},
    "[Carbamyl]-": {"C": 1, "H": 1, "N": 1, "O": 1},
}

_RT_TO_SECONDS = {
    "second": 1.0,
    "minute": 60.0,
    "millisecond": 1e-3,
    "hour": 3600.0,
}


def _unique_stems(paths: list) -> list:
    """Return unique file stems for a list of paths.

    Extract the file stem from each path. When the same stem appears
    more than once, subsequent occurrences are disambiguated with a
    ``_1``, ``_2``, ... suffix. The suffix probe skips names that are
    already in use (e.g. an organic ``data_1`` file will not collide
    with a duplicate ``data``).

    Parameters
    ----------
    paths : list
        File paths (strings or Path objects) to extract stems from.

    Returns
    -------
    list of str
        Stems in the same order as *paths*, with duplicates
        disambiguated.
    """
    used: set = set()
    stems = []
    for p in paths:
        stem = pathlib.Path(p).stem
        if stem not in used:
            used.add(stem)
            stems.append(stem)
        else:
            i = 1
            while f"{stem}_{i}" in used:
                i += 1
            unique = f"{stem}_{i}"
            used.add(unique)
            stems.append(unique)
    return stems


class DeNovoDataModule(pl.LightningDataModule):
    """
    Data loader to prepare MS/MS spectra for a Spec2Pep predictor.

    Parameters
    ----------
    lance_dir : str
        Directory to store Lance spectrum index files.
    train_paths : Sequence[str], optional
        Spectrum Lance path(s) for model training.
    valid_paths : Sequence[str], optional
        Spectrum Lance path(s) for validation. Each file gets its own
        DataLoader and contributes to the aggregate ``valid_CELoss``.
    test_paths : Sequence[str], optional
        Spectrum Lance path(s) for evaluation or inference.
    tracking_paths : Sequence[str], optional
        Additional annotated spectrum files logged per-file for monitoring
        only (e.g. detecting catastrophic forgetting); excluded from the
        aggregate ``valid_CELoss`` used for checkpoint selection.
    train_batch_size : int
        The batch size to use for training.
    eval_batch_size : int
        The batch size to use for inference.
    min_peaks : Optional[int]
        The number of peaks for a spectrum to be considered valid.
    max_peaks : Optional[int]
        The number of top-n most intense peaks to keep in each spectrum.
        `None` retains all peaks.
    min_mz : float
        The minimum m/z to include. The default is 140 m/z, in order to
        exclude TMT and iTRAQ reporter ions.
    max_mz : float
        The maximum m/z to include.
    min_intensity : float
        Remove peaks whose intensity is below `min_intensity` percentage
        of the base peak intensity.
    remove_precursor_tol : float
        Remove peaks within the given mass tolerance in Dalton around
        the precursor mass.
    max_charge: int
        Remove PSMs which precursor charge higher than specified
        max_charge.
    tokenizer: Optional[PeptideTokenizer]
        Tokenizer for processing peptide sequences.
    shuffle: Optional[bool]
        Shuffle the training dataset or not. Default is True.
    shuffle_buffer_size: Optional[int]
        Number of samples to buffer for randomly shuffling the training
        data.
    n_workers : int, optional
        The number of workers to use for data loading. By default, the
        number of available CPU cores on the current machine is used.
    """

    def __init__(
        self,
        lance_dir: str,
        train_paths: Optional[Sequence[str]] = None,
        valid_paths: Optional[Sequence[str]] = None,
        test_paths: Optional[Sequence[str]] = None,
        tracking_paths: Optional[Sequence[str]] = None,
        train_annotation_path: Optional[str] = None,
        validation_annotation_path: Optional[str] = None,
        tracking_annotation_path: Optional[str] = None,
        train_batch_size: int = 128,
        eval_batch_size: int = 1028,
        min_peaks: Optional[int] = 20,
        max_peaks: Optional[int] = 150,
        min_mz: float = 50.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        min_fragment_coverage: float = 0.25,
        max_charge: Optional[int] = 10,
        tokenizer: Optional[PeptideTokenizer] = None,
        shuffle: Optional[bool] = True,
        shuffle_buffer_size: Optional[int] = 10_000,
        n_workers: Optional[int] = None,
        ms_level: Optional[int] = 2,
        scan_width: Optional[int] = 2,
        casanovo: Optional[int] = True,
    ):
        super().__init__()

        self.rt_tolerance = 1e-5
        self.mz_tolerance = 1e-5
        self.min_fragment_coverage = min_fragment_coverage

        self.lance_dir = lance_dir
        self.casanovo = casanovo
        self.train_paths = train_paths
        self.valid_paths = list(valid_paths or [])
        self.test_paths = test_paths
        self.tracking_paths = list(tracking_paths or [])
        self.rng = np.random.default_rng(42)

        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        if train_annotation_path is None:
            self.train_annotation_data_frame = None
        else:
            self.train_annotation_data_frame = plr.read_csv(
                train_annotation_path, separator="\t"
            )
            self._train_annotation_centers, self._train_annotation_index = (
                self._build_annotation_index(
                    self.train_annotation_data_frame,
                )
            )

        if validation_annotation_path is None:
            self.validation_annotation_data_frame = None
        else:
            self.validation_annotation_data_frame = plr.read_csv(
                validation_annotation_path, separator="\t"
            )
            (
                self._validation_annotation_centers,
                self._validation_annotation_index,
            ) = self._build_annotation_index(
                self.validation_annotation_data_frame,
            )

        if tracking_annotation_path is None:
            self.tracking_annotation_data_frame = None
        else:
            self.tracking_annotation_data_frame = plr.read_csv(
                tracking_annotation_path, separator="\t"
            )
            (
                self._tracking_annotation_centers,
                self._tracking_annotation_index,
            ) = self._build_annotation_index(
                self.tracking_annotation_data_frame,
            )
        # Spectrum preprocessing functions.
        self.preprocessing_fn = [
            preprocessing.set_mz_range(min_mz=min_mz, max_mz=max_mz),
            preprocessing.remove_precursor_peak(remove_precursor_tol, "Da"),
            preprocessing.scale_intensity("root", 1),
            preprocessing.filter_intensity(min_intensity, max_peaks),
            functools.partial(_discard_low_quality, min_peaks=min_peaks),
            _scale_to_unit_norm,
        ]

        self.cascadia_preprocessing_fn = [
            _scale_to_unit_norm,
        ]

        self.valid_charge = np.arange(1, max_charge + 1)
        self.max_peaks = max_peaks
        self.max_charge = max_charge
        self.ms_level = ms_level
        self.scan_width = scan_width

        self.tokenizer = tokenizer or PeptideTokenizer()

        # Set to None to disable shuffling, otherwise Torch throws an error.
        self.shuffle = shuffle if shuffle else None
        self.shuffle_buffer_size = shuffle_buffer_size

        self.n_workers = n_workers if n_workers is not None else os.cpu_count()

        # Custom fields to read from the input files.
        self.custom_field_anno = CustomField(
            "seq", lambda x: x["params"]["seq"], pa.string()
        )
        self.custom_field_scan_window = CustomField(
            "scan_window_array",
            lambda x: x["scan_window_array"],
            pa.list_(pa.float32()),
        )

        self.custom_field_ms = CustomField(
            "ms_array", lambda x: x["ms_array"], pa.list_(pa.int8())
        )

        self.custom_field_frag = CustomField(
            "frag_labels",
            lambda x: x["frag_labels"],
            pa.list_(pa.int8()),
        )

        self.train_dataset = None
        # Per-file validation datasets: main (monitored) + tracking (log-only).
        self.valid_datasets: list = []
        self.tracking_datasets: list = []
        # val_stems[i] is the filename stem for the i-th val dataloader.
        # Dataloaders 0..n_main_loaders-1 are main; the rest are tracking.
        self.val_stems: list = []
        self.n_main_loaders: int = 0
        self.test_dataset = None
        self.protein_database = None

    def _skip(
        self,
        reason,
        seq=None,
        charge=None,
        mz=None,
        rt=None,
        detail=None,
        *,
        path,
        mode,
        reasons,
        skipped_rows,
    ):
        reasons[reason] += 1
        skipped_rows.append(
            (os.path.basename(path), mode, seq, charge, mz, rt, reason, detail)
        )

    def _convert_rt(self, scan_time):
        """Converts the format of the existing RT to be seconds"""
        rt = scan_time["scan start time"]
        unit = getattr(rt, "unit_info", None)
        scaling_factor = _RT_TO_SECONDS.get(unit)
        if scaling_factor is None:
            raise ValueError(
                "Scan start time has no supported units; unable to preprocess spectra."
            )

        return float(scan_time["scan start time"]) * scaling_factor

    def setup(self, stage: str = None, annotated: bool = True) -> None:
        """
        Set up the PyTorch Datasets.

        Parameters
        ----------
        stage : str {"fit", "validate", "test"}
            The stage indicating which Datasets to prepare. All are
            prepared by default.
        annotated: bool
            True if peptide sequence annotations are available for the
            test data or in the TSV for the test data for DIA data.
        """
        if stage in (None, "fit", "validate"):
            if self.train_paths is not None:
                self.train_dataset = self._make_dataset(
                    self.train_paths,
                    annotated=True,
                    mode="train",
                    shuffle=self.shuffle,
                )
                logger.info(
                    "Training dataset contains %d spectra.",
                    self._get_n_spectra(self.train_dataset),
                )
            # Build one dataset per validation file so each gets its own
            # DataLoader and its loss can be logged separately.
            self.valid_datasets = []
            for i, path in enumerate(self.valid_paths):
                self.valid_datasets.append(
                    self._make_dataset(
                        [path],
                        annotated=True,
                        mode=f"valid_{i}",
                        shuffle=False,
                    )
                )
            self.tracking_datasets = []
            for i, path in enumerate(self.tracking_paths):
                self.tracking_datasets.append(
                    self._make_dataset(
                        [path],
                        annotated=True,
                        mode=f"tracking_{i}",
                        shuffle=False,
                    )
                )
            self.n_main_loaders = len(self.valid_datasets)
            self.val_stems = _unique_stems(
                [*self.valid_paths, *self.tracking_paths]
            )
            if self.valid_datasets:
                total = sum(
                    self._get_n_spectra(ds) for ds in self.valid_datasets
                )
                logger.info("Validation dataset contains %d spectra.", total)
        if stage in (None, "test"):
            if self.test_paths is not None:
                self.test_dataset = self._make_dataset(
                    self.test_paths,
                    annotated=annotated,
                    mode="test",
                    shuffle=False,
                )
                logger.info(
                    "Test dataset contains %d spectra.",
                    self._get_n_spectra(self.test_dataset),
                )

    @staticmethod
    def _get_n_spectra(dataset: torch.utils.data.Dataset) -> int:
        """
        Get the number of spectra in a dataset.

        Parameters
        ----------
        dataset : torch.utils.data.Dataset
            The dataset from which to get the number of spectra. This
            may be wrapped in a ShufflerIterDataPipe.

        Returns
        -------
        int
            The number of spectra in the dataset.
        """
        if isinstance(dataset, ShufflerIterDataPipe):
            dataset = dataset.datapipe
        return dataset.n_spectra

    def _make_dataset(
        self, paths, annotated, mode, shuffle
    ) -> torch.utils.data.Dataset:
        """
        Make spectrum datasets.

        Parameters
        ----------
        paths : Iterable[str]
            Paths to read the spectrum input data from.
        annotated: bool
            True if peptide sequence annotations are available for the
            test data and for DIA mode whether the train annotations
            are available in the TSV.
        mode: str {"train", "valid", "test"}
            The mode indicating name of lance instance
        shuffle: bool
            Shuffle the dataset or not.

        Returns
        -------
        torch.utils.data.Dataset
            A PyTorch Dataset for the given peak files.
        """
        custom_fields = []
        pad_fields = []

        if not self.casanovo:
            custom_fields.append(self.custom_field_scan_window)
            custom_fields.append(self.custom_field_ms)
            pad_fields += ["scan_window_array", "ms_array"]

        if not self.casanovo and annotated:
            custom_fields.append(self.custom_field_frag)
            pad_fields.append("frag_labels")

        if annotated:
            custom_fields.append(self.custom_field_anno)

        lance_path = pathlib.Path(f"{self.lance_dir}/{mode}.lance")

        parse_params = dict(
            preprocessing_fn=self.preprocessing_fn,
            valid_charge=self.valid_charge,
            custom_fields=custom_fields,
            ms_level=self.ms_level,
        )

        dataset_params = dict(
            batch_size=(
                self.train_batch_size
                if mode == "train"
                else self.eval_batch_size
            ),
            pad_fields=pad_fields,
        )
        anno_dataset_params = dataset_params | dict(
            tokenizer=self.tokenizer,
            annotations="seq",
        )

        if annotated:
            Dataset, params = AnnotatedSpectrumDataset, anno_dataset_params
        else:
            Dataset, params = SpectrumDataset, dataset_params

        if (
            len(paths) == 1
            and pathlib.Path(paths[0]).suffix.lower() == ".lance"
        ):
            dataset = Dataset.from_lance(paths[0], **params)
        else:
            if not self.casanovo:
                paths = self._compute_dataframes(paths, mode, annotated)

            dataset = Dataset(
                spectra=paths,
                path=lance_path,
                parse_kwargs=parse_params,
                **params,  # pad_fields now travels with the rest
            )

        if shuffle:
            buffer_batches = max(
                1, math.ceil(self.shuffle_buffer_size / self.train_batch_size)
            )
            dataset = ShufflerIterDataPipe(dataset, buffer_size=buffer_batches)

        return dataset

    def _detect_acquisition_type(self, mzml_file):
        dia_count = 0
        dda_count = 0

        with pyteomics.mzml.read(
            str(mzml_file), decode_binary=False, use_index=False
        ) as reader:
            for spec in reader:
                if spec["ms level"] != 2:
                    continue

                precursors = spec.get("precursorList", {}).get("precursor", [])
                if not precursors:
                    continue

                precursor = precursors[0]
                isolation = precursor.get("isolationWindow", {})

                lower = isolation.get("isolation window lower offset")
                upper = isolation.get("isolation window upper offset")

                if lower is not None and upper is not None:
                    width = lower + upper

                    # Broad isolation windows are characteristic of DIA
                    if width > 5:
                        dia_count += 1
                    else:
                        dda_count += 1
                else:
                    # No isolation-window offsets: likely DDA
                    dda_count += 1

        return "dia" if dia_count > dda_count else "dda"

    @staticmethod
    def _isolation_window(spec):
        """Return (center, lower, upper) offsets, or None if any is missing."""
        precursors = spec.get("precursorList", {}).get("precursor", [])
        if not precursors:
            return None
        window = precursors[0].get("isolationWindow", {})
        center = window.get("isolation window target m/z")
        lower = window.get("isolation window lower offset")
        upper = window.get("isolation window upper offset")
        if center is None or lower is None or upper is None:
            return None
        return center, lower, upper

    def _write_skips(self, path, mode, reasons, skipped_rows):
        if not skipped_rows:
            return

        if self.lance_dir is not None:
            out_dir = pathlib.Path(self.lance_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"skipped_{mode}.tsv"
            new = not out.exists()
            with open(out, "a") as fh:
                if new:
                    fh.write(
                        "file\tmode\tseq\tcharge\tprecursor_mz\trt\treason\tdetail\n"
                    )
                for r in skipped_rows:
                    fh.write(
                        "\t".join("" if x is None else str(x) for x in r)
                        + "\n"
                    )

        logger.warning(
            "%s: skipped %d (%s)",
            os.path.basename(path),
            sum(reasons.values()),
            ", ".join(f"{k}={v}" for k, v in reasons.most_common()),
        )

    def _dia_to_dataframe(
        self, path, annotated, mode
    ) -> Iterator[pa.RecordBatch]:
        """
        Make spectrum dataframes.

        Parameters
        ----------
        path : Iterable[str]
            Path to read the spectrum input data from.
        annotated: bool
            True if peptide sequence annotations are available for the
            test data and train data in the TSV for DIA data.

        Returns
        -------
        Iterator[pl.DataFrame]
            An iterator of dataframes with the centered spectra.
        """
        overall_records = []
        reasons = Counter()
        skipped_rows = []

        if annotated:
            if mode == "train":
                if self.train_annotation_data_frame is None:
                    raise ValueError(
                        "annotation_path is required when annotated=True and training"
                    )
                c = self._train_annotation_centers
                index = self._train_annotation_index
            elif "valid" in mode:
                if self.validation_annotation_data_frame is None:
                    raise ValueError(
                        "annotation_path is required when annotated=True and validation"
                    )
                c = self._validation_annotation_centers
                index = self._validation_annotation_index
            elif "tracking" in mode:
                if self.tracking_annotation_data_frame is None:
                    raise ValueError(
                        "annotation_path is required when annotated=True and tracking"
                    )
                c = self._tracking_annotation_centers
                index = self._tracking_annotation_index
            else:
                raise ValueError(
                    "Cascadia currently does not support evaluation mode for "
                    "de novo sequencing."
                )

            real_path = os.path.realpath(path)
            if real_path in c:
                centers, file_key = c[real_path], real_path
            else:
                centers, file_key = c.get(
                    os.path.basename(path), []
                ), os.path.basename(path)

            if not centers:
                logger.warning("No annotations for file %s, skipping", path)

            f_to_mzrt_to_pep = self._bin_centers(centers)
            cycle_time = self._get_cycle_time(path)
        else:
            f_to_mzrt_to_pep, _max_mz, _window_size, cycle_time = (
                self._get_centers(path)
            )

        prec_to_spec = self._extract_spectra(
            path,
            f_to_mzrt_to_pep,
            (self.scan_width + 1) * cycle_time,
        )

        if annotated:
            matched = {(mz, rt) for (mz, rt, _c) in prec_to_spec}
            for mz, rt, _ in centers:
                if (mz, rt) not in matched:
                    for seq, charge in index.get((file_key, mz, rt), []):
                        self._skip(
                            "no_scan_match",
                            seq,
                            charge,
                            mz,
                            rt,
                            path=path,
                            mode=mode,
                            reasons=reasons,
                            skipped_rows=skipped_rows,
                        )

        for key, value in prec_to_spec.items():
            prec, rt, _ = key

            if "ms1_scans" not in value:
                self._skip(
                    "no_ms1",
                    path=path,
                    mode=mode,
                    mz=prec,
                    rt=rt,
                    reasons=reasons,
                    skipped_rows=skipped_rows,
                )
                continue
            if "scans" not in value:
                self._skip(
                    "no_ms2",
                    path=path,
                    mode=mode,
                    mz=prec,
                    rt=rt,
                    reasons=reasons,
                    skipped_rows=skipped_rows,
                )
                continue

            scan_index = value.get("scan_index")

            scans = np.array(value["scans"], dtype=object)
            rts = np.array(value["rts"])
            ms1_scans = np.array(value["ms1_scans"], dtype=object)
            ms1_rts = np.array(value["ms1_rts"])
            window_width = value["window_width"]

            sorted_rt_idxs = np.argsort(np.abs(rts))[: self.scan_width]
            rts = rts[sorted_rt_idxs]
            scans = scans[sorted_rt_idxs]

            sorted_ms1_rt_idxs = np.argsort(np.abs(ms1_rts))[: self.scan_width]
            ms1_rts = ms1_rts[sorted_ms1_rt_idxs]
            ms1_scans = ms1_scans[sorted_ms1_rt_idxs]

            mz_array = []
            intensity_array = []
            scan_window_array = []
            ms_array = []

            for scan, cur_rt in zip(scans, rts):
                for mz, intensity in scan:
                    mz_array.append(mz)
                    intensity_array.append(intensity)
                    scan_window_array.append(cur_rt)
                    ms_array.append(2)

            for scan, cur_rt in zip(ms1_scans, ms1_rts):
                for mz, intensity in scan:
                    if abs(mz - prec) > window_width + 1:
                        continue

                    mz_array.append(mz)
                    intensity_array.append(intensity)
                    scan_window_array.append(cur_rt)
                    ms_array.append(1)

            base_record = {
                "peak_file": os.path.basename(path),
                "ms_level": self.ms_level,
                "precursor_mz": prec,
                "retention_time": rt,
                "mz_array": np.asarray(mz_array, dtype=np.float32),
                "intensity_array": np.asarray(
                    intensity_array, dtype=np.float32
                ),
                "scan_window_array": np.asarray(
                    scan_window_array, dtype=np.float32
                ),
                "ms_array": np.asarray(ms_array, dtype=np.int8),
            }

            if annotated:
                for seq, charge in self._annotate(
                    {**base_record, "peak_file": path}, index
                ):
                    if (
                        charge is None
                        or charge < 1
                        or charge > self.max_charge
                    ):
                        self._skip(
                            "bad_charge",
                            seq,
                            charge,
                            prec,
                            rt,
                            path=path,
                            mode=mode,
                            reasons=reasons,
                            skipped_rows=skipped_rows,
                        )
                        continue

                    record = dict(base_record)
                    record["seq"] = seq
                    record["precursor_charge"] = charge
                    record["scan_id"] = f"scan={scan_index}"

                    record = self._apply_preprocessing(
                        record, self.cascadia_preprocessing_fn
                    )
                    if record is None:
                        self._skip(
                            "preprocessing",
                            seq,
                            charge,
                            prec,
                            rt,
                            path=path,
                            mode=mode,
                            reasons=reasons,
                            skipped_rows=skipped_rows,
                        )
                        continue

                    coverage, frag_labels = self._annotate_fragments(record)
                    if coverage < self.min_fragment_coverage:
                        self._skip(
                            "coverage",
                            seq,
                            charge,
                            prec,
                            rt,
                            detail=round(coverage, 3),
                            path=path,
                            mode=mode,
                            reasons=reasons,
                            skipped_rows=skipped_rows,
                        )
                        continue

                    record["frag_labels"] = frag_labels
                    overall_records.append(record)

            else:
                for charge in self.valid_charge:
                    record = dict(base_record)
                    record["precursor_charge"] = charge
                    record["scan_id"] = f"scan={scan_index}"

                    record = self._apply_preprocessing(
                        record, self.cascadia_preprocessing_fn
                    )
                    if record is None:
                        continue

                    overall_records.append(record)

        if len(skipped_rows) > 0:
            logger.warning(
                "%d spectra were skipped due to missing MS1 or MS2 scans, low fragment coverage, or "
                "missing peptide annotations if annotated files for file %s",
                len(skipped_rows),
                path,
            )

        self._write_skips(path, mode, reasons, skipped_rows)
        return plr.DataFrame(overall_records)

    def _peptide_composition(self, seq):
        """Elemental composition via the tokenizer, or None if a token is unknown."""

        try:
            tokens = self.tokenizer.tokenize([seq], to_strings=True)[0]
        except Exception:
            logging.exception(
                "Failed to tokenize peptide sequence.\n"
                "Sequence repr: %r\n"
                "Sequence type: %s\n"
                "Sequence length: %s",
                seq,
                type(seq).__name__,
                len(seq) if hasattr(seq, "__len__") else "N/A",
            )
            raise

        letters, deltas = [], []
        for tok in tokens:
            if tok in _NTERM_DELTAS:
                deltas.append(_NTERM_DELTAS[tok])
                continue
            base, delta = _RESIDUE_DELTAS.get(tok, (tok, None))
            if base not in pyteomics.mass.std_aa_comp:
                return None
            letters.append(base)
            if delta:
                deltas.append(delta)

        comp = pyteomics.mass.Composition(
            sequence="".join(letters)
        )  # includes terminal H2O
        for d in deltas:
            comp += pyteomics.mass.Composition(d)

        # Check the formula against the tokenizer's own masses
        expected = sum(self.tokenizer.residues[t] for t in tokens) + 18.010565
        if (
            abs(pyteomics.mass.calculate_mass(composition=comp) - expected)
            > 0.01
        ):
            return None
        return dict(comp)

    def _isotope_peaks(self, seq, charge, n_top=3, n_peaks=6):
        """Top-n most intense peaks of the hypothetical isotope envelope.

        Returns (mz, intensity) float32 arrays sorted by m/z, or None.
        """
        comp = self._peptide_composition(seq)
        if comp is None or charge is None or charge <= 0:
            return None

        # charge=0 -> brainpy returns neutral masses; add protons ourselves.
        peaks = isotopic_variants(comp, npeaks=n_peaks, charge=0)
        peaks = sorted(peaks, key=lambda p: p.intensity, reverse=True)[:n_top]
        peaks = sorted(peaks, key=lambda p: p.mz)

        mz = np.array(
            [(p.mz + charge * PROTON) / charge for p in peaks],
            dtype=np.float32,
        )
        inten = np.array([p.intensity for p in peaks], dtype=np.float32)
        inten /= inten.max()  # relative to the most intense of the three
        return mz, inten

    def _dda_to_dataframe(self, path, mode):
        overall_records = []
        skipped_isotopes = 0
        reasons = Counter()
        skipped_rows = []

        if mode == "train":
            index = self._train_annotation_index
        elif "valid" in mode:
            index = self._validation_annotation_index
        elif "tracking" in mode:
            index = self._tracking_annotation_index
        else:
            index = None

        with pyteomics.mzml.MzML(str(path), use_index=False) as reader:
            for idx, spectrum in enumerate(reader):
                if spectrum.get("ms level") != 2:
                    continue

                mz_array = np.asarray(
                    spectrum.get("m/z array", []), dtype=np.float32
                )
                intensity_array = np.asarray(
                    spectrum.get("intensity array", []), dtype=np.float32
                )

                precursors = spectrum.get("precursorList", {}).get(
                    "precursor", []
                )
                prec = (
                    precursors[0]
                    .get("selectedIonList", {})
                    .get("selectedIon", [{}])[0]
                    .get("selected ion m/z")
                    if precursors
                    else None
                )

                rt = (
                    spectrum.get("scanList", {})
                    .get("scan", [{}])[0]
                    .get("scan start time")
                )

                base_record = {
                    "peak_file": os.path.basename(path),
                    "ms_level": 2,
                    "precursor_mz": prec,
                    "retention_time": rt,
                    "mz_array": mz_array,
                    "intensity_array": intensity_array,
                    "scan_window_array": np.zeros(
                        len(mz_array), dtype=np.float32
                    ),
                    "ms_array": np.full(len(mz_array), 2, dtype=np.int8),
                }

                # DDA is always annotated unless index is None (unannotated mode)
                if index is None:
                    annotations = [
                        (None, charge) for charge in self.valid_charge
                    ]
                else:
                    annotations = self._annotate(
                        {**base_record, "peak_file": path}, index
                    )

                if not annotations:
                    self._skip(
                        "annotate_miss",
                        path=path,
                        mode=mode,
                        mz=prec,
                        rt=rt,
                        reasons=reasons,
                        skipped_rows=skipped_rows,
                    )
                    continue

                for seq, charge in annotations:
                    if (
                        charge is None
                        or charge < 1
                        or charge > self.max_charge
                    ):
                        skipped_isotopes += 1
                        continue

                    record = dict(base_record)
                    record["seq"] = seq
                    record["precursor_charge"] = charge
                    record["scan_id"] = f"scan={idx}"

                    record = self._apply_preprocessing(
                        record, self.cascadia_preprocessing_fn
                    )
                    if record is None:
                        self._skip(
                            "preprocessing",
                            seq,
                            charge,
                            prec,
                            rt,
                            path=path,
                            mode=mode,
                            reasons=reasons,
                            skipped_rows=skipped_rows,
                        )
                        continue

                    # Only add isotope peaks when a sequence is available
                    if seq is not None:
                        iso = self._isotope_peaks(seq, charge, n_top=3)
                        if iso is None:
                            skipped_isotopes += 1
                        else:
                            iso_mz, iso_int = iso
                            n_iso = len(iso_mz)

                            record["mz_array"] = np.concatenate(
                                [iso_mz, record["mz_array"]]
                            )
                            record["intensity_array"] = np.concatenate(
                                [iso_int, record["intensity_array"]]
                            )
                            record["scan_window_array"] = np.concatenate(
                                [
                                    np.zeros(n_iso, dtype=np.float32),
                                    record["scan_window_array"],
                                ]
                            )
                            record["ms_array"] = np.concatenate(
                                [
                                    np.full(n_iso, 1, dtype=np.int8),
                                    record["ms_array"],
                                ]
                            )

                    if record["precursor_mz"] is not None and mode.startswith(
                        "train"
                    ):
                        record["precursor_mz"] = float(
                            record["precursor_mz"]
                            + self.rng.uniform(-10.0, 10.0)
                        )

                    overall_records.append(record)

        if len(skipped_rows) > 0:
            logger.warning(
                "%d spectra were skipped due to missing annotations or charge "
                "for file %s",
                len(skipped_rows),
                path,
            )

        if skipped_isotopes > 0:
            logger.warning(
                "%d PSMs had no isotope peaks added (unparsed modification or "
                "invalid charge) for file %s",
                skipped_isotopes,
                path,
            )

        self._write_skips(path, mode, reasons, skipped_rows)
        return plr.DataFrame(overall_records)

    def _compute_dataframes(self, paths, mode, annotated=False):
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]

        results = []

        for path in paths:
            acquisition_type = self._detect_acquisition_type(path)

            if acquisition_type == "dia":
                df = self._dia_to_dataframe(
                    path=path,
                    annotated=annotated,
                    mode=mode,
                )
            else:
                if not annotated and mode.startswith("train"):
                    raise ValueError(
                        "DDA data must be annotated for pretraining."
                    )

                df = self._dda_to_dataframe(
                    path=path,
                    mode=mode,
                )

            results.append(df)

        if not results:
            return plr.DataFrame()

        return plr.concat(results)

    def _apply_preprocessing(self, base_record, preprocessing_fn):
        """Run self.preprocessing_fn on a 4D record. Returns the updated
        record, or None if the spectrum was rejected (e.g. by
        _discard_low_quality)."""
        mz = base_record["mz_array"]
        intensity = base_record["intensity_array"]
        scan_window = base_record["scan_window_array"]
        ms_level_arr = base_record["ms_array"]

        sort_idx = np.argsort(mz, kind="stable")
        sorted_mz = mz[sort_idx]
        sorted_intensity = intensity[sort_idx]
        sorted_scan_window = scan_window[sort_idx]
        sorted_ms_level = ms_level_arr[sort_idx]

        n = len(sorted_mz)
        mz64 = sorted_mz.astype(np.float64)
        # Rank of each peak within its group of equal m/z values.
        new_group = np.r_[True, mz64[1:] != mz64[:-1]]
        group_start = np.maximum.accumulate(
            np.where(new_group, np.arange(n), 0)
        )
        unique_mz = mz64 + (np.arange(n) - group_start) * 1e-9

        spec = sus.MsmsSpectrum(
            mz=unique_mz,
            intensity=sorted_intensity,
            retention_time=base_record.get("retention_time"),
            precursor_mz=base_record.get("precursor_mz"),
            identifier=str(base_record["scan_id"]),
            precursor_charge=base_record.get("precursor_charge"),
        )

        try:
            for processor in preprocessing_fn:
                spec = processor(spec)
        except ValueError:
            return None

        # unique_mz is strictly increasing, so each surviving peak maps back
        # to exactly one input peak.
        keep_idx = np.searchsorted(unique_mz, spec.mz)
        if not np.array_equal(unique_mz[np.minimum(keep_idx, n - 1)], spec.mz):
            raise RuntimeError(
                "Preprocessing changed peak m/z values; cannot map peaks "
                "back to their scan labels."
            )

        base_record["mz_array"] = sorted_mz[
            keep_idx
        ]  # original, un-nudged values
        base_record["intensity_array"] = spec.intensity
        base_record["scan_window_array"] = sorted_scan_window[keep_idx]
        base_record["ms_array"] = sorted_ms_level[keep_idx]
        return base_record

    def _near(self, queries, sorted_ref, tol):
        """For each query value, is any value in sorted_ref within tol?"""
        if len(sorted_ref) == 0:
            return np.zeros(len(queries), dtype=bool)
        idx = np.searchsorted(sorted_ref, queries)
        left = sorted_ref[np.clip(idx - 1, 0, len(sorted_ref) - 1)]
        right = sorted_ref[np.clip(idx, 0, len(sorted_ref) - 1)]
        return (np.abs(queries - left) <= tol) | (
            np.abs(queries - right) <= tol
        )

    def _annotate_fragments(self, record, tol=0.05):
        """Annotates the fragments, applying a fixed tolerance of 0.05 Da"""

        peaks = np.asarray(record["mz_array"], dtype=np.float64)

        tokens = self.tokenizer.split(record["seq"])
        if (
            self.tokenizer.reverse
        ):  # split() returns C->N order when reverse=True
            tokens = tokens[::-1]

        # Separate terminal mods from residues; get per-residue mass deltas
        nterm_delta, cterm_delta = 0.0, 0.0
        bases, deltas = [], []
        for tok in tokens:
            if tok.endswith("-"):  # N-terminal mod, e.g. "[Acetyl]-"
                nterm_delta += self.tokenizer.residues[tok]
            elif tok.startswith("-"):  # C-terminal mod, e.g. "-[Amidated]"
                cterm_delta += self.tokenizer.residues[tok]
            else:
                base = tok[0]
                bases.append(base)
                deltas.append(
                    self.tokenizer.residues[tok]
                    - self.tokenizer.residues[base]
                )

        n = len(bases)
        cum = np.cumsum(deltas)  # cum[i-1] = mod mass in first i residues
        total = cum[-1] if n else 0.0

        # Theoretical b/y ions at charge 1 and 2 via fast_mass
        theo = {1: [], 2: []}
        for i in range(1, n):
            b_seq, y_seq = "".join(bases[:i]), "".join(bases[i:])
            b_delta = nterm_delta + cum[i - 1]  # N-term mod rides on b ions
            y_delta = (
                total - cum[i - 1]
            ) + cterm_delta  # C-term mod rides on y ions
            for z in (1, 2):
                theo[z].append(
                    pyteomics.mass.fast_mass(b_seq, ion_type="b", charge=z)
                    + b_delta / z
                )
                theo[z].append(
                    pyteomics.mass.fast_mass(y_seq, ion_type="y", charge=z)
                    + y_delta / z
                )

        # Per-peak label: 1 if the peak matches any charge-1 b/y ion
        frag_labels = self._near(
            peaks, np.sort(np.array(theo[1])), tol
        ).astype(np.int8)

        # Coverage: fraction of the 4 * (n - 1) theoretical ions with a peak within tol
        theoretical_ions = 4 * (n - 1)
        if theoretical_ions <= 0 or len(peaks) == 0:
            return 0.0, frag_labels

        all_theo = np.array(theo[1] + theo[2])
        observed = self._near(all_theo, np.sort(peaks), tol).sum()
        return observed / theoretical_ions, frag_labels

    def _bin_centers(self, centers):
        """Same structure _get_centers returns, built from (mz, rt, charge) tuples."""
        f_to_mzrt_to_pep = {1: {}}
        for mz, rt, charge in centers:
            key = (int(mz / 10), int(rt / 10))
            f_to_mzrt_to_pep[1].setdefault(key, []).append((mz, rt, charge))
        return f_to_mzrt_to_pep

    def _get_cycle_time(self, mzml_file):
        """Time between the first two MS1 scans (stops early)."""
        last_rt = None
        with pyteomics.mzml.read(
            str(mzml_file), decode_binary=False, use_index=False
        ) as reader:
            for spec in reader:
                if spec["ms level"] != 1:
                    continue
                cur_rt = self._convert_rt(spec["scanList"]["scan"][0])
                if last_rt is not None:
                    return cur_rt - last_rt
                last_rt = cur_rt
        raise ValueError(
            f"{mzml_file} does not contain at least two MS1 scans for DIA extraction"
        )

    def _build_annotation_index(self, annotation_data_frame):
        index = {}
        for row in annotation_data_frame.iter_rows(named=True):
            fp = row["file_path"]
            file_key = (
                os.path.realpath(fp)
                if os.path.isabs(fp)
                else os.path.normpath(fp)
            )
            key = (
                file_key,
                round(float(row["precursor_mz"]), 4),
                round(float(row["retention_time"]), 4),
            )
            index.setdefault(key, []).append((row["sequence"], row["charge"]))

        centers = {}
        for peak_file, mz, rt in index:
            centers.setdefault(peak_file, []).append((mz, rt, 1))
        return centers, index

    def _annotate(self, record, annotation_index):
        if record["precursor_mz"] is None:
            raise ValueError("Precursor m/z cannot be None for a spectra.")

        if record["retention_time"] is None:
            raise ValueError("Retention time cannot be None for a spectra.")

        peak_file = record["peak_file"]
        mz = round(float(record["precursor_mz"]), 4)
        rt = round(float(record["retention_time"]), 4)

        file_keys = (
            os.path.realpath(peak_file),
            os.path.basename(peak_file),
            os.path.normpath(peak_file),
        )

        for file_key in file_keys:
            hit = annotation_index.get((file_key, mz, rt))
            if hit:
                return hit

        logger.warning(
            "Unable to find any annotations for %s m/z and %s rt", mz, rt
        )
        return []

    def _select_top_peaks(self, spec, sqrt_passes=1):
        """Select the top-n most intense peaks, sort by m/z, scale intensities.

        Parameters
        ----------
        spec : dict
            A pyteomics mzML spectrum record.
        sqrt_passes : int
            Number of sqrt scaling passes. MS1 uses 2 (fourth-root) to
            compress its wider dynamic range; MS2 uses 1.

        Returns
        -------
        np.array
            Arrays of the m/z values and intensity values.
        """
        mzs = spec["m/z array"]
        intensities = spec["intensity array"]

        if self.max_peaks is not None and len(intensities) > self.max_peaks:
            # Find the top max_peaks without fully sorting all intensities.
            top_idx = np.argpartition(
                intensities,
                -self.max_peaks,
            )[-self.max_peaks :]
        else:
            top_idx = np.arange(len(intensities))

        mzs, intensities = mzs[top_idx], intensities[top_idx]

        mz_order = np.argsort(mzs)
        mzs, intensities = mzs[mz_order], intensities[mz_order]

        for _ in range(sqrt_passes):
            intensities = intensities**0.5

        if len(intensities):
            max_intensity = np.max(intensities)
            if max_intensity > 0:
                intensities = intensities / max_intensity
            else:
                raise ValueError("All intensities in a spectrum cannot be 0.")

        return mzs, intensities

    def _accumulate_scan(
        self,
        prec_to_spec,
        key,
        scans_key,
        rts_key,
        mzs,
        intensities,
        rt_offset,
        **extra,
    ):
        """Append one scan's selected peaks onto the record for `key`,
        creating it with any one-time metadata (extra) on first use."""
        entry = prec_to_spec.setdefault(key, {})

        for name, value in extra.items():
            entry.setdefault(name, value)

        entry.setdefault(scans_key, []).append(list(zip(mzs, intensities)))

        entry.setdefault(rts_key, []).append(rt_offset)

    def _extract_spectra(
        self, mzml_file, f_to_mzrt_to_pep, time_width
    ) -> dict[tuple, dict[str, tuple]]:
        """Creates a dictionary of precursors with at least one matched scan

        Parameters
        ----------
        mzml_file : Path
            A path to the mzML file.
        f_to_mzrt_to_pep : dict[int, dict[tuple[int, int], list[tuple[float, float, int]]]]
            Partitions of the file into 50,000 spectra chunks then separated based on m/z, RT and charge.
        time_width : int
            Width of scan.

        Returns
        -------
        dict[tuple, dict[str, tuple]]
            Dictionary keyed by m/z, retention time, and charge tuples with one entry per precursor in
            f_to_mzrt_to_pep that was matched to at least one scan in the mzML file.
        """
        prec_to_spec = {}
        bins_by_rt = {}
        rt_bins = max(1, int(np.ceil(time_width / 10)))
        n_incomplete = 0

        for part in f_to_mzrt_to_pep:
            for (scan_window, scan_rt), entries in f_to_mzrt_to_pep[
                part
            ].items():
                bins_by_rt.setdefault(scan_rt, {}).setdefault(
                    scan_window, []
                ).extend(entries)

        with pyteomics.mzml.read(str(mzml_file), use_index=False) as reader:
            for spec in reader:
                cur_rt = self._convert_rt(spec["scanList"]["scan"][0])

                if spec["ms level"] == 1:
                    mzs, intensities = self._select_top_peaks(
                        spec, sqrt_passes=2
                    )

                    for scan_rt in range(
                        int(cur_rt / 10) - rt_bins,
                        int(cur_rt / 10) + rt_bins + 1,
                    ):
                        for scan_window, entries in bins_by_rt.get(
                            scan_rt, {}
                        ).items():
                            for mz, rt, charge in entries:
                                if np.abs(rt - cur_rt) >= time_width:
                                    continue

                                self._accumulate_scan(
                                    prec_to_spec,
                                    (mz, rt, charge),
                                    "ms1_scans",
                                    "ms1_rts",
                                    mzs,
                                    intensities,
                                    cur_rt - rt,
                                    center_scan_id=spec.get("id", 0),
                                )

                elif spec["ms level"] == 2:
                    iso = self._isolation_window(spec)
                    if iso is None:
                        n_incomplete += 1
                        continue
                    window_center, lower_offset, upper_offset = iso

                    mzs, intensities = self._select_top_peaks(
                        spec, sqrt_passes=1
                    )

                    lo_bin = int((window_center - lower_offset) / 10) - 1
                    hi_bin = int((window_center + upper_offset) / 10) + 1

                    for scan_rt in range(
                        int(cur_rt / 10) - rt_bins,
                        int(cur_rt / 10) + rt_bins + 1,
                    ):
                        for scan_window in range(lo_bin, hi_bin):
                            for mz, rt, charge in bins_by_rt.get(
                                scan_rt, {}
                            ).get(scan_window, []):
                                in_mz = (
                                    window_center - lower_offset
                                    < mz
                                    < window_center + upper_offset
                                )

                                if not (
                                    in_mz and np.abs(rt - cur_rt) < time_width
                                ):
                                    continue

                                is_center = (
                                    abs(cur_rt - rt) < 1e-3
                                    and abs(window_center - mz) < 1e-3
                                )

                                self._accumulate_scan(
                                    prec_to_spec,
                                    (mz, rt, charge),
                                    "scans",
                                    "rts",
                                    mzs,
                                    intensities,
                                    cur_rt - rt,
                                    window_width=max(
                                        lower_offset, upper_offset
                                    ),
                                    **(
                                        {"scan_index": spec["index"]}
                                        if is_center
                                        else {}
                                    ),
                                )

        return prec_to_spec

    def _get_centers(self, mzml_file):
        f_to_mzrt_to_pep = {}
        max_mz = 0
        num_spectra = 0
        part = 0
        last_rt = None
        cycle_time = None
        window_size = None
        n_incomplete = 0
        with pyteomics.mzml.read(
            str(mzml_file), decode_binary=False, use_index=False
        ) as reader:
            for spec in reader:
                if spec["ms level"] == 1:
                    cur_rt = self._convert_rt(spec["scanList"]["scan"][0])

                    if last_rt is not None:
                        cycle_time = cur_rt - last_rt

                    last_rt = cur_rt
                if spec["ms level"] == 2:
                    iso = self._isolation_window(spec)
                    if iso is None:
                        n_incomplete += 1
                        continue
                    window_center, lower_offset, upper_offset = iso
                    window_size = upper_offset + lower_offset
                    cur_rt = self._convert_rt(spec["scanList"]["scan"][0])
                    if num_spectra % 50000 == 0:
                        part += 1
                        f_to_mzrt_to_pep[part] = {}

                    num_spectra += 1
                    key = (int(window_center / 10), int(cur_rt / 10))
                    max_mz = max(max_mz, int(window_center / 10))
                    if key in f_to_mzrt_to_pep[part]:
                        f_to_mzrt_to_pep[part][key].append(
                            (window_center, cur_rt, 1)
                        )
                    else:
                        f_to_mzrt_to_pep[part][key] = [
                            (window_center, cur_rt, 1)
                        ]

        if n_incomplete:
            logger.warning(
                "Skipped %d MS2 scans without a complete isolation window in %s",
                n_incomplete,
                mzml_file,
            )

        if cycle_time is None:
            raise ValueError(
                f"{mzml_file} does not contain at least two MS1 scans for DIA extraction"
            )

        if window_size is None:
            raise ValueError(
                f"{mzml_file} does not contain MS2 scans required for DIA extraction"
            )

        return f_to_mzrt_to_pep, max_mz, window_size, cycle_time

    def _make_loader(
        self, dataset: torch.utils.data.Dataset, shuffle: bool = False
    ) -> torch.utils.data.DataLoader:
        """
        Create a PyTorch DataLoader.

        Parameters
        ----------
        dataset : torch.utils.data.Dataset
            A PyTorch Dataset.
        shuffle : bool
            Option to shuffle the batches.

        Returns
        -------
        torch.utils.data.DataLoader
            A PyTorch DataLoader.
        """
        return DataLoader(
            dataset,
            batch_size=None,
            pin_memory=True,
            num_workers=self.n_workers,
            shuffle=shuffle,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the training DataLoader."""
        return self._make_loader(self.train_dataset, shuffle=self.shuffle)

    def val_dataloader(self) -> list:
        """Get validation DataLoaders.

        Returns one DataLoader per validation file, ordered with main
        files first (indices ``0..n_main_loaders-1``) followed by
        tracking-only files. Lightning dispatches each loader's
        batches with a ``dataloader_idx`` that maps 1-to-1 to the
        entries in ``val_stems``.

        Returns
        -------
        list of torch.utils.data.DataLoader
            One loader per validation and tracking file.
        """
        return [
            self._make_loader(ds)
            for ds in self.valid_datasets + self.tracking_datasets
        ]

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the test DataLoader."""
        return self._make_loader(self.test_dataset)

    def predict_dataloader(self) -> torch.utils.data.DataLoader:
        """Get the predict DataLoader."""
        return self._make_loader(self.test_dataset)

    def db_dataloader(self) -> torch.utils.data.DataLoader:
        """Get a special dataloader for DB search."""
        return self._make_loader(self.test_dataset)


def _discard_low_quality(
    spectrum: sus.MsmsSpectrum, min_peaks: int
) -> sus.MsmsSpectrum:
    """
    Discard low quality spectra.

    Spectra are considered low quality if:
    - They have fewer than 20 peaks.

    Parameters
    ----------
    spectrum : sus.MsmsSpectrum
        The spectrum to check for low quality.
    min_peaks : int
        The minimum number of peaks required for a spectrum to be
        considered high quality.

    Returns
    -------
    sus.MsmsSpectrum
        The spectrum if it is of high quality, otherwise None.

    Raises
    ------
    ValueError
        If the spectrum is of low quality.
    """
    if len(spectrum.mz) < min_peaks:
        raise ValueError("Insufficient number of peaks")
    return spectrum


def _scale_to_unit_norm(spectrum: sus.MsmsSpectrum) -> sus.MsmsSpectrum:
    """
    Scale fragment ion intensities to unit norm.

    Parameters
    ----------
    spectrum : sus.MsmsSpectrum
        The spectrum for which to scale the fragment ion intensities.

    Returns
    -------
    sus.MsmsSpectrum
        The spectrum with scaled fragment ion intensities.
    """
    spectrum._inner._intensity = spectrum.intensity / np.linalg.norm(
        spectrum.intensity
    )
    return spectrum
