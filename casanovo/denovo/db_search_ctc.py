"""Database search scores from the non-autoregressive CTC decoder."""

import collections
import math
from collections.abc import Iterator, Sequence

import numpy as np
import torch
import tqdm

from ..data import psm
from ..data.db_utils import PROTON
from .model import DbSpec2Pep, _ctc_log_probs


class CtcDbSpec2Pep(DbSpec2Pep):
    """Rank mass-matched peptides by their CTC log likelihood."""

    @torch.inference_mode()
    def predict_step(
        self, batch: dict[str, torch.Tensor], *args
    ) -> list[psm.PepSpecMatch]:
        """Decode each spectrum once and score all its database candidates."""
        logits, _ = self._forward_step(batch)
        log_probs = _ctc_log_probs(logits)
        # PyTorch's CTC loss has no MPS kernel.
        if log_probs.device.type == "mps":
            log_probs = log_probs.cpu()

        precursor_mzs = batch["precursor_mz"].tolist()
        charges = batch["precursor_charge"].tolist()
        predictions = collections.defaultdict(list)

        for candidates in self._candidate_batches(precursor_mzs, charges):
            indices, peptides = zip(*candidates)
            spectrum_indices = torch.tensor(
                indices, dtype=torch.long, device=log_probs.device
            )
            targets = self.tokenizer.tokenize(
                list(peptides), add_stop=True
            ).to(log_probs.device)
            scores = _ctc_log_likelihood(
                log_probs.index_select(1, spectrum_indices),
                targets,
                self.blank_token,
            ).tolist()

            for i, peptide, score in zip(indices, peptides, scores):
                # A target with no valid alignment has log likelihood -inf.
                if not math.isfinite(score):
                    continue
                spectrum_id = (batch["peak_file"][i], batch["scan_id"][i])
                predictions[spectrum_id].append(
                    psm.PepSpecMatch(
                        sequence=peptide,
                        spectrum_id=spectrum_id,
                        peptide_score=score,
                        charge=int(charges[i]),
                        calc_mz=np.nan,
                        exp_mz=precursor_mzs[i],
                        aa_scores=(),
                    )
                )

        matches = [
            match
            for spectrum_matches in predictions.values()
            for match in sorted(
                spectrum_matches,
                key=lambda match: match.peptide_score,
                reverse=True,
            )[: self.top_match]
        ]

        for match in matches:
            match.protein = self.protein_database.get_associated_protein(
                match.sequence
            )
            calc_mass = self.protein_database.db_peptides.loc[
                match.sequence, "calc_mass"
            ]
            match.calc_mz = float(calc_mass) / match.charge + PROTON

        return matches

    def _candidate_batches(
        self, precursor_mzs: Sequence[float], charges: Sequence[int]
    ) -> Iterator[list[tuple[int, str]]]:
        """Batch spectrum indices and original FASTA peptide strings."""
        candidates = [
            (i, peptide)
            for i, (mz, charge) in enumerate(zip(precursor_mzs, charges))
            for peptide in self.protein_database.get_candidates(mz, charge)
        ]
        if not candidates:
            return

        batch_size = len(precursor_mzs)
        with tqdm.tqdm(
            total=len(candidates),
            desc="Scoring candidates",
            unit="PSM",
            leave=False,
        ) as progress:
            for start in range(0, len(candidates), batch_size):
                batch = candidates[start : start + batch_size]
                yield batch
                progress.update(len(batch))


def _ctc_log_likelihood(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    blank_token: int,
) -> torch.Tensor:
    """Return the summed CTC alignment probability in log space.

    Frame log probabilities are time first, as returned by
    ``_ctc_log_probs``. Targets include the stop token and are right-padded
    with token 0.
    """
    target_lengths = (targets != 0).sum(dim=1)
    input_lengths = torch.full_like(target_lengths, log_probs.shape[0])
    return -torch.nn.functional.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank_token,
        reduction="none",
        zero_infinity=False,
    )
