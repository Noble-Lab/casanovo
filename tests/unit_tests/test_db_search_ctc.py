"""Tests for CTC database-search scoring."""

import itertools
import math
from unittest.mock import Mock, call

import pandas as pd
import pytest
import torch
from depthcharge.tokenizers import PeptideTokenizer

from casanovo.config import Config
from casanovo.denovo.db_search_ctc import CtcDbSpec2Pep, _ctc_log_likelihood


def test_candidate_batches():
    """Preserve candidate-to-spectrum indices across batches."""
    model = CtcDbSpec2Pep(dim_model=16, n_layers=1)
    model.protein_database = Mock()
    model.protein_database.get_candidates.side_effect = [
        ["ACD", "DCA"],
        [],
        ["PEPTLDEK", "PEPTIDEK", "PP"],
    ]

    assert list(model._candidate_batches([42.0, 84.0, 126.0], [1, 2, 3])) == [
        [(0, "ACD"), (0, "DCA"), (2, "PEPTLDEK")],
        [(2, "PEPTIDEK"), (2, "PP")],
    ]
    assert model.protein_database.get_candidates.call_args_list == [
        call(42.0, 1),
        call(84.0, 2),
        call(126.0, 3),
    ]


def test_db_ctc_alignment_probability():
    """Compare batched scores with exact alignment sums, including stop."""
    probs = torch.arange(1, 31, dtype=torch.float64).reshape(5, 6)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    targets = torch.tensor([[1, 2, 3, 4], [1, 1, 4, 0]])
    scores = _ctc_log_likelihood(
        probs.log().unsqueeze(1).expand(-1, 2, -1), targets, blank_token=5
    )
    for target, score in zip(targets, scores):
        peptide = tuple(token for token in target.tolist() if token)
        total = 0.0
        for path in itertools.product(range(6), repeat=len(probs)):
            collapsed = tuple(
                token for token, _ in itertools.groupby(path) if token != 5
            )
            if collapsed == peptide:
                total += math.prod(
                    probs[i, token].item() for i, token in enumerate(path)
                )
        assert score.exp().item() == pytest.approx(total, rel=1e-10)


def test_db_ctc_ranking(tiny_config, monkeypatch):
    tokenizer = PeptideTokenizer(
        residues=Config(tiny_config).residues, reverse=True, stop_token="$"
    )
    model = CtcDbSpec2Pep(
        tokenizer=tokenizer, dim_model=16, n_layers=1, decoder_frames=3
    )
    peptides = ["[Acetyl]-P", "PP"]
    candidates = {1: ["PP", "AAAA", "[Acetyl]-P"], 2: peptides, 3: ["AAAA"]}
    database = Mock()
    database.get_candidates.side_effect = lambda _, charge: candidates[charge]
    database.get_associated_protein.return_value = "UPI_FOOBAR"
    database.db_peptides = pd.DataFrame(
        {"calc_mass": [500.0, 500.0]}, index=peptides
    )
    model.protein_database = database

    logits = torch.full((3, 4, model.vocab_size), -30.0)
    first, second = tokenizer.tokenize(peptides, add_stop=True)
    logits[0, torch.arange(3), first] = 10.0
    logits[0, 3, model.blank_token] = 10.0
    logits[1, torch.arange(4), [second[0], model.blank_token, *second[1:]]] = (
        10.0
    )
    decode = Mock(return_value=(logits, None))
    monkeypatch.setattr(model, "_forward_step", decode)

    batch = {
        "peak_file": ["test.mgf"] * 3,
        "scan_id": ["0", "1", "2"],
        "precursor_charge": torch.tensor([1, 2, 3]),
        "precursor_mz": torch.tensor([401.0, 402.0, 403.0]),
    }
    matches = model.predict_step(batch)
    decode.assert_called_once_with(batch)
    assert [match.sequence for match in matches] == peptides
    assert all(match.protein == "UPI_FOOBAR" for match in matches)
    assert all(match.aa_scores == () for match in matches)
    assert all(match.peptide_score == pytest.approx(0.0) for match in matches)
