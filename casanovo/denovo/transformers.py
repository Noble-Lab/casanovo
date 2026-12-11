"""Transformer encoder and decoder for the de novo sequencing task."""

import dataclasses
import threading
from collections.abc import Callable

import torch
import torch.nn.functional as F
from depthcharge.encoders import FloatEncoder, PeakEncoder, PositionalEncoder
from depthcharge.tokenizers import Tokenizer
from depthcharge.transformers import (
    AnalyteTransformerDecoder,
    SpectrumTransformerEncoder,
)


@dataclasses.dataclass
class DecoderCache:
    """
    Attention keys and values for incremental decoding.

    Parameters
    ----------
    self_kv : list of tuple of torch.Tensor
        Per layer, the self-attention keys and values of all decoded
        positions, of shape (n_sequences, n_head, n_positions, d_head).
    cross_kv : list of tuple of torch.Tensor
        Per layer, the cross-attention keys and values of the memory,
        of shape (n_sequences, n_head, n_peaks, d_head).
    memory_mask : torch.Tensor of shape (n_sequences, 1, 1, n_peaks)
        True for the memory positions that can be attended to.
    memory_rows : torch.Tensor of shape (n_sequences,), optional
        The row of ``cross_kv`` and ``memory_mask`` for each sequence.
        The default is row i for sequence i.
    """

    self_kv: list[tuple[torch.Tensor, torch.Tensor]]
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]]
    memory_mask: torch.Tensor
    memory_rows: torch.Tensor | None = None

    def select(self, rows: torch.Tensor) -> "DecoderCache":
        """
        Return a cache with the given sequences, in the given order.

        Parameters
        ----------
        rows : torch.Tensor of shape (n_selected,)
            Indices of the sequences to keep. Indices can repeat.

        Returns
        -------
        DecoderCache
            The cache of the selected sequences.
        """
        selected = _get_select_rows()(
            self.self_kv,
            self.cross_kv,
            self.memory_mask,
            self.memory_rows,
            rows,
        )
        return self if selected is None else DecoderCache(*selected)


def _select_rows(
    self_kv: list[tuple[torch.Tensor, torch.Tensor]],
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
    memory_mask: torch.Tensor,
    memory_rows: torch.Tensor | None,
    rows: torch.Tensor,
) -> (
    tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        list[tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        torch.Tensor | None,
    ]
    | None
):
    """Select cache rows, see DecoderCache.select. None means all rows."""
    n_rows = self_kv[0][0].shape[0]
    if rows.shape[0] == n_rows and torch.equal(
        rows, torch.arange(n_rows, device=rows.device)
    ):
        return None
    new_self_kv = [(k[rows], v[rows]) for k, v in self_kv]
    if memory_rows is not None:
        rows = memory_rows[rows]
    # Copying the cross-attention keys and values is expensive, so unused
    # rows stay until less than half of the rows are in use.
    if 2 * rows.shape[0] >= memory_mask.shape[0] and bool(
        torch.all(rows[1:] > rows[:-1])
    ):
        return new_self_kv, cross_kv, memory_mask, rows
    new_cross_kv = [(k[rows], v[rows]) for k, v in cross_kv]
    return new_self_kv, new_cross_kv, memory_mask[rows], None


def _decode_layers(
    embedding: torch.Tensor,
    position_encoding: torch.Tensor,
    self_kv: list[tuple[torch.Tensor, torch.Tensor]],
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
    memory_mask: torch.Tensor,
    memory_rows: torch.Tensor | None,
    weights: list[list[torch.Tensor]],
    final: list[torch.Tensor],
    n_head: int,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """
    Score the next token through post-norm decoder layers in eval mode.

    ``weights`` holds per layer the self-attention input and output
    projections, the cross-attention input and output projections, the
    two feed-forward layers and the three layer norms. ``final`` holds
    the weight and bias of the output layer.
    """
    x = embedding[:, None, :] + position_encoding
    n, d = x.shape[0], x.shape[2]
    d_head = d // n_head
    new_self_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, w in enumerate(weights):
        q, k, v = F.linear(x, w[0], w[1]).chunk(3, dim=-1)
        k_cache, v_cache = self_kv[i]
        k = torch.cat(
            [k_cache, k.view(n, 1, n_head, d_head).transpose(1, 2)], dim=2
        )
        v = torch.cat(
            [v_cache, v.view(n, 1, n_head, d_head).transpose(1, 2)], dim=2
        )
        new_self_kv.append((k, v))
        q = q.view(n, 1, n_head, d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = F.linear(out.transpose(1, 2).flatten(2), w[2], w[3])
        x = F.layer_norm(x + out, [d], w[12], w[13], 1e-5)

        q = F.linear(x, w[4][:d], w[5][:d])
        q = q.view(n, 1, n_head, d_head).transpose(1, 2)
        k, v = cross_kv[i]
        if memory_rows is None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=memory_mask
            )
        else:
            q_all = q.new_zeros([k.shape[0], n_head, 1, d_head])
            q_all[memory_rows] = q
            out = F.scaled_dot_product_attention(
                q_all, k, v, attn_mask=memory_mask
            )[memory_rows]
        out = F.linear(out.transpose(1, 2).flatten(2), w[6], w[7])
        x = F.layer_norm(x + out, [d], w[14], w[15], 1e-5)

        out = F.linear(F.relu(F.linear(x, w[8], w[9])), w[10], w[11])
        x = F.layer_norm(x + out, [d], w[16], w[17], 1e-5)
    return F.linear(x[:, 0], final[0], final[1]), new_self_kv


_scripted = {}
_script_lock = threading.Lock()


def _script(fn):
    """Compile a decoding function once with TorchScript."""
    with _script_lock:
        if fn not in _scripted:
            _scripted[fn] = torch.jit.script(fn)
    return _scripted[fn]


def _get_decode_layers():
    return _script(_decode_layers)


def _get_select_rows():
    return _script(_select_rows)


class PeptideDecoder(AnalyteTransformerDecoder):
    """
    A transformer decoder for peptide sequences.

    Parameters
    ----------
    n_tokens : int
        The number of tokens used to tokenize peptide sequences.
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass
        spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``nhead``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the
        Transformer layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    positional_encoder : PositionalEncoder or bool, optional
        The positional encodings to use for the amino acid sequence. If
        ``True``, the default positional encoder is used. ``False``
        disables positional encodings, typically only for ablation
        tests.
    padding_int : int or None, optional
        The index that represents padding in the input sequence.
        Required only if ``n_tokens`` was provided as an ``int``.
    max_charge : int, optional
        The maximum charge state for peptide sequences.
    """

    def __init__(
        self,
        n_tokens: int | Tokenizer,
        d_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        positional_encoder: PositionalEncoder | bool = True,
        padding_int: int | None = None,
        max_charge: int = 4,
    ) -> None:
        """Initialize a PeptideDecoder."""

        super().__init__(
            n_tokens=n_tokens,
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            positional_encoder=positional_encoder,
            padding_int=padding_int,
        )

        self.charge_encoder = torch.nn.Embedding(max_charge, d_model)
        self.mass_encoder = FloatEncoder(d_model)

        # Override the output layer to have +1 in the second dimension
        # compared to the AnalyteTransformerDecoder to account for
        # padding as a possible class (=0) and avoid problems during
        # beam search decoding.
        self.final = torch.nn.Linear(
            d_model, self.token_encoder.num_embeddings
        )

    def global_token_hook(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        **kwargs: dict,
    ) -> torch.Tensor:
        """
        Override global_token_hook to include precursor information.

        Parameters
        ----------
        *args :
        tokens : list of str, torch.Tensor, or None
            The partial molecular sequences for which to predict the
            next token. Optionally, these may be the token indices
            instead of a string.
        precursors : torch.Tensor
            Precursor information.
        *args : torch.Tensor
            Additional data passed with the batch.
        **kwargs : dict
            Additional data passed with the batch.

        Returns
        -------
        torch.Tensor of shape (batch_size, d_model)
            The global token representations.
        """
        masses = self.mass_encoder(precursors[:, None, 0]).squeeze(1)
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges
        return precursors

    def start_decoding(
        self,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DecoderCache]:
        """
        Score the next token and create the cache to decode the rest.

        The scores are the same as the last position from ``forward``.

        Parameters
        ----------
        precursors : torch.Tensor of shape (n_sequences, 3)
            Precursor information.
        memory : torch.Tensor of shape (n_sequences, n_peaks, d_model)
            The representations from the spectrum encoder.
        memory_key_padding_mask : torch.Tensor of shape
            (n_sequences, n_peaks)
            True for the memory positions that are padding.
        tokens : torch.Tensor of shape (n_sequences, n_decoded), optional
            The tokens decoded so far. The default is no tokens.

        Returns
        -------
        scores : torch.Tensor of shape (n_sequences, n_tokens)
            The raw scores for the next token.
        cache : DecoderCache
            The cache to pass to ``decode_step``.
        """
        n_head, d_head = self.nhead, self.d_model // self.nhead
        no_keys = memory.new_empty(memory.shape[0], n_head, 0, d_head)
        self_kv, cross_kv = [], []
        for layer in self.transformer_decoder.layers:
            cross_attn = layer.multihead_attn
            _, w_k, w_v = cross_attn.in_proj_weight.chunk(3)
            _, b_k, b_v = cross_attn.in_proj_bias.chunk(3)
            k = self._split_heads(F.linear(memory, w_k, b_k))
            v = self._split_heads(F.linear(memory, w_v, b_v))
            self_kv.append((no_keys, no_keys))
            cross_kv.append((k, v))
        cache = DecoderCache(
            self_kv, cross_kv, ~memory_key_padding_mask[:, None, None, :]
        )

        global_token = self.global_token_hook(None, precursors)
        scores = self._score_next(global_token, cache)
        if tokens is not None:
            for token in tokens.T:
                scores = self.decode_step(token, cache)
        return scores, cache

    def decode_step(
        self, tokens: torch.Tensor, cache: DecoderCache
    ) -> torch.Tensor:
        """
        Score the next token from the last decoded token.

        The scores are the same as the last position from ``forward``.
        The cache is updated in place.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_sequences,)
            The last decoded token of each sequence.
        cache : DecoderCache
            The cache from ``start_decoding`` or the previous step.

        Returns
        -------
        torch.Tensor of shape (n_sequences, n_tokens)
            The raw scores for the next token.
        """
        return self._score_next(self.token_encoder(tokens), cache)

    def _score_next(
        self, embedding: torch.Tensor, cache: DecoderCache
    ) -> torch.Tensor:
        """Run one position through the post-norm layers in eval mode."""
        n_decoded = cache.self_kv[0][0].shape[2]
        position_encoding = self._position_encoding(n_decoded, embedding)
        layers = self.transformer_decoder.layers
        if all(
            not layer.norm_first
            and layer.activation is F.relu
            and layer.norm1.eps == layer.norm2.eps == layer.norm3.eps == 1e-5
            for layer in layers
        ):
            # One TorchScript call runs all layers without the GIL, so
            # that beam search scales across threads.
            weights = [
                [
                    layer.self_attn.in_proj_weight,
                    layer.self_attn.in_proj_bias,
                    layer.self_attn.out_proj.weight,
                    layer.self_attn.out_proj.bias,
                    layer.multihead_attn.in_proj_weight,
                    layer.multihead_attn.in_proj_bias,
                    layer.multihead_attn.out_proj.weight,
                    layer.multihead_attn.out_proj.bias,
                    layer.linear1.weight,
                    layer.linear1.bias,
                    layer.linear2.weight,
                    layer.linear2.bias,
                    layer.norm1.weight,
                    layer.norm1.bias,
                    layer.norm2.weight,
                    layer.norm2.bias,
                    layer.norm3.weight,
                    layer.norm3.bias,
                ]
                for layer in layers
            ]
            scores, cache.self_kv = _get_decode_layers()(
                embedding,
                position_encoding,
                cache.self_kv,
                cache.cross_kv,
                cache.memory_mask,
                cache.memory_rows,
                weights,
                [self.final.weight, self.final.bias],
                self.nhead,
            )
            return scores
        x = embedding[:, None, :] + position_encoding
        for i, layer in enumerate(layers):
            self_attn = layer.self_attn
            q, k, v = F.linear(
                x, self_attn.in_proj_weight, self_attn.in_proj_bias
            ).chunk(3, dim=-1)
            k_cache, v_cache = cache.self_kv[i]
            k = torch.cat([k_cache, self._split_heads(k)], dim=2)
            v = torch.cat([v_cache, self._split_heads(v)], dim=2)
            cache.self_kv[i] = (k, v)
            out = self._attend(self._split_heads(q), k, v, self_attn.out_proj)
            x = layer.norm1(x + out)

            cross_attn = layer.multihead_attn
            w_q = cross_attn.in_proj_weight.chunk(3)[0]
            b_q = cross_attn.in_proj_bias.chunk(3)[0]
            q = self._split_heads(F.linear(x, w_q, b_q))
            k, v = cache.cross_kv[i]
            if cache.memory_rows is None:
                out = self._attend(
                    q, k, v, cross_attn.out_proj, cache.memory_mask
                )
            else:
                q_all = q.new_zeros(len(k), *q.shape[1:])
                q_all[cache.memory_rows] = q
                out = F.scaled_dot_product_attention(
                    q_all, k, v, attn_mask=cache.memory_mask
                )[cache.memory_rows]
                out = cross_attn.out_proj(out.transpose(1, 2).flatten(2))
            x = layer.norm2(x + out)

            out = layer.linear2(layer.activation(layer.linear1(x)))
            x = layer.norm3(x + out)
        return self.final(x[:, 0])

    def _position_encoding(
        self, position: int, like: torch.Tensor
    ) -> torch.Tensor:
        """The positional encoding of one position, of shape (1, 1, d)."""
        key = (position, like.dtype, like.device)
        cache = self.__dict__.setdefault("_position_encodings", {})
        if key not in cache or torch.is_grad_enabled():
            # The positional encoder adds its encoding to the input.
            zeros = like.new_zeros(1, position + 1, like.shape[-1])
            encoding = self.positional_encoder(zeros)[:, -1:]
            if any(True for _ in self.positional_encoder.parameters()):
                return encoding
            cache[key] = encoding
        return cache[key]

    @staticmethod
    def _attend(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out_proj: torch.nn.Linear,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scaled dot-product attention over heads, then projection."""
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out_proj(out.transpose(1, 2).flatten(2))

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(n, length, d_model) -> (n, n_head, length, d_head)."""
        return x.unflatten(-1, (self.nhead, -1)).transpose(1, 2)


class SpectrumEncoder(SpectrumTransformerEncoder):
    """
    A Transformer encoder for input mass spectra.

    Parameters
    ----------
    d_model : int, optional
        The latent dimensionality to represent peaks in the mass
        spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``d_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the
        Transformer layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : PeakEncoder or bool, optional
        The function to encode the (m/z, intensity) tuples of each mass
        spectrum. `True` uses the default sinusoidal encoding and `False`
        instead performs a 1 to `d_model` learned linear projection.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        dropout: float = 0,
        peak_encoder: PeakEncoder | Callable | bool = True,
    ):
        """Initialize a SpectrumEncoder."""
        super().__init__(
            d_model, n_head, dim_feedforward, n_layers, dropout, peak_encoder
        )

        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, d_model))

    def global_token_hook(
        self,
        mz_array: torch.Tensor,
        intensity_array: torch.Tensor,
        *args: torch.Tensor,
        **kwargs: dict,
    ) -> torch.Tensor:
        """
        Override global_token_hook to include latent_spectrum parameter.

        Parameters
        ----------
        mz_array : torch.Tensor of shape (n_spectra, max_peaks)
            The zero-padded m/z dimension for a batch of mass spectra.
        intensity_array : torch.Tensor of shape (n_spectra, max_peaks)
            The zero-padded intensity dimension for a batch of mass
            spectra.
        *args : torch.Tensor
            Additional data passed with the batch.
        **kwargs : dict
            Additional data passed with the batch.

        Returns
        -------
        torch.Tensor of shape (batch_size, d_model)
            The precursor representations.

        """
        return self.latent_spectrum.squeeze(0).expand(mz_array.shape[0], -1)
