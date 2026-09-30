# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from typing import Any, Dict, List, Optional, Tuple, NamedTuple
import torch
import torch.nn as nn
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from scipy.spatial import transform

from esm.data import Alphabet

from .features import DihedralFeatures
from .gvp_encoder import GVPEncoder
from .gvp_utils import unflatten_graph
from .gvp_transformer_encoder import GVPTransformerEncoder
from .transformer_decoder import TransformerDecoder
from .util import rotate, CoordBatchConverter 


class GVPTransformerModel(nn.Module):
    """
    GVP-Transformer inverse folding model.

    Architecture: Geometric GVP-GNN as initial layers, followed by
    sequence-to-sequence Transformer encoder and decoder.
    """

    def __init__(self, args, alphabet):
        super().__init__()
        encoder_embed_tokens = self.build_embedding(
            args, alphabet, args.encoder_embed_dim,
        )
        decoder_embed_tokens = self.build_embedding(
            args, alphabet, args.decoder_embed_dim, 
        )
        encoder = self.build_encoder(args, alphabet, encoder_embed_tokens)
        decoder = self.build_decoder(args, alphabet, decoder_embed_tokens)
        self.args = args
        self.encoder = encoder
        self.decoder = decoder

    @classmethod
    def build_encoder(cls, args, src_dict, embed_tokens):
        encoder = GVPTransformerEncoder(args, src_dict, embed_tokens)
        return encoder

    @classmethod
    def build_decoder(cls, args, tgt_dict, embed_tokens):
        decoder = TransformerDecoder(
            args,
            tgt_dict,
            embed_tokens,
        )
        return decoder

    @classmethod
    def build_embedding(cls, args, dictionary, embed_dim):
        num_embeddings = len(dictionary)
        padding_idx = dictionary.padding_idx
        emb = nn.Embedding(num_embeddings, embed_dim, padding_idx)
        nn.init.normal_(emb.weight, mean=0, std=embed_dim ** -0.5)
        nn.init.constant_(emb.weight[padding_idx], 0)
        return emb

    def forward(
        self,
        coords,
        padding_mask,
        confidence,
        prev_output_tokens,
        return_all_hiddens: bool = False,
        features_only: bool = False,
    ):
        encoder_out = self.encoder(coords, padding_mask, confidence,
            return_all_hiddens=return_all_hiddens)
        logits, extra = self.decoder(
            prev_output_tokens,
            encoder_out=encoder_out,
            features_only=features_only,
            return_all_hiddens=return_all_hiddens,
        )
        return logits, extra
    
    def sample(self, coords, partial_seq=None, temperature=1.0, confidence=None, device=None):
        """
        Samples sequences based on multinomial sampling (no beam search).

        Args:
            coords: L x 3 x 3 list representing one backbone
            partial_seq: Optional, partial sequence with mask tokens if part of
                the sequence is known
            temperature: sampling temperature, use low temperature for higher
                sequence recovery and high temperature for higher diversity
            confidence: optional length L list of confidence scores for coordinates
        """
        L = len(coords)
        # Convert to batch format
        batch_converter = CoordBatchConverter(self.decoder.dictionary)
        batch_coords, confidence, _, _, padding_mask = (
            batch_converter([(coords, confidence, None)], device=device)
        )
        
        # Start with prepend token
        mask_idx = self.decoder.dictionary.get_idx('<mask>')
        sampled_tokens = torch.full((1, 1+L), mask_idx, dtype=int)
        sampled_tokens[0, 0] = self.decoder.dictionary.get_idx('<cath>')
        if partial_seq is not None:
            for i, c in enumerate(partial_seq):
                sampled_tokens[0, i+1] = self.decoder.dictionary.get_idx(c)
            
        # Save incremental states for faster sampling
        incremental_state = dict()
        
        # Run encoder only once
        encoder_out = self.encoder(batch_coords, padding_mask, confidence)
        
        # Make sure all tensors are on the same device if a GPU is present
        if device:
            sampled_tokens = sampled_tokens.to(device)
        
        # Decode one token at a time
        for i in range(1, L+1):
            logits, _ = self.decoder(
                sampled_tokens[:, :i], 
                encoder_out,
                incremental_state=incremental_state,
            )
            logits = logits[0].transpose(0, 1)
            logits /= temperature
            probs = F.softmax(logits, dim=-1)
            if sampled_tokens[0, i] == mask_idx:
                sampled_tokens[:, i] = torch.multinomial(probs, 1).squeeze(-1)
        sampled_seq = sampled_tokens[0, 1:]
        
        # Convert back to string via lookup
        return ''.join([self.decoder.dictionary.get_tok(a) for a in sampled_seq])




class ESMIFFiLM(nn.Module):
    """
    ESM-IF model with optional ESM-conditioned FiLM.

    Without FiLM:
        PDB -> ESM-IF Encoder -> Decoder

    With MLP FiLM:
        PDB -> ESM-IF Encoder -> FiLM -> Decoder
                                  ^
                                  |
                            ESM embeddings

    FiLM formulation matches the ProteinMPNN implementation:
        gamma = tanh(gamma)
        h = h * (1 + gate * gamma) + gate * beta
    """

    def __init__(
        self,
        base_model,
        esm_dim,
        use_esm_film=False,
        esm_film_type="mlp",
        dropout=0.1,
        film_gate_init=0.0,
    ):
        super().__init__()

        self.base = base_model
        self.use_esm_film = use_esm_film
        self.esm_film_type = esm_film_type

        # ESM-IF encoder hidden dimension
        hidden_dim = base_model.encoder.embed_tokens.embedding_dim

        if self.use_esm_film:
            if self.esm_film_type == "mlp":
                self.esm_film = nn.Sequential(
                    nn.LayerNorm(esm_dim),
                    nn.Linear(esm_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                )
            else:
                raise ValueError(f"Unknown esm_film_type: {self.esm_film_type}")

            self.film_gate = nn.Parameter(torch.tensor(float(film_gate_init)))

    def apply_esm_film(self, h, esm_emb, padding_mask):
        """
        h:            [B, T, H]   encoder output, batch-first, T = L + 2
        esm_emb:      [B, L, D]   per-residue ESM embeddings
        padding_mask: [B, T]      True = padding (fairseq convention)
        """
        film_params = self.esm_film(esm_emb)             # [B, L, 2H]
        gamma, beta = film_params.chunk(2, dim=-1)       # [B, L, H] each

        # Bound gamma, exactly as in the ProteinMPNN implementation.
        gamma = torch.tanh(gamma)

        # --------------------------------------------------------
        # Align ESM residue positions with the ESM-IF encoder output.
        #
        #   ESM embedding : [res1 ... resL]
        #   ESM-IF encoder: [extra, res1 ... resL, extra]
        #
        # CoordBatchConverter pads the coordinates by one position at
        # each end, so T = L + 2 and residues occupy indices 1..T-2.
        # Boundary positions get zero gamma/beta -> exact identity.
        # --------------------------------------------------------
        B, T, H = h.shape
        L = gamma.size(1)

        if T != L + 2:
            raise RuntimeError(
                f"ESM/ESM-IF length mismatch: ESM embedding L={L}, "
                f"encoder output T={T}; expected T={L + 2}."
            )

        gamma_aligned = torch.zeros(B, T, H, dtype=gamma.dtype, device=gamma.device)
        beta_aligned = torch.zeros(B, T, H, dtype=beta.dtype, device=beta.device)

        gamma_aligned[:, 1:-1, :] = gamma
        beta_aligned[:, 1:-1, :] = beta

        # Zero out padded positions (fairseq: True = pad)
        valid = (~padding_mask).to(h.dtype).unsqueeze(-1)     # [B, T, 1]
        gamma_aligned = gamma_aligned * valid
        beta_aligned = beta_aligned * valid

        gate = torch.sigmoid(self.film_gate)
        return h * (1.0 + gate * gamma_aligned) + gate * beta_aligned

    def forward(
        self,
        coords,
        padding_mask,
        confidence,
        prev_output_tokens,
        esm_emb=None,
        **kw,
    ):
        encoder_out = self.base.encoder(coords, padding_mask, confidence)

        if self.use_esm_film and esm_emb is not None:
            h = encoder_out["encoder_out"][0]        # [T, B, H]
            h = h.transpose(0, 1)                    # -> [B, T, H]

            h = self.apply_esm_film(h, esm_emb, padding_mask)

            encoder_out["encoder_out"][0] = h.transpose(0, 1)   # back to [T, B, H]

        return self.base.decoder(
            prev_output_tokens,
            encoder_out=encoder_out,
            **kw,
        )