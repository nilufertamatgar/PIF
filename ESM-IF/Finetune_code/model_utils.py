import numpy as np

import torch
import torch.nn.functional as F

import esm
import torch
import torch.nn as nn
import torch.nn.functional as F
from esm.inverse_folding.util import CoordBatchConverter 

# From DPO Code: https://github.com/eric-mitchell/direct-preference-optimization/blob/main/utils.py
def disable_dropout(model: torch.nn.Module):
    """Disable dropout in a model."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0

def prepare_input(model, coords, seqs, alphabet=None, batch_converter=None, device=None):
    if device is None: device = next(model.parameters()).device
    if alphabet is None: alphabet = model.decoder.dictionary
    if batch_converter is None: batch_converter = CoordBatchConverter(alphabet)

    if isinstance(seqs, str):
        seqs = [seqs]
    if isinstance(coords, np.ndarray) and coords.ndim == 3:
        coords = [coords]
    
    batch = [(coord, None, seq) for coord, seq in zip(coords, seqs)]
    
    # coords=tensor[B, L_max+2, 3,3], confidence=tensor([B, L_max+2], tokens=tensor[B, L_max+1], padding_mask=tensor[B,L_max+2])
    coords, confidence, strs, tokens, padding_mask = batch_converter(batch, device=device)
    
    prev_output_tokens = tokens[:, :-1].to(device) # tensor[B, L_max]
    target = tokens[:, 1:].to(device=device, dtype=torch.long)
    target_padding_mask = (target == alphabet.padding_idx)

    return coords, confidence, strs, padding_mask, prev_output_tokens, target, target_padding_mask


# def forward_logits(model, coords, seqs, alphabet=None, batch_converter=None, device=None,esm_emb=None):
#     coords, confidence, strs, padding_mask, prev_output_tokens, target, target_padding_mask = prepare_input(model, coords, seqs, alphabet, batch_converter, device)
#     logits, _ = model.forward(coords, padding_mask, confidence, prev_output_tokens,esm_emb=esm_emb) # [B, V, L]
#     return logits, target, target_padding_mask

# def forward_logits(model, coords, seqs, alphabet=None, batch_converter=None, device=None, esm_emb=None):
#     coords, confidence, strs, padding_mask, prev_output_tokens, target, target_padding_mask = prepare_input(model, coords, seqs, alphabet, batch_converter, device)

#     # A plain GVPTransformerModel has no esm_emb parameter, so only pass the
#     # keyword when there's actually an embedding to pass.
#     if esm_emb is not None:
#         logits, _ = model.forward(coords, padding_mask, confidence, prev_output_tokens, esm_emb=esm_emb)
#     else:
#         logits, _ = model.forward(coords, padding_mask, confidence, prev_output_tokens)

#     return logits, target, target_padding_mask

def forward_logits(model, coords, seqs, alphabet=None, batch_converter=None, device=None, esm_emb=None):
    coords, confidence, strs, padding_mask, prev_output_tokens, target, target_padding_mask = prepare_input(model, coords, seqs, alphabet, batch_converter, device)

    # A plain GVPTransformerModel has no esm_emb parameter, so only pass the
    # keyword when there's actually an embedding to pass.
    if esm_emb is not None:
        logits, _ , class_logits = model.forward(coords, padding_mask, confidence, prev_output_tokens, esm_emb=esm_emb)
    else:
        logits, _, class_logits = model.forward(coords, padding_mask, confidence, prev_output_tokens)

    return logits, target, target_padding_mask,class_logits

# Modified model.sample to output logit (+ option to not sample, but take argmax)
def sample_with_logit(model, coords, partial_seq=None, temperature=1.0, confidence=None, device=None):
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
    batch_converter = CoordBatchConverter(model.decoder.dictionary)
    batch_coords, confidence, _, _, padding_mask = (
        batch_converter([(coords, confidence, None)], device=device)
    )

    logits_list = [] # Added
    
    # Start with prepend token
    mask_idx = model.decoder.dictionary.get_idx('<mask>')
    sampled_tokens = torch.full((1, 1+L), mask_idx, dtype=int)
    sampled_tokens[0, 0] = model.decoder.dictionary.get_idx('<cath>')
    if partial_seq is not None:
        for i, c in enumerate(partial_seq):
            sampled_tokens[0, i+1] = model.decoder.dictionary.get_idx(c)
        
    # Save incremental states for faster sampling
    incremental_state = dict()
    
    # Run encoder only once
    encoder_out = model.encoder(batch_coords, padding_mask, confidence)
    
    # Make sure all tensors are on the same device if a GPU is present
    if device:
        sampled_tokens = sampled_tokens.to(device)
    
    # Decode one token at a time
    for i in range(1, L+1):
        logits, _ = model.decoder(
            sampled_tokens[:, :i], 
            encoder_out,
            incremental_state=incremental_state,
        )
        logits_list.append(logits.clone()) # Added
        logits = logits[0].transpose(0, 1) # 1, V

        if temperature == 0:  # Added
            sampled_tokens[:, i] = torch.argmax(logits, dim=-1) 
        else:
            logits /= temperature
            probs = F.softmax(logits, dim=-1)
            if sampled_tokens[0, i] == mask_idx:
                sampled_tokens[:, i] = torch.multinomial(probs, 1).squeeze(-1)
    sampled_seq_idx = sampled_tokens[0, 1:] # idx
    # Convert back to string via lookup
    sampled_seq = ''.join([model.decoder.dictionary.get_tok(a) for a in sampled_seq_idx])
    all_logits = torch.cat(logits_list, dim=-1)
    
    return sampled_seq, sampled_seq_idx, all_logits

class ESMIFFiLM(nn.Module):
    def __init__(
        self,
        base_model,
        esm_dim,
        use_esm_film=False,
        esm_film_type="mlp",
        dropout=0.1,
        film_gate_init=0.0,
        num_classes=4,        # ← add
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

        # Classifier head — pools encoder output after FiLM
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def apply_esm_film(self, h, esm_emb, padding_mask):
        """
        h:            [B, T, H]
        esm_emb:      [B, L, D]
        padding_mask: [B, T]  True = padding
        """
        film_params = self.esm_film(esm_emb)
        gamma, beta = film_params.chunk(2, dim=-1)
        gamma = torch.tanh(gamma)

        B, T, H = h.shape
        L = gamma.size(1)

        if T != L + 2:
            raise RuntimeError(
                f"ESM/ESM-IF length mismatch: ESM embedding L={L}, "
                f"encoder output T={T}; expected T={L + 2}."
            )

        gamma_aligned = torch.zeros(B, T, H, dtype=gamma.dtype, device=gamma.device)
        beta_aligned  = torch.zeros(B, T, H, dtype=beta.dtype,  device=beta.device)

        gamma_aligned[:, 1:-1, :] = gamma
        beta_aligned[:, 1:-1, :]  = beta

        valid = (~padding_mask).to(h.dtype).unsqueeze(-1)  # [B, T, 1]
        gamma_aligned = gamma_aligned * valid
        beta_aligned  = beta_aligned  * valid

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
            h = encoder_out["encoder_out"][0]   # [T, B, H]
            h = h.transpose(0, 1)               # [B, T, H]

            h = self.apply_esm_film(h, esm_emb, padding_mask)

            encoder_out["encoder_out"][0] = h.transpose(0, 1)  # back to [T, B, H]
        else:
            # no FiLM — still need h for classification
            h = encoder_out["encoder_out"][0].transpose(0, 1)  # [B, T, H]

        # ---- Classification head ----
        # pool over valid (non-padding) positions
        # padding_mask: True = padding → valid = ~padding_mask
        valid_mask = (~padding_mask).to(h.dtype).unsqueeze(-1)  # [B, T, 1]
        h_pooled = (h * valid_mask).sum(dim=1)                   # [B, H]
        h_pooled = h_pooled / valid_mask.sum(dim=1).clamp(min=1.0)  # [B, H]
        class_logits = self.classifier(h_pooled)                  # [B, num_classes]

        # ---- Decoder ----
        logits, extra = self.base.decoder(
            prev_output_tokens,
            encoder_out=encoder_out,
            **kw,
        )

        return logits, extra, class_logits