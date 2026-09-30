### Details 

1. Pretrained model : **esm_if1_gvp4_t16_142M_UR50
"""Inverse folding model with 142M params, with 4 GVP-GNN layers, 8
    Transformer encoder layers, and 8 Transformer decoder layers, trained on
    CATH structures and 12 million alphafold2 predicted structures from UniRef50
    sequences."""

2. Model : **GVPTransformerModel
"""
    GVP-Transformer inverse folding model.

    Architecture: Geometric GVP-GNN as initial layers, followed by
    sequence-to-sequence Transformer encoder and decoder.
    """

    
3. class ESMIFFiLM(nn.Module):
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

        # Bound gamma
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