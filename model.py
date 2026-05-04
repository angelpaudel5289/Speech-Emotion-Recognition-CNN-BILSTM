"""
model.py
========
Improved Speech Emotion Recognition model using a CNN + Bidirectional LSTM
+ Attention architecture.

Why this is better than the baseline 2-layer LSTM:
  - CNN front-end learns local spectral-temporal patterns (e.g., pitch contours,
    energy bursts) that are highly discriminative for emotion but invisible to a
    plain LSTM operating directly on raw mel bins.
  - Bidirectional LSTM processes the sequence in both forward and backward
    directions, so each time step has context from the entire utterance — important
    because emotion often spans the full clip.
  - Attention mechanism learns to weight each time step by how emotionally
    informative it is, rather than blindly using the final hidden state.
  - BatchNorm + Dropout provide regularisation critical for speaker-independent
    generalisation (the dataset is split by speaker identity).

Architecture flow:
    (batch, 1, n_mels, T)
        → CNN blocks          (local spectral-temporal feature extraction)
        → freq mean-pool      (collapse frequency axis into feature vector per frame)
        → BiLSTM              (temporal context in both directions)
        → soft attention      (focus on emotionally salient frames)
        → MLP classifier      (map attended features to emotion logits)
        → (batch, num_classes)

References:
  Zhao et al. (2019) - CNN+LSTM for SER
  Lee & Tashev (2015) - BiLSTM for SER
  Mirsamadi et al. (2017) - Attention over LSTM for SER
"""

import torch
import torch.nn as nn
from dataloader import N_MELS, EMOTION_LABELS


# ── CNN building block ─────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """A single convolutional block: Conv2d → BatchNorm → ReLU → MaxPool.

    Using BatchNorm after every conv layer:
      - Normalises activations so gradients flow cleanly through deep layers.
      - Acts as a regulariser, reducing sensitivity to weight initialisation.

    MaxPool2d(2, 2) halves both the frequency and time dimensions, so the
    network progressively compresses the spectrogram into abstract features.
    """

    def __init__(self, in_channels, out_channels, pool_size=(2, 2)):
        super(ConvBlock, self).__init__()

        self.block = nn.Sequential(
            # 3×3 convolution with padding=1 keeps spatial dims intact before pooling
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            # BatchNorm over the channel dimension
            nn.BatchNorm2d(out_channels),
            # ReLU introduces non-linearity; inplace saves a small amount of memory
            nn.ReLU(inplace=True),
            # Halve frequency and time resolution
            nn.MaxPool2d(kernel_size=pool_size),
        )

    def forward(self, x):
        return self.block(x)


# ── Attention module ───────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """Soft attention over the time axis of a BiLSTM output sequence.

    At each time step t the model has a hidden vector h_t (size = 2*hidden_size
    because the LSTM is bidirectional). Attention learns a scalar score e_t for
    every t, then produces a single context vector c as the softmax-weighted sum:

        e_t = tanh(W h_t)          # project to scalar energy
        a_t = softmax(e_t)         # normalise across time
        c   = Σ_t a_t * h_t        # weighted sum (the attended context)

    This lets the model focus on the frames that carry the most emotional content
    rather than treating all frames equally.
    """

    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        # Projects each hidden vector to a single energy scalar
        self.energy = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out):
        """
        Args:
            lstm_out : (batch, time_steps, hidden_size) — full BiLSTM output

        Returns:
            context  : (batch, hidden_size) — attended summary vector
            weights  : (batch, time_steps) — attention weights (for inspection)
        """
        # Compute energy scores for every time step
        # (batch, T, hidden) → (batch, T, 1)
        energies = torch.tanh(self.energy(lstm_out))

        # Squeeze last dim and apply softmax over time so weights sum to 1
        # (batch, T, 1) → (batch, T)
        weights = torch.softmax(energies.squeeze(-1), dim=1)

        # Weighted sum over time: (batch, T) × (batch, T, hidden) → (batch, hidden)
        # unsqueeze weights to (batch, 1, T) for bmm
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)

        return context, weights


# ── Main model ─────────────────────────────────────────────────────────────────

class SERModel(nn.Module):
    """CNN + Bidirectional LSTM + Temporal Attention for Speech Emotion Recognition.

    Args:
        num_classes  : number of emotion classes (default: 6)
        cnn_channels : list of output channels for each CNN block (default: [32,64,128])
        lstm_hidden  : number of hidden units per LSTM direction (default: 256)
        lstm_layers  : number of stacked LSTM layers (default: 2)
        lstm_dropout : dropout probability between LSTM layers (default: 0.3)
        fc_dropout   : dropout probability before the final linear layer (default: 0.5)
    """

    def __init__(self,
                 num_classes=len(EMOTION_LABELS),
                 cnn_channels=None,
                 lstm_hidden=256,
                 lstm_layers=2,
                 lstm_dropout=0.3,
                 fc_dropout=0.5):

        super(SERModel, self).__init__()

        if cnn_channels is None:
            cnn_channels = [32, 64, 128]

        self.lstm_hidden = lstm_hidden
        self.num_classes = num_classes

        # ── CNN front-end ──────────────────────────────────────────────────────
        # Three convolutional blocks progressively extract higher-level spectral
        # patterns while halving the spatial resolution at each step.
        #
        # Input shape:  (batch, 1, 64, 300)   [1 channel, 64 mel bins, ~300 frames]
        # After block1: (batch, 32, 32, 150)  [halved freq and time]
        # After block2: (batch, 64, 16, 75)   [halved again]
        # After block3: (batch, 128, 8, 37)   [halved again]
        #
        # Build blocks dynamically from cnn_channels list so the architecture
        # is easy to change via the constructor.
        cnn_blocks = []
        in_ch = 1  # input spectrogram has 1 channel
        for out_ch in cnn_channels:
            cnn_blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_blocks)

        # The number of CNN output channels feeds into the LSTM
        cnn_out_channels = cnn_channels[-1]   # 128 by default

        # ── Frequency mean-pooling (no learnable params) ───────────────────────
        # After the CNN we have shape (batch, C, freq', time').
        # We collapse the remaining frequency axis by averaging across it,
        # giving one feature vector of size C per time frame:
        #   (batch, C, freq', time') → mean over dim=2 → (batch, C, time')
        # Then permute to (batch, time', C) for the LSTM.
        # This is preferred over flattening because flattening would make the
        # LSTM input huge (C × freq'), hurting generalisation.

        # ── Bidirectional LSTM ─────────────────────────────────────────────────
        # input_size = cnn_out_channels because each frame is a C-dim vector
        # hidden_size = lstm_hidden per direction; bidirectional doubles output dim
        # dropout only applied between layers (not after the final layer)
        self.lstm = nn.LSTM(
            input_size  = cnn_out_channels,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = lstm_dropout if lstm_layers > 1 else 0.0,
        )

        # BiLSTM output dimension is 2 × lstm_hidden because of both directions
        bilstm_out_dim = lstm_hidden * 2

        # ── Temporal attention ─────────────────────────────────────────────────
        # Operates on the full BiLSTM output sequence to produce a single
        # fixed-size context vector by attending over time.
        self.attention = TemporalAttention(bilstm_out_dim)

        # ── MLP classifier ─────────────────────────────────────────────────────
        # Two-layer MLP: attended context → intermediate → logits
        # LayerNorm stabilises the distribution going into the final FC layer.
        # Dropout before the last layer is a strong regulariser for small datasets.
        self.classifier = nn.Sequential(
            nn.Linear(bilstm_out_dim, lstm_hidden),
            nn.LayerNorm(lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=fc_dropout),
            nn.Linear(lstm_hidden, num_classes),
        )

        # Initialise all weights using Xavier uniform (same as the baseline)
        self._init_weights()

    # ── Weight initialisation ──────────────────────────────────────────────────

    def _init_weights(self):
        """Xavier uniform init for all weight matrices; zeros for all biases.

        Xavier uniform keeps the variance of activations roughly constant across
        layers at initialisation, which helps gradients flow in the early epochs.
        """
        for name, param in self.named_parameters():
            if "weight" in name:
                # Conv2d, Linear, and LSTM weight matrices are all 2-D or 4-D;
                # xavier_uniform_ requires at least 2 dims.
                if param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.ones_(param)   # e.g. BatchNorm weight (gamma)
            elif "bias" in name:
                nn.init.zeros_(param)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(self, x):
        """Forward pass through CNN → BiLSTM → Attention → Classifier.

        Args:
            x : (batch, 1, n_mels, max_frames)  — normalised log-Mel spectrogram

        Returns:
            logits : (batch, num_classes)
        """
        # ── Step 1: CNN feature extraction ────────────────────────────────────
        # x: (batch, 1, 64, 300) → cnn_feat: (batch, 128, 8, 37)
        cnn_feat = self.cnn(x)

        # ── Step 2: Collapse frequency axis ───────────────────────────────────
        # Average over the frequency dimension (dim=2):
        # (batch, 128, 8, 37) → (batch, 128, 37)
        # Then permute to (batch, 37, 128) so time is the sequence dimension.
        seq = cnn_feat.mean(dim=2)          # (batch, C, time')
        seq = seq.permute(0, 2, 1)          # (batch, time', C)

        # ── Step 3: Bidirectional LSTM ────────────────────────────────────────
        # lstm_out: (batch, time', 2*lstm_hidden) — hidden state at every frame
        # We ignore the final (h_n, c_n) tuple and use the attention instead.
        lstm_out, _ = self.lstm(seq)        # (batch, T, 2*hidden)

        # ── Step 4: Temporal attention ────────────────────────────────────────
        # context: (batch, 2*hidden) — single vector summarising the whole clip
        context, _ = self.attention(lstm_out)

        # ── Step 5: MLP classifier ────────────────────────────────────────────
        # logits: (batch, num_classes)
        logits = self.classifier(context)

        return logits

    def count_parameters(self):
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick sanity check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dataloader import MAX_FRAMES

    model = SERModel()
    print(model)
    print(f"\nTrainable parameters: {model.count_parameters():,}")

    dummy = torch.randn(8, 1, N_MELS, MAX_FRAMES)
    out   = model(dummy)
    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (expected [8, {len(EMOTION_LABELS)}])")
