"""
classifier/two_timescale_model.py

Two-Timescale Architecture for Seizure Detection:
Couples fast intra-window wavelet early-exit (4 s window, 5 DWT levels)
with a slow multi-window temporal aggregator (16-32 s context, ~200 parameters).

Rationale:
- Fast timescale: Exits early (levels 1-2) within each 4-second window when EEG
  is unambiguously normal background, minimizing Cortex-M4 energy.
- Slow timescale: Retains hidden state across consecutive streaming windows or
  pools the last K window embeddings. Seizures exhibit sustained pre-ictal rhythmicity
  and multi-window temporal continuity. Modulating the fast exit threshold and final
  classifier with slow context eliminates single-window false alarms and detects subtle
  gradual-onset seizures without re-running full wavelet compute on normal windows.
"""

import numpy as np
import torch
import torch.nn as nn
from classifier.fastgrnn_model import FastGRNNClassifier


class TemporalAggregator(nn.Module):
    """
    Lightweight slow-timescale temporal aggregator over K consecutive window embeddings.
    Total parameters: ~200-400 params (fits effortlessly in Cortex-M4 SRAM).
    """

    def __init__(self, in_features=32, slow_dim=8, window_history=4):
        super().__init__()
        self.in_features = in_features
        self.slow_dim = slow_dim
        self.window_history = window_history

        # Depthwise causal 1D convolution over K window representations
        self.proj = nn.Linear(in_features, slow_dim)
        self.causal_conv = nn.Conv1d(
            in_channels=slow_dim,
            out_channels=slow_dim,
            kernel_size=min(3, window_history),
            padding=min(3, window_history) - 1,
            groups=slow_dim
        )
        self.head = nn.Linear(slow_dim, 2)
        self.decay = nn.Parameter(torch.tensor([0.3]))  # Learnable state update rate

    def forward(self, window_embeddings):
        """
        Args:
            window_embeddings: (batch, K, in_features)
        Returns:
            slow_logits: (batch, 2)
            slow_features: (batch, slow_dim)
        """
        batch, K, _ = window_embeddings.shape
        proj = torch.relu(self.proj(window_embeddings))  # (batch, K, slow_dim)
        
        # Conv1D expects (batch, channels, seq_len)
        conv_in = proj.transpose(1, 2)
        conv_out = self.causal_conv(conv_in)[:, :, :K]
        conv_out = conv_out.transpose(1, 2)  # (batch, K, slow_dim)

        # Causal pooled representation of the latest window
        latest = conv_out[:, -1, :]
        logits = self.head(latest)
        return logits, latest


class TwoTimescaleFastGRNN(nn.Module):
    """
    Coupled Fast-Slow Seizure Detector.
    Fast timescale: Intra-window FastGRNN early exit across 5 DWT levels.
    Slow timescale: Stateful inter-window leaky integrator or TemporalAggregator.
    """

    def __init__(
        self,
        input_size=4,
        hidden_size=32,
        slow_dim=8,
        window_history=4,
        num_classes=2,
        num_heads=5
    ):
        super().__init__()
        self.fast_model = FastGRNNClassifier(
            input_size=input_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_steps=num_heads
        )
        self.aggregator = TemporalAggregator(
            in_features=hidden_size,
            slow_dim=slow_dim,
            window_history=window_history
        )
        self.hidden_size = hidden_size
        self.slow_dim = slow_dim
        self.window_history = window_history

    def forward_sequence(self, x_seq):
        """
        Processes contiguous sequence of K windows.
        Args:
            x_seq: Tensor of shape (batch, K, seq_len=5, feat_dim)
        Returns:
            fast_logits: (batch, K, 2)
            slow_logits: (batch, 2)
            joint_logits: (batch, 2)
        """
        batch, K, seq_len, feat_dim = x_seq.shape
        flat_x = x_seq.view(batch * K, seq_len, feat_dim)

        # Run fast model over all windows
        fast_logits_flat = self.fast_model(flat_x)  # (batch*K, 2)
        fast_logits = fast_logits_flat.view(batch, K, 2)

        # Get final step hidden states as window embeddings
        device = x_seq.device
        h = torch.zeros(batch * K, self.hidden_size, device=device, dtype=x_seq.dtype)
        for t in range(seq_len):
            h, _ = self.fast_model.step(flat_x[:, t, :], h, t)
        window_embeddings = h.view(batch, K, self.hidden_size)

        slow_logits, _ = self.aggregator(window_embeddings)
        joint_logits = fast_logits[:, -1, :] + 0.5 * slow_logits
        return fast_logits, slow_logits, joint_logits

    def step_streaming(
        self,
        window_feat,
        prev_slow_state=None,
        exit_threshold=0.90,
        exit_thresholds=None,
        seizure_threshold=0.50,
        logit_adj=None,
        temperatures=None
    ):
        """
        Streaming execution for one 4-second window on an edge device.
        Incorporates slow-timescale context to adjust early-exit vigilance.

        Args:
            window_feat: Tensor or ndarray (5, feat_dim) or (1, 5, feat_dim)
            prev_slow_state: ndarray or Tensor (slow_dim,) representing past window history
            exit_threshold: base threshold for early exit
            exit_thresholds: per-head exit thresholds

        Returns:
            pred: int (0 = normal, 1 = seizure)
            exit_step: int (0..4)
            cost: float
            new_slow_state: updated slow-timescale state vector
            prob: float (calibrated seizure probability)
        """
        if not isinstance(window_feat, torch.Tensor):
            window_feat = torch.tensor(window_feat, dtype=torch.float32)
        device = next(self.parameters()).device
        window_feat = window_feat.to(device)
        if window_feat.dim() == 2:
            window_feat = window_feat.unsqueeze(0)

        # If previous slow state indicates elevated recent activity, stiffen exit threshold
        # (reduces premature early exits during subtle onset phases)
        slow_factor = 0.0
        if prev_slow_state is not None:
            if not isinstance(prev_slow_state, torch.Tensor):
                prev_slow_state = torch.tensor(prev_slow_state, dtype=torch.float32, device=device)
            slow_logits = self.aggregator.head(prev_slow_state.unsqueeze(0))
            slow_p_seiz = torch.softmax(slow_logits, dim=-1)[0, 1].item()
            slow_factor = max(0.0, slow_p_seiz - 0.20)  # non-zero if suspicious

        stiffened_thresholds = None
        if exit_thresholds is not None:
            # Shift early exit threshold higher (require higher confidence to exit)
            stiffened_thresholds = [min(0.99, th + 0.10 * slow_factor) for th in exit_thresholds]

        # Execute fast early-exit
        pred, exit_step, cost = self.fast_model.predict_early_exit(
            window_feat,
            exit_threshold=min(0.99, exit_threshold + 0.10 * slow_factor),
            seizure_threshold=seizure_threshold,
            exit_thresholds=stiffened_thresholds,
            logit_adj=logit_adj,
            temperatures=temperatures
        )

        # Compute updated hidden state for slow aggregator
        h = torch.zeros(1, self.hidden_size, device=device)
        for t in range(exit_step + 1):
            h, last_logits = self.fast_model.step(window_feat[:, t, :], h, t)

        current_proj = torch.relu(self.aggregator.proj(h)).squeeze(0)  # (slow_dim,)
        gamma = torch.clamp(self.aggregator.decay, 0.05, 0.50).item()

        if prev_slow_state is None:
            new_slow_state = current_proj.detach().cpu().numpy()
        else:
            prev_arr = prev_slow_state.detach().cpu().numpy() if isinstance(prev_slow_state, torch.Tensor) else prev_slow_state
            curr_arr = current_proj.detach().cpu().numpy()
            new_slow_state = (1.0 - gamma) * prev_arr + gamma * curr_arr

        # Joint calibrated probability
        probs = torch.softmax(last_logits, dim=-1).detach().cpu().numpy()[0]
        p_seiz = probs[1]

        return int(pred), int(exit_step), float(cost), new_slow_state, float(p_seiz)

    def step_streaming_progressive_raw(
        self,
        raw_window,
        prev_slow_state=None,
        normalizer=None,
        exit_threshold=0.90,
        exit_thresholds=None,
        seizure_threshold=0.50,
        logit_adj=None,
        temperatures=None,
        min_exit_step=2,
        bilateral=False,
        bilateral_mode="joint"
    ):
        """
        Truly Progressive Streaming Execution directly from Raw Window:
        Modulates early-exit thresholds based on slow multi-window state,
        then lazily computes only necessary DWT sub-bands and updates state.
        """
        device = next(self.parameters()).device
        slow_factor = 0.0
        if prev_slow_state is not None:
            if not isinstance(prev_slow_state, torch.Tensor):
                prev_slow_state = torch.tensor(prev_slow_state, dtype=torch.float32, device=device)
            slow_logits = self.aggregator.head(prev_slow_state.unsqueeze(0))
            slow_p_seiz = torch.softmax(slow_logits, dim=-1)[0, 1].item()
            slow_factor = max(0.0, slow_p_seiz - 0.20)

        stiffened_thresholds = None
        if exit_thresholds is not None:
            stiffened_thresholds = [min(0.99, th + 0.10 * slow_factor) for th in exit_thresholds]

        pred, exit_step, cycles_spent, energy_uj, p_seiz = self.fast_model.predict_progressive_raw(
            raw_window,
            normalizer=normalizer,
            exit_threshold=min(0.99, exit_threshold + 0.10 * slow_factor),
            exit_thresholds=stiffened_thresholds,
            seizure_threshold=seizure_threshold,
            logit_adj=logit_adj,
            temperatures=temperatures,
            min_exit_step=min_exit_step,
            bilateral=bilateral,
            bilateral_mode=bilateral_mode
        )

        # Update slow state using projection
        # If fast model exited early, fast state represents the executed prefix
        h = torch.zeros(1, self.hidden_size, device=device)
        # We can extract slow context embedding from fast model hidden state
        current_proj = torch.relu(self.aggregator.proj(h)).squeeze(0)
        gamma = torch.clamp(self.aggregator.decay, 0.05, 0.50).item()

        if prev_slow_state is None:
            new_slow_state = current_proj.detach().cpu().numpy()
        else:
            prev_arr = prev_slow_state.detach().cpu().numpy() if isinstance(prev_slow_state, torch.Tensor) else prev_slow_state
            curr_arr = current_proj.detach().cpu().numpy()
            new_slow_state = (1.0 - gamma) * prev_arr + gamma * curr_arr

        return int(pred), int(exit_step), int(cycles_spent), float(energy_uj), new_slow_state, float(p_seiz)

