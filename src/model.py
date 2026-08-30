import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Any

class FocalLoss(nn.Module):
    """
    Implements focal loss with gamma parameter to handle class imbalance.
    """
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, C, ...] logits
            targets: [B, ...] class indices
        """
        B, C = inputs.shape[0], inputs.shape[1]
        
        # Flatten inputs and targets
        inputs = inputs.view(B, C, -1).transpose(1, 2).contiguous().view(-1, C)
        targets = targets.view(-1)
        
        log_pt = F.log_softmax(inputs, dim=1)
        pt = torch.exp(log_pt)
        
        log_pt = log_pt.gather(1, targets.view(-1, 1)).squeeze()
        pt = pt.gather(1, targets.view(-1, 1)).squeeze()
        
        loss = -1 * (1 - pt) ** self.gamma * log_pt
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha.gather(0, targets)
            loss = loss * alpha_t
            
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class CNNBlock(nn.Module):
    """
    1D CNN block: Conv1d -> BatchNorm1d -> ReLU -> Dropout
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1, dropout: float = 0.2):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, C, L]
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class BiLSTMBlock(nn.Module):
    """
    Bidirectional LSTM with configurable num_layers, hidden_size, dropout.
    """
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super(BiLSTMBlock, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, L, C]
        """
        out, _ = self.lstm(x)
        return out

class CRFLayer(nn.Module):
    """
    Conditional Random Field layer for sequence labeling.
    States typically: 0: Wake, 1: N1, 2: N2, 3: N3, 4: REM
    """
    def __init__(self, num_tags: int):
        super(CRFLayer, self).__init__()
        self.num_tags = num_tags
        
        # transitions[i, j] is the score of transitioning to i from j
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        
        # Start and end transitions
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))
        
        self._init_constraints()
        
    def _init_constraints(self):
        """
        Apply transition constraints to prevent impossible jumps.
        e.g., Wake(0) cannot jump directly to N3(3) or REM(4).
        """
        with torch.no_grad():
            if self.num_tags >= 5:
                self.transitions[3, 0] = -10000.0  # Wake -> N3
                self.transitions[4, 0] = -10000.0  # Wake -> REM
            
    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Computes the log partition function.
        """
        B, L, _ = emissions.shape
        
        alpha = self.start_transitions + emissions[:, 0, :] # [B, num_tags]
        
        for i in range(1, L):
            emit_score = emissions[:, i, :].unsqueeze(2) # [B, num_tags, 1]
            trans_score = self.transitions.unsqueeze(0) # [1, num_tags, num_tags]
            alpha_score = alpha.unsqueeze(1) # [B, 1, num_tags]
            
            scores = emit_score + trans_score + alpha_score # [B, num_tags, num_tags]
            new_alpha = torch.logsumexp(scores, dim=2) # [B, num_tags]
            
            mask_i = mask[:, i].unsqueeze(1)
            alpha = mask_i * new_alpha + (1 - mask_i) * alpha
            
        alpha = alpha + self.end_transitions
        return torch.logsumexp(alpha, dim=1) # [B]
        
    def _score_sentence(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Computes the score of the given tag sequence.
        """
        B, L = tags.shape
        score = torch.zeros(B, device=emissions.device)
        
        # Initial transition
        first_tags = tags[:, 0]
        score += self.start_transitions[first_tags] + emissions[torch.arange(B), 0, first_tags]
        
        for i in range(1, L):
            curr_tags = tags[:, i]
            prev_tags = tags[:, i-1]
            
            emit_score = emissions[torch.arange(B), i, curr_tags]
            trans_score = self.transitions[curr_tags, prev_tags]
            
            step_score = emit_score + trans_score
            score += step_score * mask[:, i]
            
        # Add end transition for the last valid tag
        seq_lens = mask.sum(dim=1).long() - 1
        last_tags = tags[torch.arange(B), seq_lens]
        score += self.end_transitions[last_tags]
        
        return score
        
    def forward(self, emissions: torch.Tensor, tags: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the negative log-likelihood.
        """
        if mask is None:
            mask = torch.ones(tags.shape, dtype=torch.float32, device=emissions.device)
            
        forward_score = self._forward_alg(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        
        return (forward_score - gold_score).mean()
        
    def decode(self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> List[List[int]]:
        """
        Find the most likely tag sequence using Viterbi decoding.
        """
        B, L, _ = emissions.shape
        if mask is None:
            mask = torch.ones(B, L, dtype=torch.float32, device=emissions.device)
            
        best_tags_list = []
        
        for b in range(B):
            seq_len = int(mask[b].sum().item())
            emit = emissions[b, :seq_len]
            
            viterbi = self.start_transitions + emit[0] # [num_tags]
            backpointers = []
            
            for i in range(1, seq_len):
                trans_score = self.transitions # [to, from]
                viterbi_t = viterbi.unsqueeze(0) # [1, from]
                
                scores = trans_score + viterbi_t # [to, from]
                best_scores, best_paths = torch.max(scores, dim=1)
                
                viterbi = best_scores + emit[i]
                backpointers.append(best_paths)
                
            viterbi += self.end_transitions
            _, best_tag = torch.max(viterbi, dim=0)
            
            best_path = [best_tag.item()]
            for bptrs_t in reversed(backpointers):
                best_tag = bptrs_t[best_tag]
                best_path.append(best_tag.item())
                
            best_path.reverse()
            best_tags_list.append(best_path)
            
        return best_tags_list

class SleepBoundaryDetector(nn.Module):
    """
    Full model combining CNN -> BiLSTM -> CRF for sleep boundary detection.
    """
    def __init__(self, input_dim: int, config: Dict[str, Any]):
        super(SleepBoundaryDetector, self).__init__()
        
        cnn_filters = config.get('cnn_filters', [64, 128, 256])
        hidden_size = config.get('hidden_size', 128)
        num_layers = config.get('num_layers', 2)
        self.num_tags = config.get('num_tags', 5)
        
        self.cnns = nn.ModuleList()
        in_c = input_dim
        for out_c in cnn_filters:
            self.cnns.append(CNNBlock(in_c, out_c))
            in_c = out_c
            
        self.bilstm = BiLSTMBlock(in_c, hidden_size, num_layers)
        
        # Multiply by 2 because BiLSTM is bidirectional
        self.hidden2tag = nn.Linear(hidden_size * 2, self.num_tags)
        self.crf_sleep_onset = CRFLayer(self.num_tags)
        self.crf_awakening = CRFLayer(self.num_tags)
        
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C] -> CNN expects [B, C, L]
        x = x.transpose(1, 2)
        for cnn in self.cnns:
            x = cnn(x)
        # -> [B, C, L] -> BiLSTM expects [B, L, C]
        x = x.transpose(1, 2)
        
        x = self.bilstm(x) # [B, L, 2*H]
        emissions = self.hidden2tag(x) # [B, L, num_tags]
        return emissions
        
    def forward(self, x: torch.Tensor, transition_types: Optional[List[str]] = None, tags: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        """
        If tags is provided, returns CRF loss.
        Else, returns decoded sequence.
        """
        emissions = self._extract_features(x)
        B = x.size(0)
        if transition_types is None:
            transition_types = ['wake_to_sleep'] * B
        
        if tags is not None:
            total_loss = 0.0
            for b in range(B):
                b_emissions = emissions[b:b+1]
                b_tags = tags[b:b+1]
                b_mask = mask[b:b+1] if mask is not None else None
                t_type = transition_types[b]
                
                if t_type == 'wake_to_sleep':
                    loss = self.crf_sleep_onset(b_emissions, b_tags, b_mask)
                else:
                    loss = self.crf_awakening(b_emissions, b_tags, b_mask)
                total_loss += loss
            return total_loss / B
        else:
            all_preds = []
            for b in range(B):
                b_emissions = emissions[b:b+1]
                b_mask = mask[b:b+1] if mask is not None else None
                t_type = transition_types[b]
                
                if t_type == 'wake_to_sleep':
                    pred = self.crf_sleep_onset.decode(b_emissions, b_mask)[0]
                else:
                    pred = self.crf_awakening.decode(b_emissions, b_mask)[0]
                all_preds.append(pred)
            return all_preds
            
    def predict_boundary(self, x: torch.Tensor, transition_types: Optional[List[str]] = None, mask: Optional[torch.Tensor] = None) -> List[int]:
        """
        Run forward pass and find the state transition point (e.g., Wake to Sleep).
        Returns the index of the first state transition.
        Assumes Wake state is 0.
        """
        if transition_types is None:
            transition_types = ['wake_to_sleep'] * x.size(0)
        self.eval()
        with torch.no_grad():
            preds = self.forward(x, transition_types=transition_types, mask=mask)
            
        boundaries = []
        for pred in preds:
            boundary_idx = -1
            for i in range(1, len(pred)):
                # Detect boundary from Wake(0) to Sleep(>0) or vice versa
                if (pred[i-1] == 0 and pred[i] != 0) or (pred[i-1] != 0 and pred[i] == 0):
                    boundary_idx = i
                    break
            boundaries.append(boundary_idx)
            
        return boundaries
