import torch.nn as nn
import torch.nn.functional as F


class LSTMAttentionSDP(nn.Module):
    """LSTM followed by scaled dot-product attention, with the last timestep as the query."""

    def __init__(self, input_dim, hidden_dim, output_dim=1, num_layers=2, dropout=0.3, bidirectional=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout, bidirectional=bidirectional)
        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(lstm_out_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        query = lstm_out[:, -1:, :]
        attention_out = F.scaled_dot_product_attention(query, lstm_out, lstm_out).squeeze(1)
        return self.fc(self.dropout(attention_out))
