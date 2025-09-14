import torch
import torch.nn as nn
from layers.Autoformer_EncDec import (
    series_decomp,
)
from linear_attention_transformer import LinearAttentionTransformer


def get_linear_trans(heads=8, layers=1, channels=64, localheads=0, localwindow=0):
    return LinearAttentionTransformer(
        dim=channels,
        depth=layers,
        heads=heads,
        max_seq_len=256,
        n_local_attn_heads=0,
        local_attn_window_size=0,
    )


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.peroid_len = configs.patch_len

        self.use_revin = configs.use_revin

        self.seg_num_x = self.seq_len // self.peroid_len
        self.seg_num_y = self.pred_len // self.peroid_len

        self.input_proj = nn.Linear(self.seg_num_x, self.d_model)

        # self.temporalWiseNet = nn.Linear(self.d_model, self.seg_num_y)

        # self.peroidWiseNet = nn.Linear(
        #     self.peroid_len, self.peroid_len * (self.seq_len // self.pred_len)
        # )

        self.temporal_wise = get_linear_trans(
            heads=2, layers=1, channels=self.peroid_len
        )
        self.peroid_wise = get_linear_trans(heads=2, layers=1, channels=self.d_model)

        self.output_proj = nn.Linear(self.d_model, self.seg_num_y)
        self.cycle_len = configs.cycle
        self.enc_in = configs.enc_in
        self.adaptiveTemporalQuery = torch.nn.Parameter(
            torch.zeros(self.cycle_len, self.enc_in), requires_grad=True
        )
        self.aggregate = nn.MultiheadAttention(
            embed_dim=self.seq_len, num_heads=4, batch_first=True, dropout=0.5
        )

    def VSP(self, x, mode=0):
        if mode == 0:
            # x : B,L,C
            x = x.permute(0, 2, 1)  # (B,C,L)
            x = x.reshape(-1, self.seg_num_x, self.peroid_len).permute(
                0, 2, 1
            )  # (B*C,s,n)
        elif mode == 1:
            # x : B*c,s,n
            x = x.permute(0, 2, 1)  # (Bc,n,s)
            x = x.reshape(-1, self.enc_in, self.pred_len).permute(0, 2, 1)  # (B,H,C)
        return x

    def forward(self, x, cycle_index):

        B, L, N = x.shape
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        x_input = x.permute(0, 2, 1)
        gather_index = (
            cycle_index.view(-1, 1)
            + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)
        ) % self.cycle_len
        query_input = self.adaptiveTemporalQuery[gather_index].permute(
            0, 2, 1
        )  # (b, c, s)
        channel_information = self.aggregate(
            query=query_input, key=x_input, value=x_input
        )[0]
        x = x + channel_information.permute(0, 2, 1)
        # x_season, x_trend = self.decomp(x)

        # y_trend = self.trend_model(x_trend.permute(0, 2, 1)).permute(0, 2, 1)

        x_season_ds = self.VSP(x, mode=0)  # (B*C,s,n)

        x_season_ds = self.input_proj(x_season_ds)  # (B*C,s,d)

        # 3-wise

        y_temp = self.temporal_wise(x_season_ds.permute(0, 2, 1)).permute(0, 2, 1)  # (B*C,s,d)-> (B*C,d,s)->model -> (B*C,d,s)->(B*C,s,d)

        y_peroid = self.peroid_wise(x_season_ds + y_temp)  # (B*C,s,d)->model->(B*C,s,d)
        #y_peroid = y_temp

        # y_season_fusion = y_season_temp + y_season_pero

        y_peroid = self.output_proj(y_peroid)  # (B*C,s,n)

        y_season = self.VSP(y_peroid, mode=1)  # (B,H,C)

        output = y_season
        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean

        return output
