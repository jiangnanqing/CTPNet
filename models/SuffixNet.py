from enum import auto
import stat
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np


class NoEmbedding(nn.Module):
    def __init__(self, state_len, embedding_dim=128, projection_dim=None) -> None:
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(state_len, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, state_no) -> torch.Tensor:
        # state_no (B,N)
        x = self.embedding[state_no]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x  # (T, D)

    def _build_embedding(self, state_len, dim=64) -> torch.Tensor:
        steps = torch.arange(state_len).unsqueeze(1)  # (T,1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(
            0
        )  # (1,dim)
        table = steps * frequencies  # (T,dim)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  # (T,dim*2)
        return table


class SSFusion(nn.Module):
    def __init__(self, in_channels, out_channels) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_channels, out_channels)
        self.fc2 = nn.Linear(in_channels, out_channels)
        self.mha = nn.MultiheadAttention(
            embed_dim=out_channels, num_heads=4, batch_first=True, dropout=0.1
        )

    def forward(
        self, state_match, current_suffix, state_no_emb, x_no_emb=None
    ) -> torch.Tensor:
        # state_match: (B,N,W)
        # current_suffix: (B,N,W)
        # state_no_emb: (B,N,D)
        # x_no_emb: (B,N,D)

        state_match = self.fc1(state_match)  # (B,N,D)
        current_suffix = self.fc2(current_suffix)  # (B,N,D)
        y = self.mha(query=current_suffix, key=state_match, value=state_no_emb)[
            0
        ]  # (B,N,D)
        y = y + F.softplus(y)  # Apply softplus activation

        return y  # (B,N,out_channels)


class XSSFusion(nn.Module):
    def __init__(self, in_channels, out_channels, pred_len) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.fc = nn.Linear(out_channels, pred_len)

    def forward(self, x, state_suffix_fusion) -> torch.Tensor:
        # x: (B,N,L)
        # state_suffix_fusion: (B,N,D)

        x = torch.cat([x, state_suffix_fusion], dim=2)[:, :, -96 - 128 :]  # (B,N,L+D)
        x = x.permute(0, 2, 1)  # (B,L+W/2,N)
        x = self.conv1(x)  # (B,out_channels,N)
        x = F.relu(x)
        x = self.fc(x.permute(0, 2, 1))  # (B,N,pred_len)
        return x  # (B,N,pred_len)


class Model(nn.Module):

    def __init__(self, configs) -> None:
        super().__init__()
        self.lookback_len = configs.seq_len  # L
        self.horizon_len = configs.pred_len  # H
        self.channels = configs.enc_in  # N
        self.data_name = configs.data_name  # data_name
        self.device = f"cuda:{configs.gpu}"  # device
        self.use_revin = configs.use_revin  # use_revin

        self.state_len = configs.state_len  # W
        self.auto_pred_len = configs.auto_pred_len  # W/2

        #
        self.states = self.init_states()  # (N,W,W)
        self.no_embedding = NoEmbedding(
            state_len=self.state_len, embedding_dim=128, projection_dim=128
        )
        self.ss_fusion = SSFusion(in_channels=self.state_len, out_channels=128)
        self.x_ss_fusion = XSSFusion(
            in_channels=self.lookback_len + 128,
            out_channels=128,
            pred_len=self.auto_pred_len,
        )
        self.ffc = nn.Linear(self.lookback_len, self.horizon_len)

    def init_states(self) -> torch.Tensor:
        # Generate a state matrix based on the configuration
        """Initialize the states tensor based on the number of channels and state length.

        Args:
            configs (_type_): _description_

        Returns:
            torch.Tensor: A tensor of shape (channels, state_len, state_len) where each channel
                contains a sequence of states.
        """
        data_path = f"acf_data/{self.data_name}.csv"

        data = pd.read_csv(data_path, index_col=None)
        data = torch.tensor(data.values, dtype=torch.float32,device=self.device)  # Convert to tensor
        # print('data.shape:',data.shape)
        data = data.permute(1, 0)
        states = []
        for i in range(self.state_len):
            state = data[i : i + self.state_len, :]  # (W, N)
            states.append(state)
        states = torch.stack(states, dim=0).permute(
            2, 1, 0
        )  # Stack to (W, W, N)-> (N, W, W)
        # states = nn.Parameter(states, requires_grad=True)  # (N, W, W)
        print("states.shape:", states.shape)
        return states

    def match_suffix_to_states(self, suffix, states) -> tuple:
        """Match the suffix to the states based on cosine similarity.
        Args:
            suffix (torch.Tensor): The suffix tensor of shape (B, N, W).
            states (torch.Tensor): The states tensor of shape (N, W, W).
        Returns:
            tuple: A tuple containing:
                - state_match (torch.Tensor): The matched state vectors of shape (B, N, W).
                - state_no (torch.Tensor): The indices of the matched states of shape (B, N).
        """
        # states.to_device(suffix.device)  # Ensure states are on the same device

        B, N, W = suffix.shape

        # 1. 归一化 suffix 和 states（用于余弦相似度）
        norm_suffix = F.normalize(suffix, p=2, dim=2)  # (B, N, W)
        norm_states = F.normalize(states, p=2, dim=2)  # (N, W, W)

        # 2. 计算余弦相似度：
        #    对于每个 (b, n), 让 suffix[b,n,:] 与 states[n,:,:] 比较 → 得到 (B, N, W)
        similarity = torch.einsum("bnw,nvw->bnv", norm_suffix, norm_states)  # (B, N, W)

        # 3. 找出最大相似度对应的索引 s[b,n]
        state_no = torch.argmax(similarity, dim=2)  # (B, N)

        # 4. 取出对应的 state 向量
        #    s[b,n] 表示 states[n, s[b,n], :]，我们需要收集这些
        #    为此先扩展 s 为索引用
        s_exp = state_no.unsqueeze(-1).expand(-1, -1, W)  # (B, N, W)
        # states[n, w, :] → 转置成 (N, W, W) → 用 gather 来提取
        state_match = torch.gather(
            states.unsqueeze(0).expand(B, -1, -1, -1),  # (B, N, W, W)
            dim=2,
            index=s_exp.unsqueeze(2),  # (B, N, 1, W)
        ).squeeze(
            2
        )  # → (B, N, W)

        return state_match, state_no  # shape: (B, N, W), (B, N)

    def aotu_regressive(self, x, x_no=None) -> torch.Tensor:
        """A method to perform auto-regressive prediction by iteratively appending predictions to the input sequence.

        Args:
            x (torch.Tensor): Input tensor of shape (B, N, L) where B is batch size,
                N is number of channels, and L is sequence length.
            x_no (torch.Tensor, optional): Optional tensor of shape (B, N) representing the number of steps to predict.
                If not provided, defaults to None.

        Returns:
            torch.Tensor: Output tensor of shape (B, N, H) where H is the horizon length.
        """
        current_x = x
        # if x_no is None:
        #     x_no = x_no // self.state_len  # (B,N)
        for i in range(self.horizon_len * 2 // self.state_len):
            if current_x.shape[2] >= self.lookback_len + self.horizon_len:
                break
            current_suffix = current_x[:, :, -self.state_len :]  # (B, N, W)
            state_match, state_no = self.match_suffix_to_states(
                current_suffix, self.states
            )  # (B, N, W)
            state_no_emb = self.no_embedding(state_no)  # (B, N, W)
            # x_no_emb = self.no_embedding(x_no)  # (B, N, W)
            state_suffix_fusion = self.ss_fusion(
                state_match, current_suffix, state_no_emb
            )
            # print("state_suffix_fusion.shape:", state_suffix_fusion.shape)

            suffix_pred = self.x_ss_fusion(
                current_x, state_suffix_fusion
            )  # (B, N, W/2)

            current_x = torch.cat([current_x, suffix_pred], dim=2)  # (B, N, L + W/2)
        return current_x[:, :, -self.horizon_len :]  # (B,N,H)

    def forward(self, x, x_no=None) -> torch.Tensor:
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)
        x = x.permute(0, 2, 1)  # (B, N, L)

        auto_regressive_output = self.aotu_regressive(x, x_no).permute(
            0, 2, 1
        )  # (B, H, N)

        # y = self.ffc(x).permute(0, 2, 1) + auto_regressive_output  # (B, H, N)
        y =  auto_regressive_output  # (B, H, N)
        
        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean
        # y = auto_regressive_output
        return y
