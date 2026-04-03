import torch
import torch.nn as nn


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class VerticalPooling(nn.Module):
    def __init__(self, patch_h: int, patch_w: int):
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w

    def forward(self, x):
        batch_size, _, dim = x.shape
        x = x.view(batch_size, self.patch_h, self.patch_w, dim)
        return x.mean(dim=1)


class StatsEncoder(nn.Module):
    def __init__(self, embed_dim: int, drop_rate: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(5, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(drop_rate, inplace=True),
        )

    def forward(self, stats):
        return self.proj(stats)


class LocalFeatureBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, drop_path_rate=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)
        self.stats_scale = nn.Linear(dim, dim)
        self.stats_shift = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        nn.init.constant_(self.stats_scale.weight, 0)
        nn.init.constant_(self.stats_scale.bias, 0)
        nn.init.constant_(self.stats_shift.weight, 0)
        nn.init.constant_(self.stats_shift.bias, 0)

    def forward(self, x, stats_context):
        stats = stats_context.squeeze(1)
        scale = self.stats_scale(stats).unsqueeze(1)
        shift = self.stats_shift(stats).unsqueeze(1)

        shortcut = x
        x_norm = self.norm1(x)
        x_injected = x_norm * (1 + scale) + shift
        attn_out, _ = self.attn(x_injected, x_injected, x_injected, need_weights=False)
        x = shortcut + self.drop_path(attn_out)

        shortcut = x
        x_norm = self.norm2(x)
        x_injected = x_norm * (1 + scale) + shift
        x = shortcut + self.drop_path(self.mlp(x_injected))
        return x


class IntraPacketEncoder(nn.Module):
    def __init__(
        self,
        packets_per_flow,
        packet_shape,
        patch_size,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio,
        drop_rate,
        attn_drop_rate,
        drop_path_rate,
        token_pool_size=2,
    ):
        super().__init__()
        del token_pool_size
        self.packets_per_flow = packets_per_flow
        self.patch_h = packet_shape[0] // patch_size[0]
        self.patch_w = packet_shape[1] // patch_size[1]
        self.num_patches = self.patch_h * self.patch_w
        self.patch_embed = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                LocalFeatureBlock(embed_dim, num_heads, mlp_ratio, drop_rate, dpr[index], attn_drop_rate)
                for index in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.vertical_pool = VerticalPooling(self.patch_h, self.patch_w)

    def forward(self, img, stats_context, global_pos_embed, cls_tokens):
        batch_size = img.shape[0]
        x = self.patch_embed(img)
        x = x.flatten(2).transpose(1, 2)
        x = x.reshape(batch_size * self.packets_per_flow, -1, x.shape[-1])
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + global_pos_embed

        for block in self.blocks:
            x = block(x, stats_context=stats_context)

        x = self.norm(x)
        cls_token = x[:, :1]
        patch_tokens = x[:, 1:]
        pooled_patches = self.vertical_pool(patch_tokens)
        return torch.cat([cls_token, pooled_patches], dim=1)


class GlobalAggregationBlock(nn.Module):
    def __init__(self, dim, num_heads, tokens_per_packet, mlp_ratio=4.0, drop=0.0, drop_path_rate=0.0):
        super().__init__()
        self.tokens_per_packet = tokens_per_packet
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)
        self.stats_scale = nn.Linear(dim, dim)
        self.stats_shift = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        nn.init.constant_(self.stats_scale.weight, 0)
        nn.init.constant_(self.stats_scale.bias, 0)
        nn.init.constant_(self.stats_shift.weight, 0)
        nn.init.constant_(self.stats_shift.bias, 0)

    def forward(self, x, stats_features):
        stats_expanded = stats_features.repeat_interleave(self.tokens_per_packet, dim=1)
        scale = self.stats_scale(stats_expanded)
        shift = self.stats_shift(stats_expanded)

        shortcut = x
        x_norm = self.norm1(x)
        x_injected = x_norm * (1 + scale) + shift
        attn_out, _ = self.attn(x_injected, x_injected, x_injected, need_weights=False)
        x = shortcut + self.drop_path(attn_out)

        shortcut = x
        x_norm = self.norm2(x)
        x_injected = x_norm * (1 + scale) + shift
        x = shortcut + self.drop_path(self.mlp(x_injected))
        return x


class ResidualAggregation(nn.Module):
    def forward(self, packet_cls_before, packet_cls_after):
        return (packet_cls_before + packet_cls_after).mean(dim=1) * 0.5


class InterPacketEncoder(nn.Module):
    def __init__(
        self,
        packets_per_flow,
        tokens_per_packet,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio,
        drop_rate,
        drop_path_rate,
    ):
        super().__init__()
        self.packets_per_flow = packets_per_flow
        self.tokens_per_packet = tokens_per_packet
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                GlobalAggregationBlock(embed_dim, num_heads, tokens_per_packet, mlp_ratio, drop_rate, dpr[index])
                for index in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        packet_cls_indices = torch.arange(0, packets_per_flow * tokens_per_packet, tokens_per_packet)
        self.register_buffer("packet_cls_indices", packet_cls_indices, persistent=False)
        self.residual_aggregation = ResidualAggregation()

    def forward(self, packet_tokens, stats_features, packet_cls_before):
        batch_packets, _, dim = packet_tokens.shape
        batch_size = batch_packets // self.packets_per_flow
        x = packet_tokens.view(batch_size, -1, dim)

        for block in self.blocks:
            x = block(x, stats_features)

        x = self.norm(x)
        packet_cls_after = x[:, self.packet_cls_indices, :]
        cls_before = packet_cls_before.view(batch_size, self.packets_per_flow, dim)
        return self.residual_aggregation(cls_before, packet_cls_after)


class EdgeFlow(nn.Module):
    def __init__(
        self,
        num_classes=2,
        packets_per_flow=5,
        img_size=(30, 32),
        packet_shape=(6, 32),
        patch_size=(2, 2),
        embed_dim=128,
        depth_local_blocks=2,
        depth_global_blocks=2,
        num_heads=4,
        mlp_ratio=2.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        token_pool_size=2,
    ):
        super().__init__()
        del img_size
        self.packets_per_flow = packets_per_flow
        self.embed_dim = embed_dim

        patch_h = packet_shape[0] // patch_size[0]
        patch_w = packet_shape[1] // patch_size[1]
        num_patches = patch_h * patch_w
        self.tokens_per_packet = 1 + patch_w
        self.num_patches_plus_cls = num_patches + 1

        total_positions = packets_per_flow * self.num_patches_plus_cls
        self.global_pos_embed = nn.Parameter(torch.zeros(1, total_positions, embed_dim))
        self.global_cls_tokens = nn.Parameter(torch.zeros(1, packets_per_flow, 1, embed_dim))

        self.stats_encoder = StatsEncoder(embed_dim, drop_rate=drop_rate)
        self.intra_packet_encoder = IntraPacketEncoder(
            packets_per_flow=packets_per_flow,
            packet_shape=packet_shape,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth_local_blocks,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            token_pool_size=token_pool_size,
        )
        self.inter_packet_encoder = InterPacketEncoder(
            packets_per_flow=packets_per_flow,
            tokens_per_packet=self.tokens_per_packet,
            embed_dim=embed_dim,
            depth=depth_global_blocks,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes))

        nn.init.trunc_normal_(self.global_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.global_cls_tokens, std=0.02)
        self._init_weights()

    def _init_weights(self):
        self.apply(self._init_module_weights)

    def _init_module_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
            if module.weight is not None:
                nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, img, stats):
        batch_size = img.shape[0]
        stats_features = self.stats_encoder(stats)
        stats_context = stats_features.view(batch_size * self.packets_per_flow, 1, self.embed_dim)

        global_pos_per_packet = self.global_pos_embed.reshape(
            1,
            self.packets_per_flow,
            self.num_patches_plus_cls,
            self.embed_dim,
        )
        global_pos_per_packet = global_pos_per_packet.expand(batch_size, -1, -1, -1)
        global_pos_per_packet = global_pos_per_packet.reshape(
            batch_size * self.packets_per_flow,
            self.num_patches_plus_cls,
            self.embed_dim,
        )

        global_cls = self.global_cls_tokens.expand(batch_size, -1, -1, -1).reshape(
            batch_size * self.packets_per_flow,
            1,
            self.embed_dim,
        )

        packet_tokens = self.intra_packet_encoder(img, stats_context, global_pos_per_packet, global_cls)
        packet_cls_tokens = packet_tokens[:, :1, :]
        flow_token = self.inter_packet_encoder(packet_tokens, stats_features, packet_cls_tokens)
        return self.head(flow_token)

    def get_model_info(self):
        return {
            "model_name": "EdgeFlow",
            "tokens_per_packet": self.tokens_per_packet,
            "total_params": sum(parameter.numel() for parameter in self.parameters()),
            "trainable_params": sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad),
        }

    def prepare_for_inference(self):
        replaced_count = 0
        modules_to_replace = []
        for name, module in self.named_modules():
            if isinstance(module, (DropPath, nn.Dropout)):
                modules_to_replace.append(name)

        for name in modules_to_replace:
            parts = name.split(".")
            parent = self
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], nn.Identity())
            replaced_count += 1
        return replaced_count
