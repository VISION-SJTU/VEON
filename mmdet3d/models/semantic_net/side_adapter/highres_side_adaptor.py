import torch
from torch import nn
from detectron2.config import configurable
from torch.utils.checkpoint import checkpoint
from detectron2.utils.registry import Registry

HIGHRES_SIDE_ADAPTOR_REGISTRY = Registry("HIGHRES_SIDE_ADAPTOR")
HIGHRES_SIDE_ADAPTOR_REGISTRY.__doc__ = """
Registry for high resolution side adaptor.
"""

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, out_dim=-1):
        super().__init__()
        out_dim = dim if out_dim == -1 else out_dim
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(self, dim, hidden_dim, out_dim=-1):
        super().__init__()
        out_dim = dim if out_dim == -1 else out_dim
        self.conv1 = nn.Conv2d(dim, hidden_dim, stride=1, padding=1, kernel_size=3)
        self.gelu = nn.GELU()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, out_dim, stride=1, padding=1, kernel_size=3)
        self.ln2 = nn.LayerNorm(out_dim)
        self.dim, self.h_dim, self.out_dim = dim, hidden_dim, out_dim

    def forward(self, x, size=(1, 1)):
        B, L, dim = x.shape
        H, W = size
        assert H * W == L
        x = x.permute(0, 2, 1).reshape(B, dim, H, W).contiguous()
        x = self.gelu(self.conv1(x))
        x = self.ln1(x.reshape(B, self.h_dim, L).permute(0, 2, 1))
        x = x.permute(0, 2, 1).reshape(B, self.h_dim, H, W).contiguous()
        x = self.conv2(x)
        x = self.ln2(x.reshape(B, self.out_dim, L).permute(0, 2, 1))
        return x


class HighresSideAdaptorBlock(nn.Module):
    def __init__(self, dim, mlp_dim, neck_dim, pre_norm=False, use_checkpoint=False):
        super(HighresSideAdaptorBlock, self).__init__()
        self.ff = ConvBlock(dim, mlp_dim)
        self.use_checkpoint = use_checkpoint
        self.neck_add = nn.Linear(neck_dim, dim, bias=False)
        self.pre_norm = nn.LayerNorm(dim) if pre_norm else nn.Identity()
        self.ln_3 = nn.LayerNorm(dim)
        self.ln_4 = nn.LayerNorm(dim)

    def forward(self, x, clip_feature, side_shape):
        x = self.pre_norm(x)
        if self.use_checkpoint:
            x = checkpoint(self.ff, self.ln_3(x), side_shape) + x
        else:
            x = self.ff(self.ln_3(x), side_shape) + x
        b, _, h, w = clip_feature.shape
        projected = self.neck_add(clip_feature.flatten(2).transpose(1, 2))
        projected = projected.transpose(1, 2).reshape(b, -1, h, w)
        projected = nn.functional.interpolate(projected, size=side_shape)
        return self.ln_4(x + projected.flatten(2).transpose(1, 2))


class AttnManipulateBlock(nn.Module):
    def __init__(self, dim, mlp_dim, heads, dim_head, attn_layers,
                 supp_dim=384, pre_norm=False, use_checkpoint=False):
        super(AttnManipulateBlock, self).__init__()
        self.use_checkpoint = use_checkpoint
        self.pre_norm = nn.LayerNorm(dim) if pre_norm else nn.Identity()
        self.ff = ConvBlock(dim, mlp_dim, mlp_dim)

        self.attn_layers = attn_layers
        self.heads = heads
        self.dim_head = dim_head
        self.attn_out = attn_layers * heads * dim_head

        self.head_attn = FeedForward(mlp_dim, mlp_dim, self.attn_out)
        self.head_supp = FeedForward(mlp_dim, mlp_dim, supp_dim)

        self.ln_3 = nn.LayerNorm(dim)
        self.ln_4 = nn.LayerNorm(mlp_dim)

    def forward(self, x, side_shape=(1, 1), new_shape=(1, 1)):
        x = self.pre_norm(x)
        if self.use_checkpoint:
            x = checkpoint(self.ff, self.ln_3(x), side_shape)
            x = self.ln_4(x)
            attns = checkpoint(self.head_attn, x)
            supp = checkpoint(self.head_supp, x)
        else:
            x = self.ff(self.ln_3(x), side_shape)
            x = self.ln_4(x)
            attns = self.head_attn(x)
            supp = self.head_supp(x)

        H, W = side_shape
        h, w = new_shape
        B = x.shape[0]

        attns = attns.permute(0, 2, 1).reshape(B, -1, H, W)
        attns = nn.functional.interpolate(
            attns, size=(h, w), mode="bilinear", align_corners=False)
        attns = attns.permute(0, 2, 3, 1).contiguous()
        attns = attns.reshape(B, h * w, self.attn_layers, self.heads, self.dim_head)
        attns = torch.einsum("bmahd,bnahd->bmnah", attns, attns).permute(3, 0, 4, 1, 2)

        supp = supp.permute(0, 2, 1).reshape(B, -1, H, W)
        return attns, supp


class PatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding
    """
    def __init__(
            self,
            img_size=224,
            patch_size=16,
            in_chans=3,
            embed_dim=768,
            norm_layer=True,
            flatten=True,
            bias=True,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias)
        self.norm = nn.LayerNorm(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        _, c, h, w = x.shape
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x, (h, w)


@HIGHRES_SIDE_ADAPTOR_REGISTRY.register()
class HighresSideAdaptorNetwork(nn.Module):
    @configurable
    def __init__(self, patch_embed, hsa_net_body, rear_block, fusion_layers):
        super().__init__()
        self.patch_embed = patch_embed
        self.hsa_net_body = hsa_net_body
        self.rear_block = rear_block
        self.fusion_layers = fusion_layers

    @classmethod
    def from_config(cls, cfg, attn_layers):
        hsa = cfg.MODEL.HIGHRES_SIDE_ADAPTOR
        patch_embed = PatchEmbed(hsa.INPUT_SIZE, hsa.PATCH_SHAPE,
                                 embed_dim=hsa.DIM, norm_layer=False)
        hsa_net_body = nn.ModuleList(
            HighresSideAdaptorBlock(hsa.DIM, hsa.MLP_DIM, hsa.CLIP_DIM,
                                    pre_norm=(i == 0), use_checkpoint=True)
            for i in range(len(hsa.FUSION_LAYERS))
        )
        rear_block = AttnManipulateBlock(
            dim=hsa.DIM, mlp_dim=hsa.MLP_DIM, heads=hsa.NUM_HEADS,
            dim_head=hsa.ATTN_MANIP.DIM_HEAD, attn_layers=attn_layers,
            supp_dim=hsa.ATTN_MANIP.SUPP_DIM, use_checkpoint=True)
        return {
            "patch_embed": patch_embed,
            "hsa_net_body": hsa_net_body,
            "rear_block": rear_block,
            "fusion_layers": hsa.FUSION_LAYERS,
        }

    def forward(self, image, clip_features):
        x, side_shape = self.patch_embed(image)
        for block, layer in zip(self.hsa_net_body, self.fusion_layers):
            x = block(x, clip_features[layer].contiguous(), side_shape)
        return self.rear_block(x, side_shape, clip_features[1].shape[-2:])


def build_hsa_network(cfg, attn_layers):
    name = cfg.MODEL.HIGHRES_SIDE_ADAPTOR.NAME
    return HIGHRES_SIDE_ADAPTOR_REGISTRY.get(name)(cfg, attn_layers)
