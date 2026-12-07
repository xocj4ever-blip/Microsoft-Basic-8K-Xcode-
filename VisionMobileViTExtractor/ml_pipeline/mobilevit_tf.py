"""
MobileViT implementation strictly in TensorFlow (tf.keras).

Implements the MobileViT architecture (Mehta & Rastegari, ICLR 2022)
using Core ML (.mlmodel neuralnetwork)-friendly ops (max tensor rank <= 5,
4D batched matmul attention, static shapes) so the trained model exports
cleanly via coremltools to a single .mlmodel file for Apple Vision / Core ML.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass(frozen=True)
class MobileViTConfig:
    """Hyperparameters for MobileViT variants."""

    name: str
    dims: Tuple[int, int, int]
    channels: Tuple[int, ...]
    expansion_factor: int
    transformer_depths: Tuple[int, int, int] = (2, 4, 3)
    num_heads: int = 4
    patch_size: int = 2
    dropout_rate: float = 0.1


MOBILEVIT_CONFIGS: Dict[str, MobileViTConfig] = {
    "xxs": MobileViTConfig(
        name="mobilevit_xxs",
        dims=(64, 80, 96),
        channels=(16, 16, 24, 24, 48, 48, 64, 64, 80, 80, 320),
        expansion_factor=2,
        transformer_depths=(2, 4, 3),
        num_heads=4,
        patch_size=2,
        dropout_rate=0.1,
    ),
    "xs": MobileViTConfig(
        name="mobilevit_xs",
        dims=(96, 120, 144),
        channels=(16, 32, 48, 48, 64, 64, 80, 80, 96, 96, 384),
        expansion_factor=4,
        transformer_depths=(2, 4, 3),
        num_heads=4,
        patch_size=2,
        dropout_rate=0.1,
    ),
    "s": MobileViTConfig(
        name="mobilevit_s",
        dims=(144, 192, 240),
        channels=(16, 32, 64, 64, 96, 96, 128, 128, 160, 160, 640),
        expansion_factor=4,
        transformer_depths=(2, 4, 3),
        num_heads=4,
        patch_size=2,
        dropout_rate=0.1,
    ),
}


def conv_bn_swish(
    x: tf.Tensor,
    filters: int,
    kernel_size: int = 3,
    strides: int = 1,
    name: str = "conv",
) -> tf.Tensor:
    """Standard Conv2D -> BatchNormalization -> Swish block."""
    x = layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{name}_bn")(x)
    x = layers.Activation("swish", name=f"{name}_swish")(x)
    return x


def inverted_residual_block(
    x: tf.Tensor,
    expanded_channels: int,
    output_channels: int,
    strides: int = 1,
    name: str = "mv2",
) -> tf.Tensor:
    """MobileNetV2 inverted residual block (MV2) with Swish activation."""
    in_channels = x.shape[-1]
    use_residual = strides == 1 and in_channels == output_channels

    # Pointwise expansion
    y = conv_bn_swish(x, expanded_channels, kernel_size=1, strides=1, name=f"{name}_expand")

    # Depthwise convolution
    y = layers.DepthwiseConv2D(
        kernel_size=3,
        strides=strides,
        padding="same",
        use_bias=False,
        name=f"{name}_dwconv",
    )(y)
    y = layers.BatchNormalization(momentum=0.9, name=f"{name}_dwbn")(y)
    y = layers.Activation("swish", name=f"{name}_dwswish")(y)

    # Pointwise linear projection
    y = layers.Conv2D(
        filters=output_channels,
        kernel_size=1,
        strides=1,
        padding="same",
        use_bias=False,
        name=f"{name}_project_conv",
    )(y)
    y = layers.BatchNormalization(momentum=0.9, name=f"{name}_project_bn")(y)

    if use_residual:
        y = layers.Add(name=f"{name}_add")([x, y])
    return y


class PatchMultiHeadAttention(layers.Layer):
    """
    Core ML-friendly Multi-Head Self-Attention over unfolded MobileViT patches.

    Expects input tensor of static shape (B, P, N, D), where:
      - P = patch_h * patch_w (pixel slots within each patch)
      - N = (H // patch_h) * (W // patch_w) (number of patches)
      - D = embedding dimension (divisible by num_heads)

    Attention is computed across the N patches for each pixel slot P
    independently, keeping all intermediate matmuls at rank 4 for reliable
    Core ML .mlmodel (neuralnetwork) conversion.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout_rate = dropout_rate

        self.q_proj = layers.Dense(embed_dim, use_bias=True, name="q_proj")
        self.k_proj = layers.Dense(embed_dim, use_bias=True, name="k_proj")
        self.v_proj = layers.Dense(embed_dim, use_bias=True, name="v_proj")
        self.out_proj = layers.Dense(embed_dim, use_bias=True, name="out_proj")
        self.attn_drop = layers.Dropout(dropout_rate, name="attn_drop")

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        # Static spatial/patch dimensions from graph shape
        p_dim = int(inputs.shape[1])
        n_dim = int(inputs.shape[2])
        batch_p_heads = p_dim * self.num_heads

        # Project Q, K, V: (B, P, N, D)
        q = self.q_proj(inputs)
        k = self.k_proj(inputs)
        v = self.v_proj(inputs)

        # Split heads and fold (P, num_heads) -> rank 4: (B, P * num_heads, N, head_dim)
        def split_heads(t: tf.Tensor) -> tf.Tensor:
            t = tf.reshape(t, (-1, p_dim, n_dim, self.num_heads, self.head_dim))
            t = tf.transpose(t, perm=(0, 1, 3, 2, 4))
            return tf.reshape(t, (-1, batch_p_heads, n_dim, self.head_dim))

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # Scaled dot-product attention: (B, P * num_heads, N, N)
        scores = tf.matmul(q, k, transpose_b=True) * self.scale
        weights = tf.nn.softmax(scores, axis=-1)
        weights = self.attn_drop(weights, training=training)

        # Context: (B, P * num_heads, N, head_dim)
        context = tf.matmul(weights, v)

        # Merge heads back to (B, P, N, D)
        context = tf.reshape(context, (-1, p_dim, self.num_heads, n_dim, self.head_dim))
        context = tf.transpose(context, perm=(0, 1, 3, 2, 4))
        context = tf.reshape(context, (-1, p_dim, n_dim, self.embed_dim))
        return self.out_proj(context)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "embed_dim": self.embed_dim,
                "num_heads": self.num_heads,
                "dropout_rate": self.dropout_rate,
            }
        )
        return cfg


def transformer_encoder_block(
    x: tf.Tensor,
    embed_dim: int,
    num_heads: int,
    mlp_ratio: int = 2,
    dropout_rate: float = 0.1,
    name: str = "transformer",
) -> tf.Tensor:
    """Pre-norm Transformer encoder block for MobileViT."""
    # Self-Attention branch
    norm1 = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(x)
    attn = PatchMultiHeadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        name=f"{name}_mha",
    )(norm1)
    attn = layers.Dropout(dropout_rate, name=f"{name}_attn_drop")(attn)
    x = layers.Add(name=f"{name}_add1")([x, attn])

    # Feed-forward MLP branch
    norm2 = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(x)
    mlp = layers.Dense(embed_dim * mlp_ratio, name=f"{name}_mlp_fc1")(norm2)
    mlp = layers.Activation("swish", name=f"{name}_mlp_swish")(mlp)
    mlp = layers.Dropout(dropout_rate, name=f"{name}_mlp_drop1")(mlp)
    mlp = layers.Dense(embed_dim, name=f"{name}_mlp_fc2")(mlp)
    mlp = layers.Dropout(dropout_rate, name=f"{name}_mlp_drop2")(mlp)
    x = layers.Add(name=f"{name}_add2")([x, mlp])
    return x


def mobilevit_block(
    x: tf.Tensor,
    projection_dim: int,
    transformer_depth: int,
    num_heads: int = 4,
    patch_size: int = 2,
    dropout_rate: float = 0.1,
    name: str = "mvit",
) -> tf.Tensor:
    """
    MobileViT block combining local convolutional representations with
    global patch-level Transformer self-attention and feature fusion.
    """
    in_channels = int(x.shape[-1])
    h = int(x.shape[1])
    w = int(x.shape[2])
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"Feature map ({h}x{w}) in {name} must be divisible by patch_size ({patch_size})"
        )

    h_p = h // patch_size
    w_p = w // patch_size
    num_patches = h_p * w_p
    patch_area = patch_size * patch_size

    # 1. Local representation: 3x3 conv -> 1x1 projection conv
    local_feat = conv_bn_swish(x, in_channels, kernel_size=3, strides=1, name=f"{name}_local3x3")
    local_feat = layers.Conv2D(
        filters=projection_dim,
        kernel_size=1,
        strides=1,
        padding="same",
        use_bias=False,
        name=f"{name}_local1x1",
    )(local_feat)

    # 2. Unfold (B, H, W, D) -> (B, P, N, D) using rank <= 5 operations
    # (B, H_p, ph, W, D) -> (B, H_p, W, ph, D) -> (B, H_p, W_p, pw, ph * D) -> (B, N, P, D) -> (B, P, N, D)
    unfolded = layers.Reshape((h_p, patch_size, w, projection_dim), name=f"{name}_unfold_r1")(local_feat)
    unfolded = layers.Permute((1, 3, 2, 4), name=f"{name}_unfold_p1")(unfolded)
    unfolded = layers.Reshape((h_p, w_p, patch_size, patch_size * projection_dim), name=f"{name}_unfold_r2")(unfolded)
    unfolded = layers.Reshape((num_patches, patch_area, projection_dim), name=f"{name}_unfold_r3")(unfolded)
    unfolded = layers.Permute((2, 1, 3), name=f"{name}_unfold_p2")(unfolded)

    # 3. Global representation via stacked Transformer encoders
    global_feat = unfolded
    for idx in range(transformer_depth):
        global_feat = transformer_encoder_block(
            global_feat,
            embed_dim=projection_dim,
            num_heads=num_heads,
            mlp_ratio=2,
            dropout_rate=dropout_rate,
            name=f"{name}_tr{idx + 1}",
        )
    global_feat = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_post_ln")(global_feat)

    # 4. Fold (B, P, N, D) -> (B, H, W, D) using exact inverse rank <= 5 operations
    folded = layers.Permute((2, 1, 3), name=f"{name}_fold_p1")(global_feat)
    folded = layers.Reshape((h_p, w_p, patch_size, patch_size * projection_dim), name=f"{name}_fold_r1")(folded)
    folded = layers.Reshape((h_p, w, patch_size, projection_dim), name=f"{name}_fold_r2")(folded)
    folded = layers.Permute((1, 3, 2, 4), name=f"{name}_fold_p2")(folded)
    folded = layers.Reshape((h, w, projection_dim), name=f"{name}_fold_r3")(folded)

    # 5. Fusion: 1x1 conv -> concat with residual input -> 3x3 conv
    fused = conv_bn_swish(folded, in_channels, kernel_size=1, strides=1, name=f"{name}_fuse1x1")
    fused = layers.Concatenate(axis=-1, name=f"{name}_concat")([x, fused])
    fused = conv_bn_swish(fused, in_channels, kernel_size=3, strides=1, name=f"{name}_fuse3x3")
    return fused


def build_mobilevit(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    variant: str = "xxs",
) -> keras.Model:
    """
    Build a complete MobileViT image classification model in TensorFlow.

    Args:
        num_classes: Number of target document/image classes.
        input_shape: Input RGB image shape (H, W, 3). Both H and W should be
                     multiples of 32 (default 256x256x3).
        variant: One of "xxs", "xs", or "s".

    Returns:
        A compiled-ready tf.keras.Model with input named "image" and
        softmax probability output named "classLabelProbs".
    """
    if variant not in MOBILEVIT_CONFIGS:
        raise ValueError(f"Unknown MobileViT variant '{variant}'. Choose from {list(MOBILEVIT_CONFIGS)}")
    if input_shape[0] % 32 != 0 or input_shape[1] % 32 != 0:
        raise ValueError(f"input_shape height/width must be multiples of 32, got {input_shape}")

    cfg = MOBILEVIT_CONFIGS[variant]
    ch = cfg.channels
    exp = cfg.expansion_factor

    inputs = keras.Input(shape=input_shape, name="image")

    # Stem: 256 -> 128
    x = conv_bn_swish(inputs, ch[0], kernel_size=3, strides=2, name="stem")

    # Stage 1: 128 -> 128
    x = inverted_residual_block(x, ch[0] * exp, ch[1], strides=1, name="stage1_mv2")

    # Stage 2: 128 -> 64
    x = inverted_residual_block(x, ch[1] * exp, ch[2], strides=2, name="stage2_mv2_1")
    x = inverted_residual_block(x, ch[2] * exp, ch[3], strides=1, name="stage2_mv2_2")
    x = inverted_residual_block(x, ch[3] * exp, ch[3], strides=1, name="stage2_mv2_3")

    # Stage 3: 64 -> 32 + MobileViT Block 1
    x = inverted_residual_block(x, ch[3] * exp, ch[4], strides=2, name="stage3_mv2")
    x = mobilevit_block(
        x,
        projection_dim=cfg.dims[0],
        transformer_depth=cfg.transformer_depths[0],
        num_heads=cfg.num_heads,
        patch_size=cfg.patch_size,
        dropout_rate=cfg.dropout_rate,
        name="stage3_mvit",
    )

    # Stage 4: 32 -> 16 + MobileViT Block 2
    x = inverted_residual_block(x, ch[5] * exp, ch[6], strides=2, name="stage4_mv2")
    x = mobilevit_block(
        x,
        projection_dim=cfg.dims[1],
        transformer_depth=cfg.transformer_depths[1],
        num_heads=cfg.num_heads,
        patch_size=cfg.patch_size,
        dropout_rate=cfg.dropout_rate,
        name="stage4_mvit",
    )

    # Stage 5: 16 -> 8 + MobileViT Block 3
    x = inverted_residual_block(x, ch[7] * exp, ch[8], strides=2, name="stage5_mv2")
    x = mobilevit_block(
        x,
        projection_dim=cfg.dims[2],
        transformer_depth=cfg.transformer_depths[2],
        num_heads=cfg.num_heads,
        patch_size=cfg.patch_size,
        dropout_rate=cfg.dropout_rate,
        name="stage5_mvit",
    )

    # Head: 1x1 expansion -> GlobalAveragePooling2D -> Dropout -> Softmax classifier
    x = conv_bn_swish(x, ch[10], kernel_size=1, strides=1, name="head_conv")
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.Dropout(cfg.dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classLabelProbs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=cfg.name)
