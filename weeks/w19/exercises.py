"""Week 19 exercises: ViT, CLIP and vision-language models.

Implement each function, then grade yourself:

    pytest weeks/w19 -q                  # all tests (exercises + debug drills)
    pytest weeks/w19 -k clip_loss        # one exercise
    python check.py weeks/w19            # the gate

Rules: PyTorch only (plus the standard library). Read the docstring first: it
states shapes, dtypes, the source equation and the constraints. The exercises get
harder as the numbers go up. Lecture notes: weeks/w19/notes.md. Paper guides:
papers/vit.md and papers/clip.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Exercise 1: patchify / unpatchify (ViT eq. 1)
# ---------------------------------------------------------------------------
def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Cut images into non-overlapping P x P patches and flatten each one (ViT eq. 1).

    Args:
        images: (B, C, H, W), H and W divisible by patch_size (else ValueError).
        patch_size: P.
    Returns:
        (B, N, C * P * P) with N = (H // P) * (W // P). Patches are in row-major
        order (patch (i, j) of the (H//P, W//P) grid is index i * (W // P) + j),
        and each patch is flattened in (C, P, P) order, so that for
        conv = nn.Conv2d(C, D, P, stride=P):
            patchify(x, P) @ conv.weight.reshape(D, -1).T + conv.bias
              == conv(x).flatten(2).transpose(1, 2)
    Constraints: no Python loops; reshape and permute only.
    Notes: notes.md section 1.
    """
    raise NotImplementedError("Exercise 1: patchify")


def unpatchify(patches: torch.Tensor, patch_size: int, image_size: tuple[int, int],
               channels: int = 3) -> torch.Tensor:
    """Inverse of patchify: (B, N, C*P*P) -> (B, C, H, W) with (H, W) = image_size."""
    raise NotImplementedError("Exercise 1: unpatchify")


# ---------------------------------------------------------------------------
# Exercise 2: ViT parameter and FLOP accounting (ViT Table 1)
# ---------------------------------------------------------------------------
def vit_num_params(image_size: int, patch_size: int, width: int, depth: int, mlp_dim: int,
                   num_classes: int, channels: int = 3) -> int:
    """Exact parameter count of a standard pre-LN ViT classifier (ViT section 3.1).

    Architecture (all Linear layers have biases):
      patch embedding Linear(C*P*P -> D); a learnable [class] token (D,);
      learnable position embeddings (N + 1, D);
      depth x [LayerNorm(D), attention with fused QKV Linear(D -> 3D) and output
              Linear(D -> D), LayerNorm(D), MLP Linear(D -> mlp_dim) -> GELU ->
              Linear(mlp_dim -> D)];
      a final LayerNorm(D); a linear head Linear(D -> num_classes) (none if 0).
    Returns: an int. ViT-B/16 at 224 px with 1000 classes has 86,567,656.
    Notes: notes.md section 2.
    """
    raise NotImplementedError("Exercise 2: vit_num_params")


def vit_forward_flops(image_size: int, patch_size: int, width: int, depth: int, mlp_dim: int,
                      num_classes: int, channels: int = 3) -> int:
    """Forward-pass FLOPs for ONE image of the ViT in vit_num_params.

    Count only matrix multiplies, at 2 FLOPs per multiply-accumulate: the patch
    embedding, QKV, Q K^T, (attention) V, the output projection, both MLP layers and
    the head (applied to the [class] token only). Ignore softmax, LayerNorm, GELU,
    biases and additions. T = N + 1 tokens go through every block.
    Returns: an int. (Vision papers usually quote multiply-accumulates as "FLOPs",
    which is half of this number.)
    Notes: notes.md section 2.
    """
    raise NotImplementedError("Exercise 2: vit_forward_flops")


# ---------------------------------------------------------------------------
# Exercise 3: resize position embeddings for a new resolution (ViT section 3.2)
# ---------------------------------------------------------------------------
def interpolate_pos_embed(pos_embed: torch.Tensor, old_grid: tuple[int, int],
                          new_grid: tuple[int, int], num_prefix_tokens: int = 1,
                          mode: str = "bicubic") -> torch.Tensor:
    """2D-interpolate learned position embeddings to a new patch grid (ViT section 3.2).

    Args:
        pos_embed: (1, num_prefix_tokens + gh * gw, D). The first num_prefix_tokens rows
            belong to [class] (and any register) tokens; the rest are the patch grid in
            row-major order, grid shape old_grid = (gh, gw).
        new_grid: (nh, nw), the patch grid at the new resolution.
        mode: passed to F.interpolate ("bicubic" as in timm, or "bilinear").
    Returns:
        (1, num_prefix_tokens + nh * nw, D). Prefix rows are copied unchanged. The grid
        rows are interpolated as a (D, gh, gw) image with
        F.interpolate(..., size=new_grid, mode=mode, align_corners=False).
    Notes: notes.md section 3.
    """
    raise NotImplementedError("Exercise 3: interpolate_pos_embed")


# ---------------------------------------------------------------------------
# Exercise 4: the CLIP loss (CLIP section 2.3, Figure 3)
# ---------------------------------------------------------------------------
def clip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, log_scale: torch.Tensor,
              max_scale: float = 100.0) -> torch.Tensor:
    """Symmetric InfoNCE loss of CLIP (Radford et al. 2021, section 2.3 and Figure 3).

    Args:
        image_emb: (N, D) image embeddings, NOT normalized. Row i pairs with text row i.
        text_emb: (N, D) text embeddings, NOT normalized.
        log_scale: 0-dim tensor t; the logit scale is exp(t), clipped at max_scale
            (CLIP section 2.5: logits are never scaled by more than 100).
    Returns:
        0-dim tensor: (CE(logits, arange(N)) + CE(logits.T, arange(N))) / 2, each
        cross-entropy averaged over the batch, with
        logits = min(exp(t), max_scale) * normalize(image_emb) @ normalize(text_emb).T.
        Differentiable w.r.t. all three inputs (gradient w.r.t. t is 0 when clipped).
    Notes: notes.md section 4.
    """
    raise NotImplementedError("Exercise 4: clip_loss")


# ---------------------------------------------------------------------------
# Exercise 5: the CLIP loss backward pass, by hand
# ---------------------------------------------------------------------------
def clip_loss_backward(image_emb: torch.Tensor, text_emb: torch.Tensor, log_scale: torch.Tensor,
                       max_scale: float = 100.0):
    """The loss of Exercise 4 and its gradients, derived by hand (no autograd).

    Args: as in clip_loss.
    Returns:
        (loss, d_image, d_text, d_log_scale): loss and d_log_scale are 0-dim tensors,
        d_image and d_text have the shapes of image_emb and text_emb.
    Constraints: must run inside torch.inference_mode(), so no autograd. Derive it:
        G = dL/dlogits = (softmax(logits, dim=1) - I + softmax(logits, dim=0) - I) / (2N),
        then chain through the scale, the matmul and the L2 normalization
        d(x / |x|) = (I - u u^T) / |x| dx (notes.md section 4.3).
    """
    raise NotImplementedError("Exercise 5: clip_loss_backward")


# ---------------------------------------------------------------------------
# Exercise 6: the SigLIP loss (SigLIP section 3.2, Algorithm 1)
# ---------------------------------------------------------------------------
def siglip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, log_t: torch.Tensor,
                bias: torch.Tensor) -> torch.Tensor:
    """Pairwise sigmoid loss of SigLIP (Zhai et al. 2023, section 3.2 and Algorithm 1).

    Args:
        image_emb, text_emb: (N, D), NOT normalized; row i of each is a positive pair.
        log_t: 0-dim tensor t'; the temperature is t = exp(t') (paper init: log 10).
        bias: 0-dim tensor b (paper init: -10).
    Returns:
        0-dim tensor  -(1/N) * sum_{i,j} log sigmoid(z_ij * (t * x_i . y_j + b)),
        with x, y the L2-normalized rows and z_ij = +1 if i == j else -1.
        Note the 1/N: it is a sum over all N^2 pairs divided by N, not a mean.
    Constraints: stable for |logits| up to 1e4 (use F.logsigmoid, never log(sigmoid)).
    Notes: notes.md section 5.
    """
    raise NotImplementedError("Exercise 6: siglip_loss")


# ---------------------------------------------------------------------------
# Exercise 7: SigLIP's chunked multi-device loss (SigLIP section 3.3, Figure 1)
# ---------------------------------------------------------------------------
def siglip_loss_chunked(image_emb: torch.Tensor, text_emb: torch.Tensor, log_t: torch.Tensor,
                        bias: torch.Tensor, num_devices: int) -> torch.Tensor:
    """The SigLIP loss computed the way the paper shards it over devices.

    Simulate num_devices devices that each hold b = N / num_devices consecutive rows of
    both image_emb and text_emb. Step 0: every device scores its images against its own
    texts (the positives and in-chunk negatives). Then, num_devices - 1 times, every
    device passes its current text chunk to its neighbour (device d receives the chunk
    of device d + 1, cyclically) and scores its images against the new chunk (all
    negatives). Sum every block's sum of -log sigmoid terms, divide by N.

    Returns: the same value (and gradients) as siglip_loss.
    Constraints: never form an (N, N) tensor: the largest score block is (b, b).
        N must be divisible by num_devices (else ValueError).
    Notes: notes.md section 5.2.
    """
    raise NotImplementedError("Exercise 7: siglip_loss_chunked")


# ---------------------------------------------------------------------------
# Exercise 8: zero-shot classifier with prompt ensembling (CLIP section 3.1.4)
# ---------------------------------------------------------------------------
def zero_shot_classifier(template_embs: torch.Tensor) -> torch.Tensor:
    """Build CLIP zero-shot classifier weights by ensembling prompts in embedding space.

    Args:
        template_embs: (K, T, D) text-encoder outputs for K classes x T prompt templates
            (e.g. "a photo of a {}." and "a blurry photo of a {}."), NOT normalized.
    Returns:
        (K, D): for each class, L2-normalize every template embedding, average over the
        T templates, then L2-normalize the average (CLIP section 3.1.4: "we construct
        the ensemble over the embedding space instead of probability space").
    """
    raise NotImplementedError("Exercise 8: zero_shot_classifier")


def zero_shot_predict(image_emb: torch.Tensor, classifier: torch.Tensor,
                      scale: float = 100.0) -> torch.Tensor:
    """Class probabilities softmax(scale * normalize(image_emb) @ classifier.T), shape (B, K).

    This is multinomial logistic regression with L2-normalized inputs and weights, no
    bias and temperature 1/scale (CLIP section 3.1.2).
    """
    raise NotImplementedError("Exercise 8: zero_shot_predict")


# ---------------------------------------------------------------------------
# Exercise 9: mean attention distance (ViT section 4.5, Figure 7 right, Appendix D.7)
# ---------------------------------------------------------------------------
def mean_attention_distance(attn: torch.Tensor, grid_size: tuple[int, int], patch_size: int,
                            num_prefix_tokens: int = 1) -> torch.Tensor:
    """Per-head mean attention distance in pixels, ViT's analogue of receptive-field size.

    Args:
        attn: (B, H, T, T) attention probabilities of one layer (rows sum to 1), with
            T = num_prefix_tokens + gh * gw; patch tokens in row-major order.
        grid_size: (gh, gw).
        patch_size: P, in pixels.
    Returns:
        (H,) float tensor. For every image, head and PATCH query q: drop the prefix keys,
        renormalize q's weights over the patch keys to sum to 1 (attention parked on
        [class] must not count as "local"), and take the weighted mean of the Euclidean
        distances between patch centres, P * sqrt(dr^2 + dc^2). Then average over
        queries and images. Prefix-token queries are ignored.
    Constraints: no Python loops over tokens.
    """
    raise NotImplementedError("Exercise 9: mean_attention_distance")


# ---------------------------------------------------------------------------
# Exercise 10: splice image tokens into a text batch (LLaVA)
# ---------------------------------------------------------------------------
def build_vlm_inputs(input_ids: torch.Tensor, attention_mask: torch.Tensor,
                     loss_mask: torch.Tensor, image_features: torch.Tensor,
                     embed_tokens: nn.Embedding, image_token_id: int, ignore_index: int = -100):
    """Replace every <image> placeholder with its image tokens, LLaVA style.

    Args:
        input_ids: (B, L) long, right-padded. Row b holds n_b >= 0 placeholders equal to
            image_token_id (rows may differ).
        attention_mask: (B, L) long, 1 on real tokens, 0 on padding.
        loss_mask: (B, L) bool, True on the tokens to train on (the caption or answer);
            never True on padding or on a placeholder.
        image_features: (sum_b n_b, M, d) projected image tokens, one block per
            placeholder, in reading order (row 0 left to right, then row 1, ...).
        embed_tokens: the language model's token embedding, d = embedding_dim.
    Returns:
        (inputs_embeds, new_attention_mask, labels):
          inputs_embeds (B, L', d): each row's real tokens embedded, with each
              placeholder replaced by its M image tokens; right-padded with zeros to
              L' = max over rows of (real length + n_b * (M - 1)).
          new_attention_mask (B, L') long: 1 on real text and image positions, 0 on pads.
          labels (B, L') long: the token id where loss_mask was True, ignore_index
              everywhere else (image positions, prompt, padding). Labels are NOT shifted:
              Hugging Face causal LMs shift them inside the loss.
        Raise ValueError if the number of placeholders differs from len(image_features).
    Notes: notes.md section 6.
    """
    raise NotImplementedError("Exercise 10: build_vlm_inputs")
