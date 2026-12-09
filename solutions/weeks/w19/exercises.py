"""Week 19 exercises: ViT, CLIP and vision-language models. REFERENCE SOLUTIONS.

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
    B, C, H, W = images.shape
    P = patch_size
    if H % P or W % P:
        raise ValueError(f"image size {(H, W)} is not divisible by patch size {P}")
    gh, gw = H // P, W // P
    x = images.reshape(B, C, gh, P, gw, P)      # split each spatial axis into (grid, within-patch)
    x = x.permute(0, 2, 4, 1, 3, 5)             # (B, gh, gw, C, P, P): grid axes first, row-major
    return x.reshape(B, gh * gw, C * P * P)     # flatten each patch in (C, P, P) order


def unpatchify(patches: torch.Tensor, patch_size: int, image_size: tuple[int, int],
               channels: int = 3) -> torch.Tensor:
    """Inverse of patchify: (B, N, C*P*P) -> (B, C, H, W) with (H, W) = image_size."""
    B = patches.shape[0]
    P, (H, W), C = patch_size, image_size, channels
    gh, gw = H // P, W // P
    x = patches.reshape(B, gh, gw, C, P, P).permute(0, 3, 1, 4, 2, 5)   # (B, C, gh, P, gw, P)
    return x.reshape(B, C, H, W)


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
    D, M = width, mlp_dim
    n = (image_size // patch_size) ** 2
    patch = channels * patch_size**2 * D + D
    cls_and_pos = D + (n + 1) * D
    block = 2 * D + (3 * D * D + 3 * D) + (D * D + D) + 2 * D + (D * M + M) + (M * D + D)
    head = D * num_classes + num_classes if num_classes else 0
    return patch + cls_and_pos + depth * block + 2 * D + head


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
    D, M = width, mlp_dim
    n = (image_size // patch_size) ** 2
    T = n + 1
    patch = 2 * n * (channels * patch_size**2) * D
    per_block = 2 * T * D * (3 * D) + 2 * T * T * D + 2 * T * T * D + 2 * T * D * D + 2 * (2 * T * D * M)
    head = 2 * D * num_classes
    return patch + depth * per_block + head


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
    prefix, grid = pos_embed[:, :num_prefix_tokens], pos_embed[:, num_prefix_tokens:]
    (gh, gw), D = old_grid, pos_embed.shape[-1]
    grid = grid.reshape(1, gh, gw, D).permute(0, 3, 1, 2)               # (1, D, gh, gw): an image
    grid = F.interpolate(grid, size=tuple(new_grid), mode=mode, align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], D)
    return torch.cat([prefix, grid], dim=1)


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
    img = F.normalize(image_emb, dim=-1)                   # every ROW to unit norm
    txt = F.normalize(text_emb, dim=-1)
    scale = torch.clamp(log_scale, max=math.log(max_scale)).exp()
    logits = scale * img @ txt.T                           # (N, N); row i = image i vs every text
    labels = torch.arange(len(logits), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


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
    N = image_emb.shape[0]
    xi_norm = image_emb.norm(dim=-1, keepdim=True)
    xt_norm = text_emb.norm(dim=-1, keepdim=True)
    u, v = image_emb / xi_norm, text_emb / xt_norm
    clipped = bool(log_scale > math.log(max_scale))     # torch.clamp passes the gradient at equality
    scale = math.exp(min(float(log_scale), math.log(max_scale)))
    S = u @ v.T                                            # cosine similarities
    Z = scale * S                                          # logits
    eye = torch.eye(N, dtype=Z.dtype, device=Z.device)
    lse_row = torch.logsumexp(Z, dim=1)
    lse_col = torch.logsumexp(Z, dim=0)
    diag = Z.diagonal()
    loss = 0.5 * ((lse_row - diag).mean() + (lse_col - diag).mean())
    P_row = torch.softmax(Z, dim=1)                        # image -> text probabilities
    P_col = torch.softmax(Z, dim=0)                        # text -> image probabilities (columns)
    G = (P_row - eye + P_col - eye) / (2 * N)              # dL/dZ
    d_u = scale * G @ v                                    # dL/du = s G V
    d_v = scale * G.T @ u                                  # dL/dv = s G^T U
    # Through x -> x/|x|: remove the radial component, then divide by |x|.
    d_image = (d_u - (d_u * u).sum(-1, keepdim=True) * u) / xi_norm
    d_text = (d_v - (d_v * v).sum(-1, keepdim=True) * v) / xt_norm
    # dZ/dt = Z (since Z = exp(t) S), so dL/dt = sum(G * Z); zero once the clip is active.
    d_log_scale = torch.zeros((), dtype=Z.dtype) if clipped else (G * Z).sum()
    return loss, d_image, d_text, d_log_scale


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
    x = F.normalize(image_emb, dim=-1)
    y = F.normalize(text_emb, dim=-1)
    logits = log_t.exp() * x @ y.T + bias
    n = logits.shape[0]
    labels = 2 * torch.eye(n, dtype=logits.dtype, device=logits.device) - 1   # +1 diagonal, -1 elsewhere
    return -F.logsigmoid(labels * logits).sum() / n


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
    n = image_emb.shape[0]
    if n % num_devices:
        raise ValueError(f"batch {n} is not divisible by {num_devices} devices")
    b = n // num_devices
    t = log_t.exp()
    x = F.normalize(image_emb, dim=-1).split(b)            # device d holds images x[d]
    y = list(F.normalize(text_emb, dim=-1).split(b))       # ... and, at first, texts y[d]
    owner = list(range(num_devices))                       # whose text chunk each device holds now
    eye = torch.eye(b, dtype=image_emb.dtype, device=image_emb.device)
    total = image_emb.new_zeros(())
    for step in range(num_devices):
        for d in range(num_devices):
            logits = t * x[d] @ y[d].T + bias              # (b, b) block, never (N, N)
            labels = 2 * eye - 1 if owner[d] == d else -torch.ones_like(logits)
            total = total + (-F.logsigmoid(labels * logits)).sum()
        y = y[1:] + y[:1]                                  # ring exchange: d receives chunk of d + 1
        owner = owner[1:] + owner[:1]
    return total / n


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
    w = F.normalize(template_embs, dim=-1).mean(dim=1)     # average of unit vectors
    return F.normalize(w, dim=-1)                          # back onto the sphere


def zero_shot_predict(image_emb: torch.Tensor, classifier: torch.Tensor,
                      scale: float = 100.0) -> torch.Tensor:
    """Class probabilities softmax(scale * normalize(image_emb) @ classifier.T), shape (B, K).

    This is multinomial logistic regression with L2-normalized inputs and weights, no
    bias and temperature 1/scale (CLIP section 3.1.2).
    """
    return torch.softmax(scale * F.normalize(image_emb, dim=-1) @ classifier.T, dim=-1)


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
    gh, gw = grid_size
    a = attn[..., num_prefix_tokens:, num_prefix_tokens:]
    a = a / a.sum(dim=-1, keepdim=True)                    # renormalize over patch keys
    rows = torch.arange(gh, dtype=attn.dtype).repeat_interleave(gw)   # row index of patch k
    cols = torch.arange(gw, dtype=attn.dtype).repeat(gh)              # column index of patch k
    coords = torch.stack([rows, cols], dim=-1) * patch_size           # (N, 2) patch positions in px
    dist = torch.cdist(coords, coords)                                  # (N, N) Euclidean
    return (a * dist).sum(-1).mean(dim=(0, 2))             # sum over keys, mean over images and queries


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
    B, L = input_ids.shape
    M, d = image_features.shape[1], embed_tokens.embedding_dim
    is_img = (input_ids == image_token_id) & attention_mask.bool()
    if int(is_img.sum()) != image_features.shape[0]:
        raise ValueError(f"{int(is_img.sum())} <image> placeholders but {image_features.shape[0]} feature blocks")
    text_embeds = embed_tokens(torch.where(is_img, torch.zeros_like(input_ids), input_ids))
    rows_e, rows_m, rows_l, k = [], [], [], 0
    for b in range(B):                                      # loop over rows is fine; not over tokens
        n_real = int(attention_mask[b].sum())
        e_parts, l_parts, start = [], [], 0
        labels_b = torch.where(loss_mask[b], input_ids[b], torch.full_like(input_ids[b], ignore_index))
        for pos in torch.nonzero(is_img[b, :n_real]).flatten().tolist():
            e_parts += [text_embeds[b, start:pos], image_features[k].to(text_embeds.dtype)]
            l_parts += [labels_b[start:pos], torch.full((M,), ignore_index, dtype=torch.long)]
            start, k = pos + 1, k + 1
        e_parts.append(text_embeds[b, start:n_real])
        l_parts.append(labels_b[start:n_real])
        rows_e.append(torch.cat(e_parts))
        rows_l.append(torch.cat(l_parts))
    L_new = max(len(r) for r in rows_e)
    inputs_embeds = text_embeds.new_zeros(B, L_new, d)
    new_mask = torch.zeros(B, L_new, dtype=torch.long)
    labels = torch.full((B, L_new), ignore_index, dtype=torch.long)
    for b in range(B):                                      # right-pad to the longest row
        n = len(rows_e[b])
        inputs_embeds[b, :n], new_mask[b, :n], labels[b, :n] = rows_e[b], 1, rows_l[b]
    return inputs_embeds, new_mask, labels
