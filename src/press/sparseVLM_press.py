import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from kvpress.presses.base_press import BasePress
from kvpress.utils import get_query_states

# Number of visual tokens kept after each pruning stage in the official SparseVLM release (LLaVA-1.5, 576 tokens).
# Source: llava/model/language_model/score.py of https://github.com/Gumpest/SparseVLMs (version "1_0")
SPARSEVLM_BUDGETS = {
    192: (300, 200, 110),
    128: (303, 110, 36),
    96: (238, 48, 26),
    64: (66, 30, 17),
}


def _density_peak_assign(x: torch.Tensor, n_clusters: int) -> torch.Tensor:
    """
    Density peak clustering (DPC-KNN) used by SparseVLM to recycle pruned tokens.

    Same procedure as `cluster_and_merge` in the official repository, but only the cluster assignment is returned.

    Parameters
    ----------
    x : torch.Tensor
        Token features, shape (n_tokens, dim).
    n_clusters : int
        Number of clusters.

    Returns
    -------
    torch.Tensor
        Cluster index of each token, shape (n_tokens,). Every cluster center is assigned to its own cluster.
    """
    n_tokens, dim = x.shape
    if n_clusters >= n_tokens:
        return torch.arange(n_tokens, device=x.device)
    dist = torch.cdist(x, x) / math.sqrt(dim)
    # local density from the k nearest neighbours (k = n_clusters, as in the official code)
    dist_nearest, _ = torch.topk(dist, k=n_clusters, dim=-1, largest=False)
    density = (-(dist_nearest**2).mean(dim=-1)).exp()
    # deterministic tie breaking (the official code adds random noise)
    density = density + torch.linspace(0, 1, n_tokens, device=x.device, dtype=density.dtype) * 1e-6
    # distance to the closest token with a higher density
    denser = (density[None, :] > density[:, None]).to(dist.dtype)
    dist_to_denser = (dist * denser + dist.max() * (1 - denser)).min(dim=-1).values
    centers = torch.topk(dist_to_denser * density, k=n_clusters).indices
    assign = dist[centers].argmin(dim=0)
    assign[centers] = torch.arange(n_clusters, device=x.device)
    return assign


@dataclass
class SparseVLMPress(BasePress):
    """
    SparseVLM (https://arxiv.org/abs/2410.04417) as a KV cache eviction method.

    SparseVLM prunes visual tokens of a vision-language model in several stages (by default after layers 2, 6 and 15).
    At each stage, the visual tokens are ranked by the attention they receive from the *relevant text tokens*
    (the "raters"), the lowest ranked ones are dropped, and a part of the dropped tokens is "recycled" by clustering
    and merging them.

    In the original implementation, pruned tokens are removed from the hidden states, so they are not computed
    anymore in the following layers. Here, the hidden states are left untouched (the full prefill is computed) and
    the pruned tokens are only evicted from the KV cache of the layers. Visual tokens are never added back.

    Differences with the original implementation:

    - Eviction: tokens evicted at stage i are removed from the cache of layer `pruning_layers[i]` (or only from the
      next layers if `evict_at_pruning_layer=False`) and of all following layers. The other layers keep their
      hidden states for all the tokens, so the hidden states of the kept tokens still contain information from the
      evicted ones.
    - Scoring: at a stage, the attention of the raters is recomputed from the keys of the layer and the queries of
      the text tokens, so `output_attentions` / eager attention are not needed. If `mask_evicted_in_scoring=True`,
      tokens evicted at earlier stages are masked out in the softmax, as they do not exist anymore in the original.
    - Recycling: the original clusters the hidden states output by the layer and inserts one new token per cluster.
      Here, the pruned tokens are clustered with the (normalized) input of the attention layer, and for each cluster
      one KV entry is added to the cache of every following layer: the values are averaged and the keys are
      averaged before RoPE then rotated to the mean position of the cluster. Recycled entries are never re-scored.
    - Positions: kept keys keep their original RoPE position (like SparseVLM+ / version 2_0 of the official code).
      Generation after the prefill has to use the original sequence length for the positions of new tokens.

    The press needs to know where the visual tokens are. Either set `vision_start` / `vision_end` (the visual tokens
    are the positions in [vision_start, vision_end) of the prompt), or let the press find them from the `input_ids`
    given to the model using `image_token_id` (default: `image_token_id` / `image_token_index` of the model config).
    The text tokens after `vision_end` (question, ...) always stay in the cache, as do the tokens before
    `vision_start`. The prefill must contain the question, as its tokens guide the pruning.

    The press is written for decoders with standard 1D RoPE (Llama, Mistral, Qwen2/3 backbones, e.g. HF LLaVA-1.5)
    and a single image (several images are treated as one span from the first to the last image token).

    Based on SparseVLM (https://arxiv.org/abs/2410.04417).

    Parameters
    ----------
    pruning_layers : tuple[int, ...], default=(2, 6, 15)
        Layers at which a pruning stage is run (strictly increasing).
    num_retained : tuple[int, ...], optional
        Number of visual tokens kept after each stage (absolute numbers, as in the official code). See
        `SPARSEVLM_BUDGETS` and `SparseVLMPress.from_budget`. If None, `retain_ratios` is used.
    retain_ratios : tuple[float, ...], default=(300/576, 200/576, 110/576)
        Fraction of visual tokens kept after each stage (relative to the initial number of visual tokens). This is
        the "192 tokens" configuration of the paper, rescaled to any number of visual tokens.
    recycle : bool, default=True
        Whether to merge a part of the evicted tokens into new KV entries.
    recycle_top_ratio : float, default=0.3
        Fraction of the evicted tokens (best scores first) that are recycled.
    recycle_tokens_per_cluster : int, default=10
        Number of clusters is `n_recycled // recycle_tokens_per_cluster + 1`.
    evict_at_pruning_layer : bool, default=True
        If False, the layer that computes the scores keeps its full cache (like the original, in which the
        pruning happens on the output of that layer) and eviction starts at the next layer.
    mask_evicted_in_scoring : bool, default=True
        Mask tokens evicted at earlier stages when computing the attention used for scoring.
    vision_start : int, optional
        Index of the first visual token in the prompt.
    vision_end : int, optional
        Index after the last visual token in the prompt.
    image_token_id : int, optional
        Id of the image placeholder token, used to find the visual tokens when `vision_start`/`vision_end` are not
        set. Defaults to the one of the model config.
    """

    pruning_layers: tuple = (2, 6, 15)
    num_retained: Optional[tuple] = None
    retain_ratios: tuple = (300 / 576, 200 / 576, 110 / 576)
    recycle: bool = True
    recycle_top_ratio: float = 0.3
    recycle_tokens_per_cluster: int = 10
    evict_at_pruning_layer: bool = True
    mask_evicted_in_scoring: bool = True
    vision_start: Optional[int] = None
    vision_end: Optional[int] = None
    image_token_id: Optional[int] = None

    # Internal state, reset at each prefill
    _config_image_token_id: Optional[int] = field(default=None, init=False, repr=False)
    _input_ids: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _embeds: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _raters: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _span: Optional[tuple] = field(default=None, init=False, repr=False)
    _stages: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        self.pruning_layers = tuple(self.pruning_layers)
        assert len(self.pruning_layers) > 0, "At least one pruning layer is required"
        assert all(a < b for a, b in zip(self.pruning_layers, self.pruning_layers[1:])), "pruning_layers must increase"
        n_stages = len(self.pruning_layers)
        if self.num_retained is not None:
            assert len(self.num_retained) == n_stages, "num_retained needs one value per pruning layer"
        else:
            assert len(self.retain_ratios) == n_stages, "retain_ratios needs one value per pruning layer"
            assert all(0 < r <= 1 for r in self.retain_ratios), "retain_ratios must be in (0, 1]"
        assert 0 <= self.recycle_top_ratio <= 1
        assert self.recycle_tokens_per_cluster >= 1
        assert (self.vision_start is None) == (self.vision_end is None), "Set both vision_start and vision_end"

    @classmethod
    def from_budget(cls, budget: int, **kwargs) -> "SparseVLMPress":
        """Press with the number of kept tokens of the official release for 192, 128, 96 or 64 retained tokens."""
        return cls(num_retained=SPARSEVLM_BUDGETS[budget], **kwargs)


    def post_init_from_model(self, model: PreTrainedModel):
        config = model.config
        token_id = getattr(config, "image_token_id", None)
        if token_id is None:
            token_id = getattr(config, "image_token_index", None)
        self._config_image_token_id = token_id


    def _reset_prefill_state(self):
        self._embeds = None
        self._raters = None
        self._span = None
        self._stages = []


    def _reset_state(self):
        self._reset_prefill_state()
        self._input_ids = None


    def _capture_model_inputs(self, module: nn.Module, args: tuple, kwargs: dict):
        """Pre-hook of the whole model: keep input_ids to locate the image tokens."""
        input_ids = kwargs.get("input_ids")
        if input_ids is None and len(args) > 0 and isinstance(args[0], torch.Tensor) and not args[0].is_floating_point():
            input_ids = args[0]
        if input_ids is not None:
            self._input_ids = input_ids


    def _capture_embeddings(self, module: nn.Module, args: tuple, kwargs: dict):
        """Pre-hook of the language model: keep the input embeddings (text raters are selected from them)."""
        embeds = kwargs.get("inputs_embeds")
        if embeds is None:
            input_ids = kwargs.get("input_ids")
            if input_ids is None and len(args) > 0:
                input_ids = args[0]
            if input_ids is None:
                return
            embeds = module.embed_tokens(input_ids)
        if embeds.shape[1] <= 1:  # decoding step
            return
        self._reset_prefill_state()
        self._embeds = embeds.detach()

    @contextmanager
    def __call__(self, model: PreTrainedModel) -> Generator:
        language_model = model.model.language_model if hasattr(model.model, "language_model") else model.model
        # input_ids are seen by the outer model, or by model.model when it is called directly (as kvpress pipeline does)
        handles = [
            model.register_forward_pre_hook(self._capture_model_inputs, with_kwargs=True),
            model.model.register_forward_pre_hook(self._capture_model_inputs, with_kwargs=True),
            language_model.register_forward_pre_hook(self._capture_embeddings, with_kwargs=True),
        ]
        try:
            with super().__call__(model):
                yield
        finally:
            for handle in handles:
                handle.remove()
            self._reset_state()


    def _get_vision_span(self, seq_len: int) -> tuple:
        if self._span is not None:
            return self._span
        if self.vision_start is not None:
            start, end = int(self.vision_start), int(self.vision_end)
        else:
            token_id = self.image_token_id if self.image_token_id is not None else self._config_image_token_id
            if self._input_ids is None or token_id is None:
                raise ValueError(
                    "SparseVLMPress cannot find the visual tokens: set vision_start and vision_end, or pass input_ids "
                    "to the model and set image_token_id (or use a model config with image_token_id)."
                )
            positions = (self._input_ids[0] == token_id).nonzero().flatten()
            if positions.numel() == 0:
                raise ValueError(f"No image token (id {token_id}) found in input_ids")
            start, end = int(positions.min()), int(positions.max()) + 1
        if not (0 <= start < end < seq_len):
            raise ValueError(f"Invalid visual token span [{start}, {end}) for a sequence of {seq_len} tokens")
        self._span = (start, end)
        return self._span


    def _get_raters(self, start: int, end: int) -> torch.Tensor:
        """
        Select the text tokens that are relevant to the image (section 3.2 of the paper): softmax over the text
        tokens of the visual-text similarity of the input embeddings, averaged over the visual tokens, then
        compared to its mean. Returns a boolean mask of shape (bsz, n_text_tokens).
        """
        if self._raters is None:
            embeds = self._embeds.float()
            visual, text = embeds[:, start:end], embeds[:, end:]
            relevance = (visual @ text.transpose(1, 2)).softmax(dim=2).mean(dim=1)
            raters = relevance > relevance.mean(dim=1, keepdim=True)
            raters[~raters.any(dim=1)] = True
            self._raters = raters
        return self._raters


    def _text_to_vision_relevance(self, module, hidden_states, keys, kwargs, start, end, alive) -> torch.Tensor:
        """
        Attention received by each visual token from the raters, averaged over heads and raters. Shape (bsz, n_vis).
        """
        bsz, _, seq_len, _ = keys.shape
        cos, sin = kwargs["position_embeddings"]
        queries = get_query_states(module, hidden_states[:, end:], (cos[:, end:], sin[:, end:]))
        n_text = queries.shape[2]
        keys = repeat_kv(keys, module.config.num_attention_heads // keys.shape[1])
        logits = torch.matmul(queries.float(), keys.float().transpose(2, 3)) / math.sqrt(module.head_dim)

        positions = torch.arange(seq_len, device=keys.device)
        allowed = (positions[None, :] <= (end + torch.arange(n_text, device=keys.device))[:, None])[None, None]
        if self.mask_evicted_in_scoring:
            alive_full = torch.ones(bsz, seq_len, dtype=torch.bool, device=keys.device)
            alive_full[:, start:end] = alive
            allowed = allowed & alive_full[:, None, None, :]
        probs = logits.masked_fill(~allowed, float("-inf")).softmax(dim=-1)

        attn = probs[..., start:end].mean(dim=1)  # (bsz, n_text, n_vis)
        raters = self._get_raters(start, end).to(attn.dtype)
        return (attn * raters[:, :, None]).sum(dim=1) / raters.sum(dim=1, keepdim=True)


    def _n_retained(self, stage: int, n_vis: int) -> int:
        if self.num_retained is not None:
            return int(self.num_retained[stage])
        return int(round(self.retain_ratios[stage] * n_vis))

    @torch.no_grad()
    def _run_pruning_stage(self, stage, module, hidden_states, keys, kwargs, start, end):
        bsz = keys.shape[0]
        n_vis = end - start
        if self._stages:
            alive = self._stages[-1]["alive"]
        else:
            alive = torch.ones(bsz, n_vis, dtype=torch.bool, device=keys.device)

        relevance = self._text_to_vision_relevance(module, hidden_states, keys, kwargs, start, end, alive)

        n_alive = int(alive[0].sum())
        n_keep = self._n_retained(stage, n_vis)
        n_keep = min(max(n_keep, 1), n_alive - 1) if n_alive > 1 else n_alive  # as in the original: prune at least one
        kept = relevance.masked_fill(~alive, float("-inf")).topk(n_keep, dim=-1).indices
        new_alive = torch.zeros_like(alive).scatter_(1, kept, True)

        info = {"alive": new_alive, "merge_src": None, "merge_assign": None, "n_clusters": 0}
        if self.recycle and n_alive > n_keep:
            self._plan_recycling(info, alive & ~new_alive, relevance, hidden_states, start)
        self._stages.append(info)


    def _plan_recycling(self, info, pruned, relevance, hidden_states, start):
        """Select the best scored pruned tokens and cluster them (done once, at the pruning layer)."""
        sources, assignments = [], []
        for b in range(pruned.shape[0]):
            idx = pruned[b].nonzero().flatten()
            n_merge = min(int(idx.numel() * self.recycle_top_ratio) + 1, idx.numel())
            selected = idx[relevance[b, idx].topk(n_merge).indices]
            n_clusters = min(n_merge // self.recycle_tokens_per_cluster + 1, n_merge)
            features = hidden_states[b, start + selected].float()
            sources.append(start + selected)
            assignments.append(_density_peak_assign(features, n_clusters))
        info["merge_src"] = torch.stack(sources)
        info["merge_assign"] = torch.stack(assignments)
        info["n_clusters"] = n_clusters


    def _active_stage(self, layer_idx: int) -> Optional[int]:
        """Last finished stage that evicts tokens from the cache of this layer."""
        active = None
        for i, layer in enumerate(self.pruning_layers[: len(self._stages)]):
            if layer < layer_idx or (self.evict_at_pruning_layer and layer == layer_idx):
                active = i
        return active

    @staticmethod
    def _merge_entries(keys, values, info, kwargs):
        """Average the keys/values of every recycled cluster of this layer. Returns (bsz, h_kv, n_clusters, d)."""
        bsz, h_kv, seq_len, d = keys.shape
        cos, sin = (t.float() for t in kwargs["position_embeddings"])
        src = info["merge_src"]  # (bsz, M)
        n_clusters = info["n_clusters"]

        gather_idx = src[:, None, :, None].expand(bsz, h_kv, src.shape[1], d)
        k_src, v_src = keys.gather(2, gather_idx).float(), values.gather(2, gather_idx).float()

        # undo RoPE of the keys, average, and rotate to the mean position of the cluster
        pos_idx = src[:, :, None].expand(-1, -1, cos.shape[-1])
        k_src = k_src * cos.gather(1, pos_idx)[:, None] - rotate_half(k_src) * sin.gather(1, pos_idx)[:, None]

        weights = F.one_hot(info["merge_assign"], n_clusters).transpose(1, 2).float()  # (bsz, C, M)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1)
        k_mean = torch.einsum("bcm,bhmd->bhcd", weights, k_src)
        v_mean = torch.einsum("bcm,bhmd->bhcd", weights, v_src)

        mean_pos = (weights * src[:, None, :].float()).sum(dim=-1).round().long().clamp(0, seq_len - 1)
        pos_idx = mean_pos[:, :, None].expand(-1, -1, cos.shape[-1])
        k_mean = k_mean * cos.gather(1, pos_idx)[:, None] + rotate_half(k_mean) * sin.gather(1, pos_idx)[:, None]
        return k_mean.to(keys.dtype), v_mean.to(values.dtype)


    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if self._embeds is None:
            raise RuntimeError("SparseVLMPress must be used as a context manager around the forward pass of the model")

        layer_idx = int(module.layer_idx)
        bsz, h_kv, seq_len, d = keys.shape
        start, end = self._get_vision_span(seq_len)

        if layer_idx in self.pruning_layers:
            stage = self.pruning_layers.index(layer_idx)
            if stage != len(self._stages):
                raise RuntimeError(f"Pruning stage {stage} reached before the previous stages were computed")
            self._run_pruning_stage(stage, module, hidden_states, keys, kwargs, start, end)

        active = self._active_stage(layer_idx)
        if active is None:
            return keys, values

        # Evict: keep prompt prefix, text tokens and the visual tokens that are still alive (original order)
        keep = torch.ones(bsz, seq_len, dtype=torch.bool, device=keys.device)
        keep[:, start:end] = self._stages[active]["alive"]
        n_kept = int(keep[0].sum())
        kept_idx = torch.argsort((~keep).int(), dim=1, stable=True)[:, :n_kept]
        gather_idx = kept_idx[:, None, :, None].expand(bsz, h_kv, n_kept, d)
        new_keys, new_values = [keys.gather(2, gather_idx)], [values.gather(2, gather_idx)]

        # Recycle: one merged KV entry per cluster of every stage done so far
        if self.recycle:
            for info in self._stages[: active + 1]:
                if info["merge_src"] is not None:
                    merged_keys, merged_values = self._merge_entries(keys, values, info, kwargs)
                    new_keys.append(merged_keys)
                    new_values.append(merged_values)

        return torch.cat(new_keys, dim=2).contiguous(), torch.cat(new_values, dim=2).contiguous()