
from dataclasses import dataclass
from typing import Literal
import torch
from torch import nn
from kvpress.presses.base_press import BasePress
from kvpress.utils import compute_n_kept
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import apply_multimodal_rotary_pos_emb
from transformers import DynamicCache
from kvpress.utils import extract_keys_and_values
from transformers import Qwen2_5OmniThinkerForConditionalGeneration
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import repeat_kv
from contextlib import contextmanager
from torch.utils.hooks import RemovableHandle


@dataclass
class GuidancePress(BasePress):

    compression_ratio: float = 0.5
    prompt_type: Literal["guidance", "query"] = "guidance"
    prompt_len: int = 0
    layer_cutoff: int = 8

    def __post_init__(self):
        assert 0 <= self.compression_ratio < 1
        assert self.prompt_len >= 0
        assert self.layer_cutoff >= 0
        assert self.prompt_type in ("guidance", "query")


    @contextmanager
    def __call__(self, model: Qwen2_5OmniThinkerForConditionalGeneration, cache: DynamicCache = None, q_len: int = 0):
        if cache is None or q_len == 0 :
            with super().__call__(model) :
                yield
            return
        
        with super().__call__(model) :
            def causal_mask(kv_len: int, q: int, device: torch.device) -> torch.Tensor :
                mask = torch.tril(torch.ones(q, kv_len + q, dtype=torch.bool, device=device), diagonal=kv_len)
                mask = mask.unsqueeze(0).unsqueeze(0)
                return mask

            def make_pre_hook(mask):
                def hook(module, args, kwargs):
                    if kwargs["attention_mask"] is None :
                        return args, kwargs
                    kwargs["attention_mask"] = mask
                    return args, kwargs
                return hook

            masks: dict[int, torch.Tensor] = {}
            hooks: list[RemovableHandle] = []
            try :
                for layer_idx, layer in enumerate(model.model.layers):
                    layer_len = cache.get_seq_length(layer_idx)
                    if layer_len not in masks :
                        masks[layer_len] = causal_mask(layer_len, q_len, model.model.device) 
                    hooks.append(layer.self_attn.register_forward_pre_hook(make_pre_hook(masks[layer_len]), with_kwargs=True))
                yield
            finally :
                for forward_pre_hook in hooks:
                    forward_pre_hook.remove()


    def _reconstruct_queries(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,    # [B, P, d]
        position_embeddings: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        # See Qwen2_5OmniAttention.forward
        bsz, q_len, _ = hidden_states.size()
        query_states: torch.Tensor = module.q_proj(hidden_states)
        query_states = query_states.view(bsz, q_len, -1, module.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        mrope_section = module.config.rope_parameters["mrope_section"] # module.rope_parameters["mrope_section"]
        query_states, _ = apply_multimodal_rotary_pos_emb(query_states, query_states, cos, sin, mrope_section)
        return query_states


    def _get_attention_scores(
        self,
        module: nn.Module,
        queries: torch.Tensor,      # [B, H, P, d_head]
        keys: torch.Tensor,         # [B, kv_heads, C, d_head]
    ) -> torch.Tensor:
        batch_size, num_heads, seq_len, d_head = queries.shape
        _, num_kv_heads, context_len, _ = keys.shape

        # see eager_attention_forward
        # scaling default keys.shape[3] ** -0.5
        key_states = repeat_kv(keys, module.num_key_value_groups)
        attn_weights = torch.matmul(queries, key_states.transpose(2, 3)) * module.scaling
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(queries.dtype)
        # attn_weights = nn.functional.dropout(attn_weights, p=0.0, training=module.training)
        scores = attn_weights.reshape(batch_size, num_kv_heads, num_heads // num_kv_heads, seq_len, context_len).sum(dim=(2, 3))  

        return scores # [B, kv_heads, C]


    def _select_tokens(
        self,
        keys: torch.Tensor,         # [B, kv_heads, C, d_head]
        values: torch.Tensor,       # [B, kv_heads, C, d_head]
        scores: torch.Tensor,       # [B, kv_heads, C]
    ) -> tuple[torch.Tensor, torch.Tensor]:                        
        _, _, C, D = keys.shape

        if self.compression_ratio == 0:
            return keys, values

        n_kept = compute_n_kept(C, self.compression_ratio)

        if n_kept >= C:
            return keys, values

        indices = scores.topk(n_kept, dim=-1).indices           # [B, kv_heads, C']         C' = C * compression_ratio
        indices = indices.sort(dim=-1).values                   # [B, kv_heads, C']
        # save indices to export as a graph
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, D)   # [B, kv_heads, C', d_head]

        keys = keys.gather(dim=2, index=indices).contiguous()
        values = values.gather(dim=2, index=indices).contiguous()
        return keys, values


    def compress(
        self,
        module: nn.Module,              # Qwen2_5OmniAttention [Q, K, V, O projection + rotary_emb]
        hidden_states: torch.Tensor,    # [B, N', d]        N' only new positions
        keys: torch.Tensor,             # [B, kv_heads, N, d_head]
        values: torch.Tensor,           # [B, kv_heads, N, d_head]
        attentions: torch.Tensor,       # None
        kwargs: dict,                   
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.prompt_type in ["guidance", "query"]

        layer_idx: int = module.layer_idx
        q_len: int = self.prompt_len if self.prompt_type == "guidance" else hidden_states.shape[1]
        context_len = keys.shape[2] - q_len

        if context_len <= 0:
            raise ValueError("Compression requires a non-empty cached context.")

        context_keys = keys[:, :, :context_len, :]       # [B, kv_heads, C', d_head]
        context_values = values[:, :, :context_len, :]   # [B, kv_heads, C', d_head]
        query_keys = keys[:, :, context_len:, :]         # [B, kv_heads, P, d_head]
        query_values = values[:, :, context_len:, :]     # [B, kv_heads, P, d_head]

        if self.prompt_type == "guidance" :
            if layer_idx >= self.layer_cutoff:
                return context_keys, context_values
            prompt_hidden_states = hidden_states[:, context_len:, :] 
            prompt_positions = tuple( x[:, :, context_len:, :] for x in kwargs["position_embeddings"] )
        else :
            if layer_idx < self.layer_cutoff:
                return keys, values
            prompt_hidden_states = hidden_states
            prompt_positions = kwargs["position_embeddings"]

        prompt_queries = self._reconstruct_queries(module, prompt_hidden_states, prompt_positions)   # [B, H, P, d_head]
        scores = self._get_attention_scores(module, prompt_queries, context_keys)                               # [B, kv_heads, C]
        compressed_keys, compressed_values = self._select_tokens(context_keys, context_values, scores)

        if self.prompt_type == "guidance":
            return compressed_keys, compressed_values        
        else :
            return torch.cat([compressed_keys, query_keys], dim=2), torch.cat([compressed_values, query_values], dim=2)


    def forward_hook(
        self,
        module: nn.Module,      # Qwen2_5OmniAttention
        input,                  # empty
        kwargs: dict,           
        output,                 # tuple<hidden states output, attentions>
    ):
        hidden_states: torch.Tensor = kwargs["hidden_states"]   # [B, N, d]     d = H * d_head
        cache: DynamicCache = kwargs["past_key_values"]
        idx: int = module.layer_idx
        cache_layer = cache.layers[idx]
        q_len = hidden_states.shape[1]

        if cache is None:
            raise ValueError("GuidancePress requires a mutable KV cache.")

        if q_len <= 1 :
            return output

        keys, values = extract_keys_and_values(cache, idx)

        if (keys is None or values is None) and self.prompt_type == "query" : 
            raise ValueError("KV cache is empty. Need to prefill with guidance prompt before query")

        keys, values = self.compress(module, hidden_states, keys, values, output[1], kwargs)

        # TODO: change if i use a quantized cache. see base press
        cache_layer.keys = keys
        cache_layer.values = values

        return output


        # kwargs
        # - hidden_states       [B, N', d]
        # - attention_mask      None
        # - position_ids        None
        # - past_key_values     DynamicCache
        # - output_attentions   bool
        # - use_cache           bool
        # - cache_position      [N]
        # - position_embeddings <tensor[[3, B, N', d_head]], tensor[[3, B, N', d_head]]>   <sin, cos>
