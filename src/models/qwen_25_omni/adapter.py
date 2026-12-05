from typing import Any
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass

import torch

from transformers import DynamicCache, Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerCausalLMOutputWithPast
from qwen_omni_utils import process_mm_info

from src.models.model_adapter import ModelAdapter
from src.config_types.model import ModelConfig
from src.models.shared_logic.generation import GenerationState, get_eos_token_ids, move_inputs_to_device
from src.utils.logger import logger
import src.models.shared_logic.qkv_extraction as qk_extraction 
from src.utils.utils import join_attentions
from types import MethodType
from src.press.guidance_press import GuidancePress
from src.utils.utils import nested_type

@dataclass
class Video:
    path: str
    fps: float = 1.0
    use_audio: bool = False

@dataclass
class Message:
    audio_path: str = None
    image_path : str = None
    video: Video = None
    text: str = None


class QwenOmniAdapter(ModelAdapter):

    def __init__(self, config: ModelConfig, model_kwargs: dict = None, processor_kwargs: dict = None):
        super().__init__(config)

        model: Qwen2_5OmniForConditionalGeneration = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            config.checkpoint,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            **(model_kwargs or {})
        )
        model.disable_talker()
        # model.thinker.model.forward = MethodType(thinker_forward, model.thinker.model)
        model.eval()
        model = model.to(torch.device(config.device))

        processor_kwargs = processor_kwargs or {}
        processor = Qwen2_5OmniProcessor.from_pretrained(
            config.checkpoint,
            **processor_kwargs
        )

        # if you use full model instead of only thinker use return_audio=False for generate(...)
        self.hf_model = model
        self.thinker = model.thinker
        self.processor = processor

    def build_messages(self, user_input: Message | list[Message], keep_system_message: bool = True) :
        if type(user_input) == Message :
            user_input = [user_input]

        messages: list[dict] = []

        use_audio_in_video = False
        contains_media = False
        for message in user_input :
            content = []
            if message.image_path is not None :
                content.append({"type": "image", "image": message.image_path})
                contains_media = True
            if message.audio_path is not None :
                content.append({"type": "audio", "audio": message.audio_path})
                contains_media = True
            if message.video is not None :
                content.append({"type": "video", "video": message.video.path, "fps": message.video.fps})
                use_audio_in_video = message.video.use_audio
                contains_media = True
            if message.text is not None :
                content.append({"type": "text", "text": message.text})

            messages.append({
                "role": "user", 
                "content": content
            })

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        if not keep_system_message :
            index = text.find("<|im_start|>user")
            text = text[index:]

        return messages, text, contains_media, use_audio_in_video


    def prepare_inputs(
        self, 
        messages: list[dict],
        input_text: str,
        contains_media: bool = True,
        use_audio_in_video: bool = False,
    ) :

        audios, images, videos = None, None, None
        if contains_media :
            audios, images, videos = process_mm_info(
                messages,
                use_audio_in_video=use_audio_in_video,
            )

        inputs: dict = self.processor(
            text=[input_text],
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=False, # TODO: True?
            use_audio_in_video=use_audio_in_video,
        )

        # position_ids, rope_deltas = self.hf_model.thinker.get_rope_index(
        #     input_ids=inputs["input_ids"],
        #     video_grid_thw=inputs.get("video_grid_thw", None),
        #     attention_mask=inputs["attention_mask"],
        #     second_per_grids=inputs.get("video_second_per_grid", None) 
        # )
        # position_ids = position_ids + position_offset
        # inputs["position_ids"] = position_ids

        return move_inputs_to_device(inputs, self.device)


    def build_inputs(self, user_input: Message | list[Message], keep_system_message: bool = True) :
        messages, text, contains_media, use_audio_in_video = self.build_messages(user_input, keep_system_message=keep_system_message)
        inputs = self.prepare_inputs(messages, text, contains_media=contains_media, use_audio_in_video=use_audio_in_video)
        return messages, text, inputs


    @property
    def device(self):
        return self.thinker.device


    @torch.inference_mode()
    def prefill(
        self,
        inputs: dict[str, Any],
        cache_inputs: dict[str, Any] = None,
        cache: DynamicCache = None,
        press: GuidancePress = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> Qwen2_5OmniThinkerCausalLMOutputWithPast :
        """
        the assumption is that the cache is not compressed. this function probably won't work with a 
        compressed cache.
        """
        assert (cache is None and cache_inputs is None) or (cache is not None and cache_inputs is not None)

        model_kwargs = dict(model_kwargs or {})
        kwargs = inputs | {"use_cache": True} | model_kwargs

        if cache is not None :
            kwargs["attention_mask"] = torch.cat([cache_inputs["attention_mask"], inputs["attention_mask"]], dim=1)
            kwargs["past_key_values"] = cache
            # cache_len = cache_inputs["input_ids"].shape[1]
            # input_len = inputs["input_ids"].shape[1]
            # kwargs["cache_position"] = torch.arange(cache_len, cache_len + input_len, device=self.device)

        if press is None :
            outputs: Qwen2_5OmniThinkerCausalLMOutputWithPast = self.thinker(**kwargs)
        else :
            with press(self.thinker):
                outputs: Qwen2_5OmniThinkerCausalLMOutputWithPast = self.thinker(**kwargs)

        return outputs



        # def causal_mask(kv_len, q, dtype, device):
        #     # all q new tokens see every cached token, and are causal among themselves
        #     m_attentions = torch.zeros(q, kv_len, dtype=dtype, device=device) # shouldn't they be 1?
        #     new_attentions = torch.full((q, q), torch.finfo(dtype).min, dtype=dtype, device=device).triu(1)
        #     print("m", m_attentions)
        #     print("new", new_attentions)
        #     m_attentions[:, -q:] = new_attentions
        #     # e.g.
        #     # [[[[0, 0, 0,  -inf, -inf],
        #     #    [0, 0, 0,     0, -inf],
        #     #    [0, 0, 0,     0,    0]]]]
        #     return m_attentions[None, None] # add 2 new dimensions for batch and head

        # dtype = inputs["attention_mask"].dtype
        # masks = {
        #     i: causal_mask((L_comp if i < press.layer_cutoff else L_full) + q, q, dtype, self.device) 
        #     for i, _ in enumerate(self.thinker.model.layers)
        # }

        # def make_pre_hook(i):
        #     def hook(module, args, kwargs):
        #         kwargs["attention_mask"] = masks[i]
        #         return args, kwargs
        #     return hook

        # handles = [
        #     layer.register_forward_pre_hook(make_pre_hook(i), with_kwargs=True) 
        #     for i, layer in enumerate(self.thinker.model.layers)
        # ]



    @torch.inference_mode()
    def generate(
        self,
        inputs: dict[str, torch.Tensor],
        cache_inputs: dict[str, torch.Tensor] = None,
        cache: DynamicCache = None,
        press: GuidancePress = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> tuple[GenerateDecoderOnlyOutput, str]:
        assert (cache is None and cache_inputs is None) or (cache is not None and cache_inputs is not None)

        model_kwargs = dict(model_kwargs or {})
        _, q = inputs["input_ids"].shape

        kwargs = inputs | {
            "use_cache": True,
            "return_dict_in_generate": True,
        } | model_kwargs

        if cache is not None :
            kwargs["past_key_values"] = cache

            # kwargs["input_ids"] = torch.cat([cache_inputs["input_ids"], inputs["input_ids"]], dim=1)
            kwargs["attention_mask"] = torch.cat([cache_inputs["attention_mask"], inputs["attention_mask"]], dim=1)

            L_full = cache_inputs["input_ids"].shape[1]
            # L_comp = cache.get_seq_length()

            kwargs["cache_position"] = torch.arange(L_full, L_full + q, device=self.device)
            # kwargs["position_ids"] = ... # see thinker.forward

            # register hooks because for a compressed cache, the attention mask is not correct. 
            # the model will use L_comp instead of L_full for the cached tokens. 
            # so we need to override the attention mask for each layer.

        if press is None :
            outputs: GenerateDecoderOnlyOutput = self.thinker.generate(**kwargs)
        else :
            with press(self.thinker):
                outputs: GenerateDecoderOnlyOutput = self.thinker.generate(**kwargs)

        # Qwen returns all tokens so remove input tokens        
        generated_ids: torch.Tensor = outputs.sequences[:, q:]  # new generated ids
        text: str = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            # clean_up_tokenization_spaces=False,
        )

        return outputs, text


    # def ask_question(self, entry: dict, attn_save_dir:Path = None, return_attentions = False) :
    #     if return_attentions :
    #         print("attn_implementation must be eager")

    #     if attn_save_dir is not None :
    #         attn_save_dir = attn_save_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    #         captured, handles = qk_extraction.register_hooks(self.thinker.model.layers)

    #     inputs = self.prepare_inputs(entry, use_audio_in_video=False)
    #     input_length = inputs["input_ids"].shape[1]
    #     # generated_ids, text, state = model.generate(inputs)
    #     inputs = move_inputs_to_device(inputs, self.device) 
    #     kwargs = inputs | { 
    #         "return_audio": False, 
    #         "output_attentions": True, 
    #         "return_dict_in_generate": True,
    #         "use_cache": True,
    #     }

    #     with torch.no_grad():
    #         outputs = self.thinker.generate(**kwargs)

    #     if attn_save_dir is not None :
    #         # Remove hooks
    #         for handle in handles:
    #             handle.remove()

    #         qk_extraction.save_queries_and_keys(captured, outputs.past_key_values, attn_save_dir / "qk")

    #         video_indices = torch.where(inputs["input_ids"][0] == 151656)[0]  # video_token_id
    #         first, last = video_indices[0].item(), video_indices[-1].item() 
    #         qk_extraction.calculate_attention_scores(
    #             attn_save_dir,
    #             self.thinker.model.layers,
    #             self.thinker.config.text_config.rope_parameters["mrope_section"],
    #             media_boundaries=[first, last]
    #         )

    #     generated_ids: torch.Tensor = outputs.sequences[:, input_length:]  # new generated ids
    #     text: str = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        
    #     if return_attentions :
    #         return text, join_attentions(outputs.attentions)

    #     return text




    # def set_sliding_windows(self, first_n: int = 8, window_size: int = 720 * 4) :
    #     text_cfg = self.hf_model.config.thinker_config.text_config
    #     text_cfg.use_sliding_window = True
    #     text_cfg.sliding_window = window_size
    #     text_cfg.max_window_layers = first_n

    #     text_cfg.layer_types = [
    #         "sliding_attention" if i < first_n else "full_attention"
    #         for i in range(text_cfg.num_hidden_layers)
    #     ]
