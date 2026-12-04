# import torch

# if torch.cuda.is_available():
#     print(torch.cuda.get_device_name(0))
#     print("CUDA test successful")
# else:
#     print("CUDA is unavailable")


from src.utils.logger import logger
from src.utils.utils import nested_type
from src.config_types.benchmark import ModelConfig
from src.models.qwen_25_omni.adapter import QwenOmniAdapter, Video, Message
import torch
from src.models.shared_logic.qkv_extraction import calculate_attention_scores
from pathlib import Path
from src.visualization.attention import plot_attention_grid, plot_single_head
from src.data.loader import load_MVBench
from transformers import DynamicCache, Qwen2_5OmniForConditionalGeneration
from src.press.guidance_press import GuidancePress
from src.models.shared_logic.generation import move_inputs_to_device
import kvpress


def load_model() :
    model_config = ModelConfig(
    name="Qwen2_5_Omni",
    checkpoint="Qwen/Qwen2.5-Omni-3B",
    device="cuda",
    precision="float16"
    )

    model = QwenOmniAdapter(
        model_config, 
        # model_kwargs={ "attn_implementation": "eager" },
        processor_kwargs={
        # "min_pixels": 128*28*28, 
        # "max_pixels": 512 * 28 * 28
        }
    )

    return model

 
model = load_model()
hf_model: Qwen2_5OmniForConditionalGeneration = model.hf_model
dataset = load_MVBench()
entry = dataset[0]
# text = model.ask_question(entry, Path("./data/MVBench/0"))
# print(text)

# press = GuidancePress(
#     compression_ratio=0,
#     prompt_type="guidance",
#     prompt_len=0,
#     layer_cutoff=8,
# )

def prepare_context() :
    # guild context inputs
    messages, text = model.build_messages(Message(video=Video(path=entry["video_path"])))
    print(text)
    context_inputs = model.prepare_inputs(messages, text)
    context_inputs = move_inputs_to_device(context_inputs, model.device)

    # tensor([168, 168, 168])
    t, h, w = context_inputs["position_ids"][:, 0, -1].tolist()
    assert t == h == w
    offset = t + 1

    return context_inputs, offset

def prepare_guidance(offset) :
    guidance_inputs = model.hf_processor(text=["<|im_start|>user\nWhat happend in this video?<|im_end|>"], return_tensors="pt")
    position_ids, _ = model.hf_model.thinker.get_rope_index(
        input_ids=guidance_inputs["input_ids"],
        attention_mask=guidance_inputs["attention_mask"]
    )
    position_ids = position_ids + offset 
    guidance_inputs["position_ids"] = position_ids
    guidance_inputs = move_inputs_to_device(guidance_inputs, model.device)

    return guidance_inputs

def prepare_query(offset) :
    messages, text = model.build_messages(Message(text=entry["text"]), keep_system_message=False)
    print(text)
    query_inputs = model.prepare_inputs(messages, text, position_offset=offset)
    query_inputs = move_inputs_to_device(query_inputs, model.device)

    return query_inputs

def merge_inputs(context, prompt) :
    return {
        "input_ids": torch.cat([context["input_ids"], prompt["input_ids"]], dim=-1),
        "attention_mask": torch.cat([context["attention_mask"], prompt["attention_mask"]], dim=-1),
        "pixel_values_videos": context["pixel_values_videos"],
        "video_grid_thw": context["video_grid_thw"],
        "video_second_per_grid": context["video_second_per_grid"],
        "position_ids": torch.cat([context["position_ids"], prompt["position_ids"]], dim=-1),
    }


context_inputs, offset = prepare_context()
# guidance_inputs = prepare_guidance(offset) 
query_inputs = prepare_query(offset)

# print(nested_type(context_inputs))  # dict<str: tensor[[1, 5058]], str: tensor[[1, 5058]], str: tensor[[20160, 1176]], str: tensor[[1, 3]], str: tensor[[1]], str: tensor[[3, 1, 5058]]>
# print(offset)                       # 169
# print(nested_type(guidance_inputs)) # dict<str: tensor[[1, 11]], str: tensor[[1, 11]], str: tensor[[3, 1, 11]]>
# print(nested_type(query_inputs))    # dict<str: tensor[[1, 28]], str: tensor[[1, 28]], str: tensor[[3, 1, 28]]>

# initial_input = merge_inputs(context_inputs, guidance_inputs)

# print("prefill")
# press.prompt_type = "guidance"
# press.prompt_len = guidance_inputs["input_ids"].shape[-1]

with torch.inference_mode():
    # with press(hf_model.thinker):
    # if I call hf_model(...) "I get TypeError: _forward_unimplemented() got an unexpected keyword argument 'input_ids'"
    outputs = hf_model.thinker(
        **context_inputs, # **initial_input,
        use_cache=True,
        return_dict=True,
    )

    cache1: DynamicCache = outputs.past_key_values

print("generate")
q_len = query_inputs["input_ids"].shape[-1]
# press.prompt_type = "query"
# press.prompt_len = q_len
cache_len = cache1.get_seq_length()
cache_position = torch.arange(cache_len, cache_len + q_len, device=query_inputs["input_ids"].device, dtype=torch.long)
# attention_mask = torch.cat(
#     [
#         context_inputs["attention_mask"],
#         query_inputs["attention_mask"],
#     ],
#     dim=-1,
# )

generation_kwargs = query_inputs | {
    # "attention_mask": attention_mask,
    "use_cache": True,
    "past_key_values": cache1,
    "return_audio": False,
    "cache_position": cache_position,
}
with torch.inference_mode():
    # with press(hf_model.thinker):
    generated_ids = hf_model.generate(**generation_kwargs)

answer_ids = generated_ids[:, query_inputs["input_ids"].shape[-1]:]
answer = model.hf_processor.batch_decode(answer_ids,skip_special_tokens=True)[0]
print("Question:", entry["text"])
print("Answer:", answer)


# print("generate 2")
# inputs = merge_inputs(context_inputs, query_inputs)
# generation_kwargs = inputs | {
#     "return_audio": False,
# }

# with torch.inference_mode():
#     with press(hf_model.thinker):
#         generated_ids = hf_model.generate(**generation_kwargs)

# answer_ids = generated_ids[:, inputs["input_ids"].shape[-1]:]
# answer = model.hf_processor.batch_decode(answer_ids,skip_special_tokens=True)[0]
# print("Question:", entry["text"])
# print("Answer:", answer)
