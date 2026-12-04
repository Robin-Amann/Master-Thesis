from src.config_types.benchmark import ModelConfig
from src.models.qwen_25_omni.adapter import Video, Message
import torch
from src.data.loader import load_MVBench
from transformers import DynamicCache, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from src.models.shared_logic.generation import move_inputs_to_device
from qwen_omni_utils import process_mm_info
from src.utils.utils import nested_type


def load_model() -> tuple[Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor] :
    model_config = ModelConfig(
    name="Qwen2_5_Omni",
    checkpoint="Qwen/Qwen2.5-Omni-3B",
    device="cuda",
    precision="bfloat16"
    )

    model: Qwen2_5OmniForConditionalGeneration = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_config.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    model.eval()
    model = model.to(torch.device(model_config.device))

    processor = Qwen2_5OmniProcessor.from_pretrained(model_config.checkpoint,)

    return model, processor

hf_model, hf_processor = load_model()
dataset = load_MVBench()
entry = dataset[0]


def build_messages(user_input: Message | list[Message], keep_system_message: bool = True) :
    if type(user_input) == Message :
        user_input = [user_input]

    messages: list[dict] = []

    for message in user_input :
        content = []
        if message.image_path is not None :
            content.append({"type": "image", "image": message.image_path})
        if message.audio_path is not None :
            content.append({"type": "audio", "audio": message.audio_path})
        if message.video is not None :
            content.append({"type": "video", "video": message.video.path, "fps": message.video.fps})
        if message.text is not None :
            content.append({"type": "text", "text": message.text})

        messages.append({
            "role": "user", 
            "content": content
        })

    text = hf_processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not keep_system_message :
        index = text.find("<|im_start|>user")
        text = text[index:]

    return messages, text

def prepare_inputs(
    messages: list[dict],
    input_text: str,
    use_audio_in_video: bool = False, 
    position_offset: int = 0
) :

    audios, images, videos = process_mm_info(
        messages,
        use_audio_in_video=use_audio_in_video,
    )

    inputs: dict = hf_processor(
        text=[input_text],
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=False,
        use_audio_in_video=use_audio_in_video,
    )

    position_ids, rope_deltas = hf_model.thinker.get_rope_index(
        input_ids=inputs["input_ids"],
        video_grid_thw=inputs.get("video_grid_thw", None),
        attention_mask=inputs["attention_mask"],
        second_per_grids=inputs.get("video_second_per_grid", None) 
    )
    position_ids = position_ids + position_offset
    inputs["position_ids"] = position_ids

    return inputs

def prepare_context() :
    # guild context inputs
    messages, text = build_messages(Message(video=Video(path=entry["video_path"])))
    print(text)
    context_inputs = prepare_inputs(messages, text)
    context_inputs = move_inputs_to_device(context_inputs, hf_model.device)

    # tensor([168, 168, 168])
    t, h, w = context_inputs["position_ids"][:, 0, -1].tolist()
    assert t == h == w
    offset = t + 1

    return context_inputs, offset

def prepare_guidance(offset) :
    guidance_inputs = hf_processor(text=["<|im_start|>user\nWhat happend in this video?<|im_end|>"], return_tensors="pt")
    position_ids, _ = hf_model.thinker.get_rope_index(
        input_ids=guidance_inputs["input_ids"],
        attention_mask=guidance_inputs["attention_mask"]
    )
    position_ids = position_ids + offset 
    guidance_inputs["position_ids"] = position_ids
    guidance_inputs = move_inputs_to_device(guidance_inputs, hf_model.device)

    return guidance_inputs

def prepare_query(offset) :
    messages, text = build_messages(Message(text=entry["text"]), keep_system_message=False)
    print(text)
    query_inputs = prepare_inputs(messages, text, position_offset=offset)
    query_inputs = move_inputs_to_device(query_inputs, hf_model.device)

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
query_inputs = prepare_query(offset)

# print(nested_type(context_inputs))  # dict<input_ids: tensor[[1, 5058]], attention_mask: tensor[[1, 5058]], pixel_values_videos: tensor[[20160, 1176]], video_grid_thw: tensor[[1, 3]], video_second_per_grid: tensor[[1]], position_ids: tensor[[3, 1, 5058]]>
# print(offset)                       # 169
# print(nested_type(query_inputs))    # dict<input_ids: tensor[[1, 28]], attention_mask: tensor[[1, 28]], position_ids: tensor[[3, 1, 28]]>

with torch.inference_mode():
    # if I call hf_model(...) "I get TypeError: _forward_unimplemented() got an unexpected keyword argument 'input_ids'"
    outputs = hf_model.thinker(
        **context_inputs,
        use_cache=True,
        return_dict=True,
    )

    cache1: DynamicCache = outputs.past_key_values

print("generate")
q_len = query_inputs["input_ids"].shape[-1]
cache_len = cache1.get_seq_length()
cache_position = torch.arange(cache_len, cache_len + q_len, device=query_inputs["input_ids"].device, dtype=torch.long)

generation_kwargs = query_inputs | {
    "use_cache": True,
    "past_key_values": cache1,
    "return_audio": False,
    "cache_position": cache_position,
}

with torch.inference_mode():
    generated_ids = hf_model.generate(**generation_kwargs)

answer_ids = generated_ids[:, query_inputs["input_ids"].shape[-1]:]
answer = hf_processor.batch_decode(answer_ids,skip_special_tokens=True)[0]
print("Question:", entry["text"])
print("Answer:", answer)



# print("generate 2")
# inputs = merge_inputs(context_inputs, query_inputs)
# generation_kwargs = inputs | {
#     "return_audio": False,
# }

# with torch.inference_mode():
#         generated_ids = hf_model.generate(**generation_kwargs)

# answer_ids = generated_ids[:, inputs["input_ids"].shape[-1]:]
# answer = hf_processor.batch_decode(answer_ids,skip_special_tokens=True)[0]
# print("Question:", entry["text"])
# print("Answer:", answer)