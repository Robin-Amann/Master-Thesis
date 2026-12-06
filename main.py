# import torch

# if torch.cuda.is_available():
#     print(torch.cuda.get_device_name(0))
#     print("CUDA test successful")
# else:
#     print("CUDA is unavailable")


from src.utils.utils import nested_type
from src.config_types.benchmark import ModelConfig
from src.models.qwen_25_omni.adapter import QwenOmniAdapter, Video, Message
import torch
from src.data.loader import load_MVBench
from src.press.guidance_press import GuidancePress
import kvpress


from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAttention
# from transformers.generation.utils import GenerationMixin
# GenerationMixin._sample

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
dataset = load_MVBench()
entry = dataset[0]

press = GuidancePress(
    compression_ratio=0.0002,
    prompt_type="guidance",
    prompt_len=0,
    layer_cutoff=8,
)

guidance_prompt = "<|im_start|>user\nDescribe what happend in this video.<|im_end|>"

print("Prefill:")
messages, text, context_inputs = model.build_inputs(Message(video=Video(path=entry["video_path"], fps=1.0)))
print("Context:", text)
print(nested_type(context_inputs))
# prefill_output = model.prefill(inputs=context_inputs)

messages, text, guidance_inputs = model.build_inputs(Message(text=guidance_prompt), keep_system_message=False)
print("Guidance:", text)
print(nested_type(guidance_inputs))

initial_inputs = context_inputs.copy()
initial_inputs["input_ids"] = torch.cat([context_inputs["input_ids"], guidance_inputs["input_ids"]], dim=1)
initial_inputs["attention_mask"] = torch.cat([context_inputs["attention_mask"], guidance_inputs["attention_mask"]], dim=1)

press.prompt_type = "guidance"
press.prompt_len = guidance_inputs["input_ids"].shape[1]
prefill_output = model.prefill(inputs=initial_inputs, press=press)

print("Generate:")
messages, text, query_inputs = model.build_inputs(Message(text=entry["text"]), keep_system_message=False)
print("Question:", text)

# full_inputs = {
#     "input_ids": torch.cat([context_inputs["input_ids"], query_inputs["input_ids"]], dim=1),
#     "attention_mask": torch.cat([context_inputs["attention_mask"], query_inputs["attention_mask"]], dim=1),
# }
press.prompt_type = "query"
press.prompt_len = query_inputs["input_ids"].shape[1]

generation_outputs, answer = model.generate(
    inputs=query_inputs, 
    cache_inputs=context_inputs,
    cache=prefill_output.past_key_values, 
    press=press,
    model_kwargs={"max_new_tokens": 128, "do_sample": False}
)
print("Answer:", answer)