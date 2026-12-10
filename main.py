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
from src.evaluation.results_writer import ResultsWriter
import json

from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAttention
# from transformers.generation.utils import GenerationMixin
# GenerationMixin._sample
import gc
import torch
import logging
import time

# logging.getLogger("kvpress").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)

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

def ask_question(model: QwenOmniAdapter, entry: dict) :
    _, _, context_inputs = model.build_inputs(Message(video=Video(path=entry["video_path"], fps=1.0)))
    print(entry["video"], context_inputs["input_ids"].shape)


    prefill_output = model.prefill(inputs=context_inputs)

    _, _, query_inputs = model.build_inputs(Message(text=entry["text"]), keep_system_message=False)

    generation_outputs, answer = model.generate(
        inputs=query_inputs, 
        cache_inputs=context_inputs,
        cache=prefill_output.past_key_values, 
        model_kwargs={"max_new_tokens": 128, "do_sample": False}
    )

    del prefill_output
    return answer

def ask_question_press(model: QwenOmniAdapter, entry: dict, guidance_prompt: str, press: GuidancePress) :
    _, _, context_inputs = model.build_inputs(Message(video=Video(path=entry["video_path"], fps=1.0)))
    print(entry["video"], context_inputs["input_ids"].shape)

    _, _, guidance_inputs = model.build_inputs(Message(text=guidance_prompt), keep_system_message=False)

    initial_inputs = context_inputs.copy()
    initial_inputs["input_ids"] = torch.cat([context_inputs["input_ids"], guidance_inputs["input_ids"]], dim=1)
    initial_inputs["attention_mask"] = torch.cat([context_inputs["attention_mask"], guidance_inputs["attention_mask"]], dim=1)

    press.prompt_type = "guidance"
    press.prompt_len = guidance_inputs["input_ids"].shape[1]
    prefill_output = model.prefill(inputs=initial_inputs, press=press)

    _, _, query_inputs = model.build_inputs(Message(text=entry["text"]), keep_system_message=False)

    press.prompt_type = "query"
    press.prompt_len = query_inputs["input_ids"].shape[1]

    generation_outputs, answer = model.generate(
        inputs=query_inputs, 
        cache_inputs=context_inputs,
        cache=prefill_output.past_key_values, 
        press=press,
        model_kwargs={"max_new_tokens": 128, "do_sample": False}
    )

    del prefill_output
    return answer



# model = load_model()
# # dataset = load_MVBench()
# # entry = dataset[0]
# with open("./data/MVBench/action_count.json", "r", encoding="utf-8") as f :
#     dataset = json.load(f)

# guidance_prompt = "<|im_start|>user\nDescribe what happend in this video.<|im_end|>"
# # print(entry.keys())

# for ratio in [0.95] :
#     results_writer = ResultsWriter(f"./data/MVBench/results/action_count_ratio_{str(ratio).replace(".", "_")}.json", True)
#     # make json file
#     press = GuidancePress(
#         compression_ratio=ratio,
#         prompt_type="guidance",
#         prompt_len=0,
#         layer_cutoff=8,
#     )

#     for entry in dataset :

#         if entry["video_len"] > 25 :
#             continue

#         answer = ask_question_press(model, entry, guidance_prompt, press)

#         # entry.pop("text")
#         results_writer.write(entry | {"generated_answer": answer})

#         gc.collect()


# results_writer = ResultsWriter("./data/MVBench/results/action_count.json", True)
# for entry in dataset :

#     if entry["video_len"] > 25 :
#         continue

#     answer = ask_question(model, entry)
#     # answer = ask_question_press(model, entry, guidance_prompt, press)

#     # entry.pop("text")
#     results_writer.write(entry | {"generated_answer": answer})

#     gc.collect()



# press = GuidancePress(
#     compression_ratio=0.1,
#     prompt_type="guidance",
#     prompt_len=0,
#     layer_cutoff=8,
# )
# entry = dataset[4]
# print(entry)
# answer = ask_question(model, entry, guidance_prompt, press)
# print(answer)

import re

data = {}
with open("./data/MVBench/results/action_count.json", "r") as f :
    data["no_press"] = json.load(f)

with open("./data/MVBench/results/action_count_ratio_0_1.json", "r") as f :
    data["0_1"] = json.load(f)

with open("./data/MVBench/results/action_count_ratio_0_5.json", "r") as f :
    data["0_5"] = json.load(f)

with open("./data/MVBench/results/action_count_ratio_0_9.json", "r") as f :
    data["0_9"] = json.load(f)

with open("./data/MVBench/results/action_count_ratio_0_95.json", "r") as f :
    data["0_95"] = json.load(f)

def rep(s: str) :
    return s.replace("one", "1").replace("two", "2").replace("three", "3").replace("four", "4").replace("five", "5").replace("six", "6")

for k, v in data.items() :
    for d in v :
        answer = rep(d["generated_answer"][0])
        d["clean_answer"] = answer
        # if len(re.findall(r'\d', answer)) == 1 :
        #     d["clean_answer"] = re.sub(r'\D', '', answer)
        # else :
        #     d["clean_answer"] = ""

    print(k, len([ d for d in v if d["clean_answer"] == d["answer"]]), len(v))


# answers = [ x["generated_answer"][0] for x in data ]
# answers = [ rep(x) for x in answers ]
# answers = set( x for x in answers if len(re.findall(r'\d', x)) == 1 ) # re.sub(r'\D', '', x)
# print(answers)

# print(set( x["answer"] for x in data ))