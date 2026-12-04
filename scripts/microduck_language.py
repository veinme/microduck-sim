"""Translate one Chinese instruction into a supported simulator intent."""

from functools import lru_cache
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
INTENTS = {
    "看红球": {"intent": "look_at", "color": "红"},
    "看蓝球": {"intent": "look_at", "color": "蓝"},
    "停车": {"intent": "stop"},
    "开心": {"intent": "happy"},
    "其它": {"intent": "unsupported"},
}
PROMPT = "给机器人分配指令标签，只输出以下五种标签中的一个：看红球、看蓝球、停车、开心、其它。看球是原地对准目标。"
EXAMPLES = [
    ("请朝红色足球那边看", "看红球"), ("站住别动", "停车"), ("踢一下球", "其它"),
    ("扭头望向蓝色的球", "看蓝球"), ("高兴一下", "开心"), ("去球旁边", "其它"),
    ("请停下来", "停车"),
]


@lru_cache(maxsize=1)
def load_model():
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    return tokenizer, model


@torch.inference_mode()
def interpret(text):
    tokenizer, model = load_model()
    chat = [{"role": "system", "content": PROMPT}]
    for example, label in EXAMPLES:
        chat.extend(({"role": "user", "content": example}, {"role": "assistant", "content": label}))
    chat.append({"role": "user", "content": text})
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    result = model.generate(**inputs, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    label = tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    intent = INTENTS.get(label, INTENTS["其它"])
    if re.search(r"然后|再看|再去|别看|不想|不要|别做|别停|不停|踢|碰|走到|走向|靠近|跑到|走近|追|拿|捡", text):
        return INTENTS["其它"]
    if intent["intent"] == "look_at":
        colors = set(re.findall("[红蓝]", text))
        if colors != {intent["color"]} or not re.search("看|望|瞧|盯|面向|朝向|转向|对准|对着|注视", text):
            return INTENTS["其它"]
    return intent
