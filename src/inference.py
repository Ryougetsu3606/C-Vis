"""Local vLLM replicas with one process per GPU."""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

from PIL import Image

PROMPTS = Path(__file__).resolve().parent / "prompts"


def prompt(name):
    return (PROMPTS / name).read_text(encoding="utf-8").strip()


def solver_request(case, instruction):
    images = case["images"] if "images" in case else [case["image"]]
    image_parts = {str(index): {"type": "image_path", "path": str(path)}
                   for index, path in zip(case.get("image_indices", range(1, len(images) + 1)), images)}
    question = case["question"].strip() + "\n" + instruction
    pieces = re.split(r"<image\s*(\d+)>", question, flags=re.I)
    content = [part for index, part in image_parts.items() if index not in pieces[1::2]]
    for i, piece in enumerate(pieces):
        if i % 2:
            if piece in image_parts:
                content.append(image_parts[piece])
        elif piece:
            content.append({"type": "text", "text": piece})
    return [{"role": "user", "content": content}]


def initialize_worker(gpus, model, adapter, config, seed):
    gpu, rank = gpus.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    global engine, sampler, sampling, lora
    engine = LLM(
        model=model, dtype="bfloat16", seed=seed + rank, enable_lora=bool(adapter),
        max_lora_rank=config["max_lora_rank"], max_model_len=config["max_model_len"],
        max_num_seqs=config["max_num_seqs"], gpu_memory_utilization=config["gpu_memory_utilization"],
        mm_processor_kwargs={"max_pixels": config["image_max_pixels"]},
        limit_mm_per_prompt={"image": 8},
    )
    sampler, sampling = SamplingParams, config["sampling"]
    lora = LoRARequest("proposer", 1, str(adapter)) if adapter else None


def generate_batch(requests, seeds, n, use_adapter):
    conversations = []
    for messages in requests:
        conversation = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "image_path":
                        with Image.open(part["path"]) as image:
                            parts.append({"type": "image_pil", "image_pil": image.convert("RGB")})
                    else:
                        parts.append(part)
                content = parts
            conversation.append(dict(message, content=content))
        conversations.append(conversation)
    outputs = engine.chat(
        conversations, sampling_params=[sampler(n=n, seed=seed, **sampling) for seed in seeds],
        lora_request=lora if use_adapter else None,
        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False,
    )
    return [[output.text if output.finish_reason == "stop" else "" for output in row.outputs] for row in outputs]


class Inference:
    def __init__(self, gpu_ids, model, config, seed, adapter=None):
        context = mp.get_context("spawn")
        self.gpus = context.Queue()
        for rank, gpu in enumerate(gpu_ids):
            self.gpus.put((gpu, rank))
        self.count = len(gpu_ids)
        self.seed = seed
        self.pool = ProcessPoolExecutor(
            self.count, mp_context=context, initializer=initialize_worker,
            initargs=(self.gpus, model, adapter, config, seed),
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()
        self.gpus.close()
        self.gpus.join_thread()

    def generate(self, requests, n=1, use_adapter=False):
        seeds = list(range(self.seed, self.seed + len(requests)))
        self.seed += len(requests)
        shards = [requests[rank::self.count] for rank in range(min(len(requests), self.count))]
        futures = [self.pool.submit(generate_batch, shard, seeds[rank::self.count], n, use_adapter)
                   for rank, shard in enumerate(shards)]
        ordered = [None] * len(requests)
        for rank, future in enumerate(futures):
            ordered[rank::self.count] = future.result()
        return ordered
