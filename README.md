<h1 align="center">C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis</h1>

> Official implementation of [C-Vis](https://arxiv.org/abs/2612.15338), a self-evolution framework that steers training via autonomous curriculum synthesis.

## 🌟 Overview
![alt text](assets/overview.png)

The **C-Vis** workflow runs in a closed, autonomous loop composed of two primary modules: 
- 🩺 **a curriculum scheduler** diagnoses the current solver's ability via a validation probe, and leverages historical performance to assign the difficulty and topics of the training dataset.
- 🔄 **a seed-free data synthesis pipeline** constructs the training dataset from **zero data**, where a proposer generates visual plans and QA pairs, while a coder renders the images.
## 📰 News
- **[2026.12]** We release the full code and data.

## 🚀 Performance

![alt text](assets/per.png)

## ▶️ Quick Start
### Environment Setup
We run C-Vis under the setting: CUDA 12.9 + 8×H20 GPUs. Create an environment and install the required dependencies.


```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129
```


### Prepare Models and Data

Our experiments are conducted on [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). We use a warm-start proposer for the self-evolution. You can download it here ([q35](https://huggingface.co/Ryougetsu/C-VIS-Qwen3.5-9B-Proposer-4cat-v7/tree/d842ba2f86919d2e47a02d165b959ec8b6ace4d3)/[q3](https://huggingface.co/Ryougetsu/C-VIS-Qwen3-VL-8B-Instruct-Proposer-4cat-v7/tree/03315b35547798cd32f6d6ddc8f674476df172da)), or re-train it with the [dataset](https://huggingface.co/datasets/Ryougetsu/C-Vis-Proposer-SFT). The validation probe can be found [here](https://huggingface.co/datasets/Ryougetsu/C-Vis-Probe). You can download all models and data with the following command
```bash
python scripts/download.py
```

### Train
The renderer runs generated plotting scripts in a separate process using the current Python environment. The subprocess has the filesystem and network permissions of the calling account.

```bash
bash scripts/run_qwen35.sh
bash scripts/run_qwen3vl.sh
```

### Evaluation
```bash
bash scripts/evaluation.sh prepare-eval
bash scripts/evaluation.sh --model /path/to/model
```

### Project Structure

```text
C-Vis/
├── assets/                      
├── scripts/
│   ├── download.py              # Download models and datasets
│   ├── run_qwen35.sh            # Run C-Vis with Qwen3.5-9B
│   ├── run_qwen3vl.sh           # Run C-Vis with Qwen3-VL-8B-Instruct
│   ├── swift_sft.sh             # Proposer warm-start SFT
│   ├── swift_grpo.sh            # Solver GRPO training
│   └── evaluation.sh            # Prepare and run benchmark evaluation
├── src/
│   ├── main.py                  # Self-evolution entry point
│   ├── curriculum.py            # Probe Solver performance and allocate synthesis quotas
│   ├── synthesis.py             # Generate visual QA pairs and render images
│   ├── inference.py             # vLLM inference for Proposer, Coder, and Solver
│   ├── training.py              # Launch SFT and GRPO training with ms-swift
│   ├── reward.py                # Majority-answer accuracy reward for GRPO
│   ├── evaluation.py            # Benchmark data preparation and scoring
│   ├── data.py                  # Dataset I/O
│   ├── answers.py               # Answer parsing, normalization, and voting
│   ├── numbers.py               # Numeric answer parsing
│   └── prompts/                 # Proposer, Coder, repair, and Solver prompts
├── tests/                       # Download script tests
├── config.yaml                  # Model, curriculum, synthesis, and training settings
└── requirements.txt             # Python dependencies
```

## Citation
```
@misc{zhang2026cvistargetedselfevolutionvisionlanguage,
      title={C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis}, 
      author={Shenglang Zhang and Xiang Ding and Zhongjian Qiao and Yaoyu Chang and Junxi Huang and Linghua Zhang and Lingfeng Li and Yan Huang and Shuang Qiu},
      year={2026},
      eprint={2612.15338},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.15338}, 
}
```