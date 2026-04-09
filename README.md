# Web Page Generation - Model Distillation

This project distills a large teacher model (Qwen3.5 30B) into a smaller student model (<7B) specialized for generating web pages.

## Overview

- **Teacher Model**: Qwen3.5 30B (via API)
- **Student Model**: Qwen2.5 7B (fine-tuned with LoRA)
- **Dataset**: 20,000+ generated prompts with teacher responses
- **Goal**: Efficient web page generation on consumer GPUs

## Project Structure

```
distillation/
├── data/
│   ├── prompts/              # Generated prompts
│   └── dataset/              # Training dataset
├── generators/
│   ├── prompt_generator.py   # Generate 20k prompts
│   └── teacher_dataset.py    # Generate teacher responses
├── student/
│   ├── train.py              # Fine-tuning script
│   └── config.yaml           # Training configuration
├── evaluation/
│   └── evaluate.py           # Model evaluation
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Setup Environment

```bash
# Create conda environment
conda create -n distillation python=3.11
conda activate distillation

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Prompts

```bash
python generators/prompt_generator.py
```

This creates 20,000 unique prompts in `data/prompts/`.

### 3. Generate Teacher Responses

Set up your teacher model API (vLLM, TGI, or cloud API):

```bash
# Example: Run teacher with vLLM
python -m vllm.entrypoints.api_server \
    --model Qwen/Qwen3.5-30B-A3B \
    --port 8000
```

Then generate responses:

```bash
python generators/teacher_dataset.py
```

### 4. Fine-tune Student Model

```bash
# Adjust config.yaml for your GPU
python student/train.py
```

### 5. Evaluate

```bash
python evaluation/evaluate.py
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 1x RTX 3090 (24GB) | 2x RTX 4090 (48GB) |
| RAM | 32GB | 64GB |
| Storage | 500GB | 1TB SSD |

## Dataset Details

### Prompt Structure

Each prompt includes:
- Page category (landing, e-commerce, portfolio, etc.)
- Design style (minimalist, modern, dark mode, etc.)
- Framework (Tailwind, Bootstrap, pure CSS, etc.)
- Target audience
- Required components (hero, navbar, forms, etc.)
- Specific requirements (responsive, accessible, etc.)

### Training Format

```json
{
  "messages": [
    {"role": "system", "content": "You are a web development expert..."},
    {"role": "user", "content": "Create a landing page..."},
    {"role": "assistant", "content": "<!DOCTYPE html>..."}
  ]
}
```

## Training Configuration

Edit `student/config.yaml`:

```yaml
training:
  per_device_train_batch_size: 2    # Adjust for your GPU
  gradient_accumulation_steps: 16   # Effective batch = 32
  learning_rate: 2.0e-5
  num_train_epochs: 3
  max_seq_length: 8192
```

## Expected Results

| Metric | Target |
|--------|--------|
| BLEU Score | 0.25-0.35 |
| ROUGE-L | 0.30-0.40 |
| Valid HTML | 85%+ |
| Inference Time | <5s per page |

## Deployment

After training, deploy with:

```bash
# Convert to GGUF for llama.cpp
python convert_to_gguf.py --model ./results/student-model

# Serve
llama-server -q student.Q4_K_M.gguf -c 8192 --port 8080
```

## License

MIT License
