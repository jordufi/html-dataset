"""
Student Model Fine-Tuning Script.

Fine-tunes a smaller model (7B) using the teacher-generated dataset.
Uses QLoRA for memory-efficient training.
"""

import os
import torch
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from pathlib import Path

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_from_disk, Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTTrainer
import json


@dataclass
class ModelArguments:
    """Model-related arguments."""
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-7B-Instruct",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    use_lora: bool = field(default=True, metadata={"help": "Use LoRA for efficient fine-tuning"})
    lora_r: int = field(default=64, metadata={"help": "LoRA attention dimension"})
    lora_alpha: int = field(default=128, metadata={"help": "LoRA alpha parameter"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout rate"})
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"],
        metadata={"help": "Target modules for LoRA"}
    )


@dataclass
class DataArguments:
    """Data-related arguments."""
    dataset_path: str = field(
        default="data/dataset/training_dataset.jsonl",
        metadata={"help": "Path to training dataset"}
    )
    max_seq_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "Number of preprocessing processes"}
    )


@dataclass
class TrainingConfig(TrainingArguments):
    """Training-related arguments."""
    output_dir: str = field(default="./results/student-model")
    learning_rate: float = field(default=2e-5, metadata={"help": "Learning rate"})
    per_device_train_batch_size: int = field(default=2, metadata={"help": "Batch size per GPU"})
    per_device_eval_batch_size: int = field(default=2, metadata={"help": "Eval batch size"})
    gradient_accumulation_steps: int = field(default=16, metadata={"help": "Gradient accumulation"})
    num_train_epochs: int = field(default=3, metadata={"help": "Number of epochs"})
    warmup_steps: int = field(default=100, metadata={"help": "Number of warmup steps"})
    weight_decay: float = field(default=0.01, metadata={"help": "Weight decay"})
    logging_steps: int = field(default=10, metadata={"help": "Logging frequency"})
    save_steps: int = field(default=100, metadata={"help": "Save frequency"})
    evaluation_strategy: str = field(default="steps", metadata={"help": "Evaluation strategy"})
    eval_steps: int = field(default=50, metadata={"help": "Evaluation steps"})
    fp16: bool = field(default=True, metadata={"help": "Use FP16 precision"})
    bf16: bool = field(default=False, metadata={"help": "Use BF16 precision"})
    gradient_checkpointing: bool = field(default=True, metadata={"help": "Use gradient checkpointing"})


def load_dataset(dataset_path: str) -> Dataset:
    """Load and format dataset from JSONL file."""
    print(f"Loading dataset from {dataset_path}...")

    examples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                examples.append(data)

    print(f"Loaded {len(examples)} examples")
    return Dataset.from_list(examples)


def format_prompt(example: Dict, tokenizer) -> str:
    """Format example into prompt for training."""
    messages = example.get("messages", [])

    if messages:
        # Chat format
        text = tokenizer.apply_chat_template(messages, tokenize=False)
    else:
        # Simple format
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")

        if instruction and input_text:
            text = f"""<|system|>You are a web development expert. Generate complete, production-ready code.
</s>
<|user|>{instruction}

{input_text}</s>
<|assistant|>{output}</s>"""
        else:
            text = f"""<|user|>
{example.get('prompt', '')}
</s>
<|assistant|>
{example.get('completion', '')}
</s>"""

    return text


def setup_model_and_tokenizer(model_args: ModelArguments):
    """Setup model and tokenizer for training."""
    print(f"Loading model: {model_args.model_name_or_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token

    # Load model with 4-bit quantization for memory efficiency
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=compute_dtype,
        device_map="auto",
        use_cache=False,
    )

    # Setup LoRA
    if model_args.use_lora:
        print("Setting up LoRA...")
        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=model_args.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, tokenizer


def main():
    """Main training function."""
    print("=" * 50)
    print("Student Model Fine-Tuning")
    print("=" * 50)

    # Initialize arguments
    model_args = ModelArguments()
    data_args = DataArguments()
    training_args = TrainingConfig(
        output_dir="./results/student-model",
        report_to="none",  # Disable tracking services
    )

    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(model_args)

    # Load dataset
    dataset = load_dataset(data_args.dataset_path)

    # Tokenize dataset
    print("Tokenizing dataset...")

    def tokenize_function(examples):
        formatted = [format_prompt(ex, tokenizer) for ex in examples]
        return tokenizer(
            formatted,
            truncation=True,
            max_length=data_args.max_seq_length,
            padding=False,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=data_args.preprocessing_num_workers,
        remove_columns=dataset.column_names,
    )

    # Split into train/eval
    dataset_splits = tokenized_dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = dataset_splits["train"]
    eval_dataset = dataset_splits["test"]

    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")

    # Setup data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Save model
    print("\nSaving model...")
    trainer.save_model(training_args.output_dir)

    # Save adapter (if using LoRA)
    if model_args.use_lora:
        adapter_path = os.path.join(training_args.output_dir, "lora-adapter")
        model.save_pretrained(adapter_path)
        tokenizer.save_pretrained(adapter_path)
        print(f"LoRA adapter saved to: {adapter_path}")

    print("\n" + "=" * 50)
    print("[OK] Training complete!")
    print(f"Model saved to: {training_args.output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
