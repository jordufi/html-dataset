"""
Complete Dataset Generator using the Teacher Model.

This script:
1. Loads generated prompts
2. Sends them to the teacher model (Qwen3.5 30B)
3. Saves complete responses
4. Creates final dataset in fine-tuning format
"""

import json
import time
import random
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime


class TeacherDatasetGenerator:
    """Generates complete dataset using teacher model."""

    def __init__(
        self,
        teacher_api_url: str = "http://localhost:8000/v1/chat/completions",
        teacher_model: str = "Qwen/Qwen3.5-30B-A3B",
        temperature: float = 0.7,
        max_tokens: int = 8192,
        retry_delay: int = 5,
        max_retries: int = 3
    ):
        self.teacher_api_url = teacher_api_url
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retry_delay = retry_delay
        self.max_retries = max_retries
        self.generated_count = 0

    def call_teacher(self, prompt: str) -> Optional[str]:
        """Calls teacher model with retry handling."""
        import requests

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.teacher_api_url,
                    json={
                        "model": self.teacher_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": """You are a senior web development expert. Your task is to generate complete, professional, production-ready web code.

Guidelines:
- Generate semantic, well-structured HTML5 code
- Use modern CSS (Flexbox, Grid, CSS variables)
- Include JavaScript only when necessary
- Code must be responsive and accessible
- Comment code for clarity
- Optimize for performance
- Follow security best practices

Provide ONLY the complete code, no additional explanations."""
                            },
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": self.temperature,
                        "max_tokens": self.max_tokens
                    },
                    timeout=120
                )
                response.raise_for_status()

                result = response.json()
                return result["choices"][0]["message"]["content"]

            except Exception as e:
                print(f"  Warning: Error (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    print(f"  Error: Failed after {self.max_retries} attempts")
                    return None

        return None

    def process_prompts(
        self,
        prompts_path: str,
        output_path: str,
        start_index: int = 0,
        end_index: Optional[int] = None
    ):
        """Processes a batch of prompts and generates teacher responses."""

        # Load prompts
        prompts_file = Path(prompts_path)
        if prompts_file.suffix == '.jsonl':
            with open(prompts_file, 'r', encoding='utf-8') as f:
                prompts = [json.loads(line) for line in f]
        else:
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                prompts = data if isinstance(data, list) else data.get("prompts", [])

        # Limit range if specified
        if end_index:
            prompts = prompts[start_index:end_index]
        else:
            prompts = prompts[start_index:]

        print(f"\nLoaded {len(prompts)} prompts")
        print(f"Processing from index {start_index} to {start_index + len(prompts) - 1}")

        # Load existing progress if any
        completed = []
        output_file = Path(output_path)
        if output_file.exists():
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        completed.append(json.loads(line))
            print(f"Resuming from {len(completed)} already generated examples")

        # Process prompts
        dataset = completed

        for i, item in enumerate(prompts):
            prompt = item["prompt"]
            metadata = item.get("metadata", {})

            print(f"\n[{i + 1}/{len(prompts)}] Processing prompt...")

            # Call teacher
            completion = self.call_teacher(prompt)

            if completion:
                example = {
                    "id": f"web_{self.generated_count:05d}",
                    "prompt": prompt,
                    "completion": completion,
                    "metadata": metadata,
                    "created_at": datetime.now().isoformat(),
                    "teacher_model": self.teacher_model
                }
                dataset.append(example)
                self.generated_count += 1

                # Save each completed example
                with open(output_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(example, ensure_ascii=False) + '\n')

                print(f"  Saved (total: {self.generated_count})")
            else:
                print(f"  Failed, skipping...")

            # Small pause between requests to avoid overload
            time.sleep(random.uniform(0.5, 1.5))

        print(f"\n{'='*50}")
        print(f"Dataset complete: {self.generated_count} examples generated")
        print(f"Saved to: {output_path}")

    def create_training_dataset(
        self,
        teacher_output_path: str,
        output_path: str,
        format: str = "alpaca"
    ):
        """Converts teacher output to training format."""

        # Load teacher data
        with open(teacher_output_path, 'r', encoding='utf-8') as f:
            examples = [json.loads(line) for line in f if line.strip()]

        print(f"\nLoaded {len(examples)} examples from teacher")

        # Convert to training format
        training_examples = []

        for ex in examples:
            if format == "alpaca":
                training_example = {
                    "instruction": "Generate complete web page code based on specifications.",
                    "input": ex["prompt"],
                    "output": ex["completion"],
                    "metadata": ex.get("metadata", {})
                }
            elif format == "chat":
                training_example = {
                    "messages": [
                        {"role": "system", "content": "You are a web development expert. Generate complete, production-ready code."},
                        {"role": "user", "content": ex["prompt"]},
                        {"role": "assistant", "content": ex["completion"]}
                    ]
                }
            elif format == "completion":
                training_example = {
                    "prompt": f"<|user|>\n{ex['prompt']}\n<|assistant|>\n",
                    "completion": ex["completion"]
                }
            else:
                raise ValueError(f"Unknown format: {format}")

            training_examples.append(training_example)

        # Save training dataset
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for ex in training_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + '\n')

        print(f"Training dataset saved: {output_path}")
        print(f"Total examples: {len(training_examples)}")


def main():
    """Main function to generate complete dataset."""

    print("Teacher Dataset Generator")
    print("=" * 50)

    # Configuration
    teacher_url = "http://localhost:8000/v1/chat/completions"  # Adjust to your setup
    prompts_file = "data/prompts/web_prompts_20k.jsonl"
    teacher_output = "data/dataset/teacher_outputs.jsonl"
    training_output = "data/dataset/training_dataset.jsonl"

    # Create generator
    generator = TeacherDatasetGenerator(
        teacher_api_url=teacher_url,
        teacher_model="Qwen/Qwen3.5-30B-A3B",
        temperature=0.7,
        max_tokens=8192
    )

    # Step 1: Generate teacher responses
    print("\nSTEP 1: Generating responses with teacher model...")
    generator.process_prompts(
        prompts_path=prompts_file,
        output_path=teacher_output,
        start_index=0
    )

    # Step 2: Create training dataset
    print("\nSTEP 2: Creating training dataset...")
    generator.create_training_dataset(
        teacher_output_path=teacher_output,
        output_path=training_output,
        format="chat"
    )

    print("\n" + "=" * 50)
    print("[OK] Dataset generated completely!")
    print("\nFiles created:")
    print(f"   - {teacher_output}")
    print(f"   - {training_output}")


if __name__ == "__main__":
    main()
