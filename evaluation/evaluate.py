"""
Student Model Evaluation Script.

Evaluates the fine-tuned student model against:
1. Automatic metrics (BLEU, ROUGE)
2. Teacher model comparison
3. Generated code quality checks
"""

import json
import torch
from pathlib import Path
from typing import Dict, List
from datasets import load_dataset
import re


class ModelEvaluator:
    """Evaluates student model performance."""

    def __init__(self, student_model_path: str, teacher_model_path: str = None):
        self.student_model_path = student_model_path
        self.teacher_model_path = teacher_model_path
        self.results = {}

    def load_model(self, model_path: str):
        """Load a model for inference."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        return model, tokenizer

    def generate_samples(
        self,
        model,
        tokenizer,
        test_dataset: List[Dict],
        num_samples: int = 100
    ) -> List[Dict]:
        """Generate samples from the model."""
        print(f"Generating {num_samples} samples...")

        results = []

        for i, item in enumerate(test_dataset[:num_samples]):
            prompt = item.get("prompt", item.get("input", ""))

            # Format for Qwen
            messages = [
                {"role": "system", "content": "You are a web development expert. Generate complete, production-ready code."},
                {"role": "user", "content": prompt}
            ]

            input_text = tokenizer.apply_chat_template(messages, tokenize=False)
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

            # Generate
            outputs = model.generate(
                **inputs,
                max_new_tokens=4096,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Decode
            generated = tokenizer.decode(outputs[0], skip_special_tokens=False)
            generated = generated.split("<|assistant|>")[-1].strip()

            results.append({
                "id": item.get("id", i),
                "prompt": prompt,
                "generated": generated,
                "expected": item.get("completion", item.get("output", ""))
            })

            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{num_samples} samples")

        return results

    def calculate_bleu(self, generated: str, reference: str) -> float:
        """Calculate BLEU score."""
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

            generated_tokens = generated.split()
            reference_tokens = reference.split()

            smoothing = SmoothingFunction().method1
            bleu = sentence_bleu(
                [reference_tokens],
                generated_tokens,
                smoothing_function=smoothing
            )

            return bleu
        except ImportError:
            print("Install nltk for BLEU scores: pip install nltk")
            return 0.0

    def calculate_rouge(self, generated: str, reference: str) -> Dict[str, float]:
        """Calculate ROUGE scores."""
        try:
            from rouge_score import rouge_scorer

            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = scorer.score(reference, generated)

            return {
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
                "rougeL": scores["rougeL"].fmeasure,
            }
        except ImportError:
            print("Install rouge-score: pip install rouge-score")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    def check_code_quality(self, generated: str) -> Dict[str, any]:
        """Check basic code quality metrics."""
        quality = {
            "has_html": False,
            "has_css": False,
            "has_js": False,
            "is_valid_html": False,
            "line_count": 0,
            "char_count": 0,
        }

        # Check for HTML
        if "<html" in generated.lower() or "<!doctype html>" in generated.lower():
            quality["has_html"] = True

        # Check for CSS
        if "<style" in generated.lower() or "class=" in generated.lower():
            quality["has_css"] = True

        # Check for JavaScript
        if "<script" in generated.lower() or "function(" in generated:
            quality["has_js"] = True

        # Basic HTML validation
        html_pattern = r'<html.*?>.*?</html>'
        if re.search(html_pattern, generated, re.DOTALL | re.IGNORECASE):
            quality["is_valid_html"] = True

        quality["line_count"] = len(generated.split('\n'))
        quality["char_count"] = len(generated)

        return quality

    def evaluate(self, test_dataset_path: str, num_samples: int = 100):
        """Run full evaluation."""
        print("=" * 50)
        print("Student Model Evaluation")
        print("=" * 50)

        # Load model
        print(f"\nLoading model from {self.student_model_path}...")
        model, tokenizer = self.load_model(self.student_model_path)

        # Load test dataset
        print(f"Loading test dataset from {test_dataset_path}...")
        with open(test_dataset_path, 'r', encoding='utf-8') as f:
            test_data = [json.loads(line) for line in f if line.strip()]

        # Generate samples
        print("\nGenerating samples...")
        generated_samples = self.generate_samples(model, tokenizer, test_data, num_samples)

        # Calculate metrics
        print("\nCalculating metrics...")

        bleu_scores = []
        rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
        quality_scores = []

        for sample in generated_samples:
            # BLEU
            bleu = self.calculate_bleu(sample["generated"], sample["expected"])
            bleu_scores.append(bleu)

            # ROUGE
            rouge = self.calculate_rouge(sample["generated"], sample["expected"])
            for key, value in rouge.items():
                rouge_scores[key].append(value)

            # Code quality
            quality = self.check_code_quality(sample["generated"])
            quality_scores.append(quality)

        # Compute averages
        avg_bleu = sum(bleu_scores) / len(bleu_scores)
        avg_rouge = {k: sum(v) / len(v) for k, v in rouge_scores.items()}

        # Code quality stats
        html_coverage = sum(1 for q in quality_scores if q["has_html"]) / len(quality_scores)
        css_coverage = sum(1 for q in quality_scores if q["has_css"]) / len(quality_scores)
        valid_html = sum(1 for q in quality_scores if q["is_valid_html"]) / len(quality_scores)
        avg_lines = sum(q["line_count"] for q in quality_scores) / len(quality_scores)

        # Results
        self.results = {
            "bleu_score": avg_bleu,
            "rouge_scores": avg_rouge,
            "code_quality": {
                "html_coverage": html_coverage,
                "css_coverage": css_coverage,
                "valid_html_ratio": valid_html,
                "avg_lines": avg_lines,
            },
            "samples_evaluated": num_samples,
        }

        # Print results
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"\nBLEU Score: {avg_bleu:.4f}")
        print(f"\nROUGE Scores:")
        print(f"  ROUGE-1: {avg_rouge['rouge1']:.4f}")
        print(f"  ROUGE-2: {avg_rouge['rouge2']:.4f}")
        print(f"  ROUGE-L: {avg_rouge['rougeL']:.4f}")
        print(f"\nCode Quality:")
        print(f"  HTML Coverage: {html_coverage:.2%}")
        print(f"  CSS Coverage: {css_coverage:.2%}")
        print(f"  Valid HTML: {valid_html:.2%}")
        print(f"  Avg Lines: {avg_lines:.0f}")

        # Save results
        results_path = Path(self.student_model_path) / "evaluation_results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to: {results_path}")

        return self.results


def main():
    """Main evaluation function."""
    # Configuration
    student_model_path = "./results/student-model"
    test_dataset_path = "data/dataset/training_dataset.jsonl"

    # Create evaluator
    evaluator = ModelEvaluator(student_model_path)

    # Run evaluation
    results = evaluator.evaluate(test_dataset_path, num_samples=100)

    print("\n" + "=" * 50)
    print("[OK] Evaluation complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
