import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.HallucinationDetection import HallucinationDetection


def main(args):
    detector = HallucinationDetection(project_dir=PROJECT_ROOT)
    detector.save_model_activations(
        llm_name=args.model_name,
        data_name=args.data_name,
        use_local=args.use_local,
        max_samples=args.max_samples,
        quantization=args.quantization,
        belief_bank_data_type=args.belief_bank_data_type,
        device=args.device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save LLM activations for a dataset.")
    parser.add_argument("--model_name", default="meta-llama/Meta-Llama-3-8B")
    parser.add_argument(
        "--data_name", choices=["belief_bank", "halu_eval"],
        default=HallucinationDetection.DEFAULT_DATASET,
    )
    parser.add_argument("--use_local", action="store_true", help="Use locally cached weights and datasets.")
    parser.add_argument("--max_samples", type=int, help="Limit the number of examples processed.")
    parser.add_argument("--quantization", action="store_true", help="Load the model in 4-bit precision.")
    parser.add_argument("--belief_bank_data_type", choices=["facts", "constraints"], default="facts")
    parser.add_argument("--device", default="cuda:0", help="Device used for model inference.")
    main(parser.parse_args())
