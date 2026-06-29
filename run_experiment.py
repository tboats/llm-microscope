import argparse
import datetime
import os
import sys

# Add repository root to python path to resolve imports cleanly
repo_root = os.path.dirname(os.path.abspath(__file__))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.microscope import run_experiment_pipeline, load_model_fp16, clean_mem

def main():
    parser = argparse.ArgumentParser(description="Run LLM Microscope representation divergence analysis.")
    parser.add_argument("--prompt-a", type=str, required=True, help="Prompt A text")
    parser.add_argument("--prompt-b", type=str, required=True, help="Prompt B text")
    parser.add_argument("--name", type=str, required=True, help="Kebab-case slug for the experiment (e.g. food-poisoning-two-three)")
    parser.add_argument("--title", type=str, default=None, help="Experiment title for report headers")
    parser.add_argument("--desc", type=str, default=None, help="Brief description of the perturbation")
    parser.add_argument("--max-new-tokens", type=int, default=15, help="Number of tokens to generate freely")
    
    args = parser.parse_args()
    
    # Auto-generate title/desc if not provided
    title = args.title if args.title else f"Prompt Perturbation: {args.name.replace('-', ' ').title()}"
    desc = args.desc if args.desc else f"Mechanistic divergence analysis on prompt difference: {args.name}"
    
    # Date formatting
    date_str = datetime.date.today().isoformat()
    
    # Active conversation artifact directory (for automatic mirroring)
    artifact_dir = "/Users/tboats/.gemini/antigravity/brain/b829cd5e-0aed-419f-81b0-c7d856fcfbc4"
    if not os.path.exists(artifact_dir):
        artifact_dir = None
        
    print(f"==================================================")
    print(f"Running Experiment: {title}")
    print(f"Date: {date_str}")
    print(f"==================================================")
    
    # Load model and run pipeline
    model = load_model_fp16()
    try:
        run_experiment_pipeline(
            prompt_a=args.prompt_a,
            prompt_b=args.prompt_b,
            name=args.name,
            title=title,
            desc=desc,
            model=model,
            max_new_tokens=args.max_new_tokens,
            date_str=date_str,
            artifact_dir=artifact_dir
        )
        print("\nExperiment completed successfully and reports are compiled!")
    finally:
        # Guarantee memory cleanup
        del model
        clean_mem()

if __name__ == "__main__":
    main()
