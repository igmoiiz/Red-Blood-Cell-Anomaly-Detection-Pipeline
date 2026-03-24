import argparse
import sys
from pathlib import Path

# Add root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from eda.eda import main as run_eda
from main import main as run_preprocess
from models.train_anomaly import train_anomaly_classifier
from models.shap_analysis import run_shap_analysis
from models.train_disease import train_disease_classifier
from models.nlp_report import run_nlp_report # type: ignore

def parse_args():
    parser = argparse.ArgumentParser(description="End-to-End RBC Anomaly Detection Pipeline")
    parser.add_argument("--eda", action="store_true", help="Run Exploratory Data Analysis (Stage 1)")
    parser.add_argument("--preprocess", action="store_true", help="Run Preprocessing (Stage 2)")
    parser.add_argument("--train-anomaly", action="store_true", help="Train XGBoost Binary Classifier (Stage 3)")
    parser.add_argument("--shap", action="store_true", help="Run SHAP Analysis (Stage 4)")
    parser.add_argument("--train-disease", action="store_true", help="Train XGBoost Multi-Class Classifier (Stage 5)")
    parser.add_argument("--nlp", action="store_true", help="Generate NLP Reports (Stage 6)")
    parser.add_argument("--all", action="store_true", help="Run the entire pipeline")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # If no arguments provided, display help or run all. Let's run all by default.
    if not (args.eda or args.preprocess or args.train_anomaly or args.shap or args.train_disease or args.nlp or args.all):
        print("No specific stage requested. Use --help to see options. Running entire pipeline by default...\n")
        args.all = True
        
    if args.all or args.eda:
        print("\n" + "═"*60)
        print("  STARTING STAGE 1: EDA")
        print("═"*60)
        run_eda()
        
    # Variables to hold preprocessing outputs
    splits, meta = None, None
    
    # Preprocessing needs to run if requested, or if any downstream stage is requested
    if args.all or args.preprocess or args.train_anomaly or args.shap or args.train_disease or args.nlp:
        print("\n" + "═"*60)
        print("  STARTING STAGE 2: PREPROCESSING")
        print("═"*60)
        _, splits, meta = run_preprocess()
        
    if args.all or args.train_anomaly:
        print("\n" + "═"*60)
        print("  STARTING STAGE 3: TRAIN ANOMALY CLASSIFIER")
        print("═"*60)
        train_anomaly_classifier(splits, meta) # type: ignore

    if args.all or args.shap:
        print("\n" + "═"*60)
        print("  STARTING STAGE 4: SHAP ANALYSIS")
        print("═"*60)
        run_shap_analysis(splits, meta) # type: ignore

    if args.all or args.train_disease:
        print("\n" + "═"*60)
        print("  STARTING STAGE 5: TRAIN DISEASE CLASSIFIER")
        print("═"*60)
        train_disease_classifier(splits, meta) # type: ignore

    if args.all or args.nlp:
        print("\n" + "═"*60)
        print("  STARTING STAGE 6: NLP REPORT GENERATOR")
        print("═"*60)
        # NLP report needs access to both models and shap values
        run_nlp_report(splits, meta) # type: ignore

    print("\n✅ Pipeline execution completed successfully.\n")

if __name__ == "__main__":
    main()
