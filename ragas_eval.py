import csv
import json
import os

from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate

from dataset_eval import get_eval_dataset
from logger import logger

load_dotenv()


MODEL_RESULTS_PATH = "model_eval_results.json"


def build_ragas_dataset(results):
    eval_dataset = get_eval_dataset()

    return Dataset.from_dict(
        {
            "question": eval_dataset["questions"],
            "answer": results["answers"],
            "contexts": results["contexts"],
            "ground_truth": eval_dataset["ground_truths"],
        }
    )


def run_ragas_eval(results):
    dataset = build_ragas_dataset(results)

    eval_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    return evaluate(
        dataset=dataset,
        llm=eval_llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )


def save_ragas_metrics_csv(results, model_name):
    file_path = "ragas_metrics.csv"
    file_exists = os.path.exists(file_path)

    with open(file_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(
                [
                    "Model Name",
                    "Context Precision",
                    "Context Recall",
                    "Faithfulness",
                    "Answer Relevancy",
                ]
            )

        writer.writerow(
            [
                model_name,
                round(results["context_precision"], 2),
                results["context_recall"],
                round(results["faithfulness"], 2),
                round(results["answer_relevancy"], 2)
            ]
        )

    logger.info(f"------ {model_name} RAGAS metrics saved to {file_path} --------")


def load_model_eval_results(file_path=MODEL_RESULTS_PATH):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found. Run run_comparison.py in venv_model_eval first."
        )

    with open(file_path, mode="r", encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    for model_results in load_model_eval_results():
        model_name = model_results["model"]
        ragas_metrics = run_ragas_eval(model_results)
        save_ragas_metrics_csv(ragas_metrics, model_name)
        
