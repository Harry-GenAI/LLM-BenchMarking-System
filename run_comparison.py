from rag import build_ragpp
from dataset import get_eval_dataset
from langchain_core.documents import Document
from langchain_community.callbacks import get_openai_callback
from langchain_core.callbacks import get_usage_metadata_callback
import csv
import json
import time
from dotenv import load_dotenv

load_dotenv()

#documents
documents = [
    Document(page_content="""
    LangChain is a framework for developing applications powered by large language models.
    It provides tools for prompt management, document retrieval, memory systems,
    and agent workflows.

    Retrieval Augmented Generation (RAG) improves LLM accuracy by retrieving
    relevant documents from external knowledge bases before generating responses.

    Vector databases store embeddings and enable similarity search.

    LangSmith provides observability for LLM applications including tracing,
    debugging, evaluation, and experiment tracking.

    RAGAS is an evaluation framework designed specifically for RAG pipelines.
    It measures metrics like faithfulness, answer relevancy, context precision,
    and context recall.

    Chunking is used to split large documents into smaller segments so that
    embeddings can capture semantic meaning more effectively.
    """

)
]

#pricing
pricing = {
    "claude":{
        "input":0.25/1_000_000,
        "output":1.25/1_000_000
        }
}

#dataset
dataset = get_eval_dataset()

#experiment
def run_experiment(model_name, chunk_size=300, chunk_overlap=50):

    print(f"\n----------Running: {model_name} model tracking")

    qa_chain, num_chunks = build_ragpp(documents, model_name)

    total_cost = 0
    total_latency = 0
    total_tokens= 0
    answers = []
    contexts = []

    for question in dataset["questions"]:

        start_time = time.time()

        #gpt-mini-tracking
        if model_name == "gpt_mini":

            with get_openai_callback() as cb:
                response = qa_chain.invoke(
                    {"query":question},
                    config={"tags":[model_name]}
                    )

                tokens = cb.total_tokens
                cost = cb.total_cost

        #gpt-pro-tracking
        elif model_name == "gpt_pro":

            with get_openai_callback() as cb:
                response = qa_chain.invoke(
                    {"query":question},
                    config={"tags":[model_name]}
                    )

                tokens = cb.total_tokens
                cost = cb.total_cost

        #claude tracking(manual tracking)
        else:
            with get_usage_metadata_callback() as cb:
                response = qa_chain.invoke(
                    {"query":question},
                    config={"tags":["claude"]}
                    )

            usage = next(iter(cb.usage_metadata.values()), {})
            prompt_tokens = usage.get("input_tokens", 0)
            completion_tokens = usage.get("output_tokens", 0)
            tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
            cost = (
                prompt_tokens * pricing["claude"]["input"]
                + completion_tokens * pricing["claude"]["output"]
            )

        answers.append(response["result"])
        contexts.append([doc.page_content for doc in response["source_documents"]])

        latency = time.time() - start_time

        total_cost += cost
        total_latency += latency
        total_tokens += tokens

        print(f"Q:{question}")
        print(f"Latency:{round(latency, 2)}s | Tokens:{tokens}  | Cost: ${cost:.8f}\n")

    avg_latency = round(total_latency/len(dataset["questions"]), 2)

    return {
        "model":model_name,
        "avg_latency":avg_latency,
        "cost": total_cost,
        "tokens":total_tokens,
        "answers": answers,
        "contexts": contexts
    }


#Compatibility for ragas_eval.py
def run_eval(model_name):
    return run_experiment(model_name)


#Comparison
def run_comparison(models):

    print("-------Running Comparison--------\n")

    results = []

    for model in models:

        result = run_experiment(model)
        results.append(result)

        print(f"model:{model} -> latency:{result['avg_latency']} | Cost: ${result['cost']:.8f}" )

    return results



#CSV
def save_results_csv(results_list):

    with open("model_comparison_results.csv", mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        #Header
        writer.writerow(["Model", "Avg_latency(sec)", "Total Tokens", "Total Cost($)"])

        #Data
        for result in results_list:
            writer.writerow([
                result["model"],
                result["avg_latency"],
                result["tokens"],
                f"{result['cost']:.8f}"
        ])

        print("\n Results saved to model_comparison_results.csv")


def save_results_json(results_list):

    with open("model_eval_results.json", mode="w", encoding="utf-8") as file:
        json.dump(results_list, file, indent=2)

    print(" Results saved to model_eval_results.json")



#MAIN
if __name__ == "__main__":

    #Same provider:
    print("\nSame Provider (gpt vs gpt)")
    same_provider_results_list = run_comparison(["gpt_mini", "gpt_pro"])

    #Cross provider
    print("\nCross Provider (gpt vs claude)")
    cross_provider_results_list = run_comparison(["gpt_pro", "claude"])

    save_results_csv(same_provider_results_list + cross_provider_results_list)
    save_results_json(same_provider_results_list + cross_provider_results_list)
