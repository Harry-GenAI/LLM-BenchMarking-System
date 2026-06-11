from datasets import Dataset

def get_eval_dataset():
    data = {
        "questions":[
            "What is LangChain?",
            "What does LangChain help developers build?",
            "What is Retrieval Augmented Generation?"
        ],
        
        "ground_truths":[
            "LangChain is a framework for building applications using large language models.",
            "LangChain helps developers build applications powered by large language models.",
            "Retrieval Augmented Generation is a technique that combines document retrieval with language model generation.",
        ]
    }

    return Dataset.from_dict(data)
