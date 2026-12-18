import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragPharmacy import ask_pharmacy


load_dotenv()

judge_llm = LangchainLLMWrapper(ChatGroq(model="openai/gpt-oss-120b",temperature=0))
judge_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
)

with open("golden_dataset.json","r") as f:
    dataset = json.load(f)

sample_indices = [0, 4, 10, 11, 14, 15]
samples = []


for index in sample_indices:
    item = dataset[index]
    print(f"Running RAG pipeline for [{item['id']}]: {item['query']}")
    output = ask_pharmacy(item["query"])

    samples.append(
        SingleTurnSample(
            user_input = output["user_input"],
            retrieved_contexts = output["retrieved_contexts"],
            response = output["response"],
            reference = item["reference_answer"]
        )
    )

eval_dataset = EvaluationDataset(samples=samples)

result = evaluate(
    dataset = eval_dataset,
    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm,embeddings=judge_embeddings),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm)
    ]
)

print("\n === RAGAS EVALUATION SCORES ===")
print(result)