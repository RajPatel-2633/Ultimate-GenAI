import os
import pytest
from dotenv import load_dotenv
from groq import Groq
from deepeval import assert_test
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, ContextualPrecisionMetric
from ragPharmacy import ask_pharmacy


load_dotenv()

class GroqJudge(DeepEvalBaseLLM):
    def __init__(self,model_name="openai/gpt-oss-120b"):
        self.model_name = model_name
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"])

    def load_model(self):
        return self.client

    def generate(self,prompt:str) -> str:
        res = self.client.chat.completions.create(
            model = self.model_name,
            messages = [{"role":"user","content":prompt}],
            temperature = 0
        )

        return res.choices[0].message.content

    async def a_generate(self,prompt:str)->str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model_name

judge = GroqJudge()

def test_ulcer_safe_otc_faithfulness():
    query = "Over the counter fever and headache relief without NSAIDs or stomach ulcer risk"
    output = ask_pharmacy(query)

    # Hard assertion: zero NSAIDs in retrieved context or final answer
    assert "Ibuprofen" not in output["response"]
    assert "Combiflam" not in output["response"]

    test_case = LLMTestCase(
        input=output["user_input"],
        actual_output=output["response"],
        expected_output="Calpol 500 (Paracetamol 500mg) is an over-the-counter pain and fever reliever safe for stomach ulcers without NSAIDs.",
        retrieval_context=output["retrieved_contexts"]
    )

    faithfulness = FaithfulnessMetric(threshold=0.8, model=judge, include_reason=True)
    precision = ContextualPrecisionMetric(threshold=0.8, model=judge, include_reason=True)

    assert_test(test_case, [faithfulness, precision])
