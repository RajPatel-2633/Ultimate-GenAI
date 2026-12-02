from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")

text = "How does RAG Work. And what is RAG?"

tokens = tokenizer.encode(text)

decoded = tokenizer.decode(tokens)
print(decoded)

print(tokens)
