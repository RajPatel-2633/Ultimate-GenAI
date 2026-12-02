import tiktoken

text = "Explain how Retrieval Augmented Generation Works"

encoding = tiktoken.get_encoding("cl100k_base")
tokens = encoding.encode(text)
count = len(tokens)
decoded = encoding.decode(tokens)

print("Tokens: ",tokens)
print("Count:",count)
print("After Decoding:",decoded)