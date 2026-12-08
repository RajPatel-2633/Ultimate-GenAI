import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

SYSTEM_PROMPT = """
You translate a user's food search query into clean JSON filters.
Return ONLY valid JSON with these exact 6 keys:
- "city": string or null (example:"Ahmedabad","Surat","Mumbai")
- "max_price": integer or null
- "dietary_tags": list from ["veg","vegan", "high-protein-veg", "non-veg", "eggitarian"]. If user says "vegetarian" or "pure veg", return ["veg", "vegan", "high-protein-veg"]. Return empty list [] if not mentioned.
- "exclude_words": list of ingredients to exclude (example: ["paneer", "soya"]). Return empty list [] if none.
- "positive_query": clean food craving without city, budget, or "without" words.
- "keywords": important food words joined with OR (example: "spicy OR paneer OR gravy").
"""

def rewrite_query(user_query):
    response = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages =[
            {"role":"system","content":SYSTEM_PROMPT},
            {"role":"user","content":user_query}
        ],
        response_format={"type":"json_object"},
        temperature=0
    )
    return json.loads(response.choices[0].message.content)

if __name__=="__main__":
    sample = "Spicy veg gravy dish in Ahmedabad under 350 without mushrooms"
    print(json.dumps(rewrite_query(sample),indent=2))

