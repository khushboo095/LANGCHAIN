from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import os
load_dotenv()


api_key = os.getenv("")
llm=HuggingFaceEndpoint(
    model='LiquidAI/LFM3-1.7B',
    task='text-generation'
)
model=ChatHuggingFace(llm=llm)
result=model.invoke("what is lanchain")
print(result)