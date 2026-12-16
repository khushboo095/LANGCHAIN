from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)

temp1=PromptTemplate(
    template='write a detailed report on{topic}',
    input_variables=['topic']
)

temp2=PromptTemplate(
    template='write a summary  report on{text}',
    input_variables=['text']
)
parser=StrOutputParser()
chain=temp1|model|parser|temp2|model|parser
result=chain.invoke({'topic':'langchain'})
print(result)


