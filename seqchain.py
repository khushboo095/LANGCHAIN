from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()
prompt=PromptTemplate(
    template='Generate a detailed 15 line  report {topic}',
    input_variables=['topic'])
prompt2=PromptTemplate(
    template='Generate 10 line summary {text}',
    input_variable=['txt']
)

model=ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
parser=StrOutputParser()

chain=prompt|model|parser|prompt2|model|parser

result=chain.invoke({'topic':'education in india'})
print(result)
chain.get_graph().print_ascii()