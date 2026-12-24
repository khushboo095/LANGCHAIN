from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence



load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
parser = StrOutputParser()
temp1=PromptTemplate(
    template='write a detailed report on{topic}',
    input_variables=['topic']
)

temp2=PromptTemplate(
    template='write a summary  report on{text}',
    input_variables=['text'])


chain = RunnableSequence(temp1, model, parser, temp2, model, parser)

print(chain.invoke({'topic':'AI'}))