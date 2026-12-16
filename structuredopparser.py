from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema


load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
schema =[
    ResponseSchema(name='fact_1',description='fact1 about the topic '),
    ResponseSchema(name='fact_1',description='fact1 about the topic '),
    ResponseSchema(name='fact_1',description='fact1 about the topic ')


]
parser = StructuredOutputParser.from_response_schemas(schema)
temp1=PromptTemplate(
    template='give me 3 fact about{topic}{formate_instruction}',
    input_variables=[],
    partial_variables={'formate_instruction': parser.get_format_instructions()}#additional instruction send to the llm  which was tell by the parser before runtime it fill thats why patial used
)

chain= temp1|model|parser
result=chain.invoke({'topic':"llm"})
print(result)