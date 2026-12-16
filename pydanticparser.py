from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser,PydanticOutputParser
from pydantic import BaseModel,Field


load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
class Person(BaseModel):
    name:str=Field(description='Name of the person')
    age:int=Field(description='Age of the person')
    city:str=Field(description='name of the city')
parser=PydanticOutputParser(pydantic_object=Person)
temp1=PromptTemplate(
    template='give me the name ,city ,age of the fictional person {formate_instruction}',
    input_variables=[],
    partial_variables={'formate_instruction': parser.get_format_instructions()}#additional instruction send to the llm  which was tell by the parser before runtime it fill thats why patial used
)

chain=temp1|model|parser
r=chain.invoke({})
print(r)
