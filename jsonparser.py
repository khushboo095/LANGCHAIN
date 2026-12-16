from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser


load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
parser=JsonOutputParser()
temp1=PromptTemplate(
    template='give me the name ,city,date ,age of the fictional person {formate_instruction}',
    input_variables=[],
    partial_variables={'formate_instruction': parser.get_format_instructions()}#additional instruction send to the llm  which was tell by the parser before runtime it fill thats why patial used
)
# prompt=temp1.format()
# result=model.invoke(prompt)
# final_result=parser.parse(result.content)
# print(final_result)


chain= temp1|model|parser
result=chain.invoke({})
print(result)