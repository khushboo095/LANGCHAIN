from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import  RunnableSequence, RunnableParallel, RunnablePassthrough




load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)
parser = StrOutputParser()
temp1=PromptTemplate(
    template='write a joke on{topic}',
    input_variables=['topic']
)

temp2=PromptTemplate(
    template='write a explaination on{topic}',
    input_variables=['topic'])


chain = RunnableSequence(temp1, model, parser)
parachain=RunnableParallel(
    {
        'joke':RunnablePassthrough(),
        'explaination':RunnableSequence(temp2,model,parser)
    
    }
)
finchin=RunnableSequence(chain,parachain)
print(finchin.invoke({'topic':'hate'}))