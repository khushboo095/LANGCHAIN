from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough,RunnableLambda



load_dotenv()


def word_count(text):
    return len(text.split())

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b"
  
   
)
parser = StrOutputParser()
temp1=PromptTemplate(
    template='write a joke on{topic}',
    input_variables=['topic']
)


joke_gen_chain = RunnableSequence(temp1, model, parser)
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'boys'})
print(result)