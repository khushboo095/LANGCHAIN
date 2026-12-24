# from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnableSequence,RunnableBranch,RunnablePassthrough



# load_dotenv()

# model = ChatNVIDIA(
#     model="nvidia/nemotron-3.5-lightning-30b-a3b",
#     temperature=0.2,
#     max_completion_tokens=2048,
# )
# parser = StrOutputParser()
# temp1=PromptTemplate(
#     template='write a detailed report on{topic}',
#     input_variables=['topic']
# )

# temp2=PromptTemplate(
#     template='write a summary  report on{text}',
#     input_variables=['text'])

# report_gen_chain = temp1 | model | parser

# branch_chain = RunnableBranch(
#     (lambda x: len(x.split())>300, temp2 | model | parser),
#     RunnablePassthrough()
# )

# final_chain = RunnableSequence(report_gen_chain, branch_chain)


# print(final_chain.invoke({'topic':'AI'}))



from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

load_dotenv()

model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)

parser = StrOutputParser()

temp1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

temp2 = PromptTemplate(
    template='Write a summary report on the following text:\n{text}',
    input_variables=['text']
)

report_gen_chain = temp1 | model | parser

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, temp2 | model | parser),
    RunnablePassthrough()
)

final_chain = report_gen_chain | branch_chain

print(final_chain.invoke({'topic': 'AI'}))
