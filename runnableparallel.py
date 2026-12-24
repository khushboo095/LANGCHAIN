
# from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnableSequence, RunnableParallel


# load_dotenv()

# model = ChatNVIDIA(
#     model="nvidia/nemotron-3.5-lightning-30b-a3b",
#     temperature=0.2,
#     max_completion_tokens=512,
  
# )

# parser = StrOutputParser()

# temp1 = PromptTemplate(
#     template='Generate a tweet about {topic}',
#     input_variables=['topic']
# )

# temp2 = PromptTemplate(
#     template='Generate a LinkedIn post about {topic}',
#     input_variables=['topic']
# )

# parallel_chain = RunnableParallel({
#     'tweet': RunnableSequence(temp1, model, parser),
#     'linkedin': RunnableSequence(temp2, model, parser)
# })

# r=parallel_chain.invoke({'topic': 'AI'})
# print(r['tweet'])




from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

# Initialize NVIDIA model
model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
   
)

# Output parser
parser = StrOutputParser()

# Tweet prompt
temp1 = PromptTemplate(
    template="Generate a short tweet about {topic}",
    input_variables=["topic"]
)

# LinkedIn prompt
temp2 = PromptTemplate(
    template="Generate a LinkedIn post about {topic}",
    input_variables=["topic"]
)

# Create individual chains
tweet_chain = temp1 | model | parser
linkedin_chain = temp2 | model | parser

# Execute both chains simultaneously
parallel_chain = RunnableParallel({
    "tweet": tweet_chain,
    "linkedin": linkedin_chain
})

# Provide input
result = parallel_chain.invoke({"topic": 'science'})

# Display results
print("\nTweet:")
print(result["tweet"])

print("\nLinkedIn Post:")
print(result["linkedin"])
