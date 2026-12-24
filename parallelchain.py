# from langchain_nvidia_ai_endpoints import ChatNVIDIA
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# # from langchain.schema.runnable import RunnableParallel
# from langchain_core.runnables import RunnableParallel



# load_dotenv()
# prompt1=PromptTemplate(
#     template='Generate a simple notes from the text{text}',
#     input_variable=['text']
# )
# prompt2=PromptTemplate(
#     template='Generate a quize question from the text{text}',
#     input_variable=['text']
# )
# prompt3=PromptTemplate(
#     template='Merge the notes and quiz together notes->{notes }and quiz->{quiz}',
#     input_variable=['notes','quiz']
# )

# parser=StrOutputParser()


# model1=ChatNVIDIA(
#     model="nvidia/nemotron-3.5-lightning-30b-a3b",
#     temperature=0.2,
#     max_completion_tokens=2048,
# )

# model2=ChatNVIDIA(
#     model="nvidia/nemotron-3.5-lightning-30b-a3b",
#     temperature=0.2,
#     max_completion_tokens=2048,
# )

# parall=RunnableParallel(
#     {
#         'notes':prompt1|model1|parser,
#         'quiz':prompt2|model2|parser
#     }
# )
# seq=prompt3|model1|parser
# chain=parall|seq
# text=''' LANGCHAIN: A COMPLETE KNOWLEDGE DOCUMENT

# ## 1. Introduction to LangChain

# LangChain is an open-source Python framework used to develop applications powered by Large Language Models (LLMs).

# It helps developers connect language models with external data, APIs, databases, documents and other tools.

# Normally, an LLM generates answers based on the information it learned during training. However, it may not know about private company documents, recently updated information or a user's personal database.

# LangChain helps solve this problem by connecting LLMs with external sources of information.

# For example:
# - Building AI-powered chatbots.
# - Creating PDF question-answering applications.
# - Developing AI research assistants.
# - Searching documents using semantic similarity.
# - Connecting AI models with databases.
# - Creating intelligent agents.

# ## 2. What is an LLM?

# LLM stands for Large Language Model.

# An LLM is an artificial intelligence model trained on large amounts of text data. It understands patterns in language and generates human-like responses.

# Examples include:
# - GPT models by OpenAI.
# - Claude by Anthropic.
# - Gemini by Google.
# - Llama by Meta.
# - NVIDIA Nemotron models.

# LLMs are commonly used for text generation, summarization, translation, coding, reasoning and question answering.

# ## 3. Important Components of LangChain

# ### A. Language Models

# Language models are responsible for generating responses based on user instructions.

# LangChain provides a common interface to connect different model providers.

# Examples:
# - ChatNVIDIA
# - ChatOpenAI
# - ChatGoogleGenerativeAI

# ### B. Prompt Templates

# A prompt is an instruction or question given to an AI model.

# A PromptTemplate allows developers to create reusable prompts with dynamic variables.

# Example:

# from langchain_core.prompts import PromptTemplate

# prompt = PromptTemplate(
#     template="Explain {topic} in simple words.",
#     input_variables=["topic"]
# )

# result = prompt.invoke({"topic": "Machine Learning"})

# Here, {topic} is a variable. Its value can change depending on user input.

# ### C. Output Parsers

# An output parser converts the model's response into a required format.

# For example, StrOutputParser converts the model output into a normal string.

# Example:

# from langchain_core.output_parsers import StrOutputParser

# parser = StrOutputParser()

# It is useful when we want clean text output instead of a complex message object.

# ### D. Chains

# A chain connects multiple components so that the output of one component becomes the input of another.

# For example:

# Prompt Template → Language Model → Output Parser

# Example:

# chain = prompt | llm | StrOutputParser()

# result = chain.invoke({"topic": "Cricket"})

# The pipe symbol connects the components.

# This approach is called LangChain Expression Language (LCEL).

# ## 4. Document Loaders

# Document loaders are used to load information from different sources into a LangChain application.

# Documents can come from:
# - PDF files.
# - Text files.
# - Word documents.
# - Websites.
# - CSV files.
# - Databases.

# A loaded document generally contains two important parts:

# 1. Page Content: The actual text or information.
# 2. Metadata: Additional information such as the document source or page number.

# For example, a PDF loader can extract the text from a PDF file so that an AI application can process it.

# ## 5. Text Splitters

# Large documents can contain thousands of words. Sending an entire document to an LLM may be inefficient or exceed its context limit.

# Text splitters divide large documents into smaller pieces called chunks.

# For example:

# Original document:
# "LangChain is a framework. It connects language models with external tools. It supports document processing."

# After splitting:

# Chunk 1: LangChain is a framework.

# Chunk 2: It connects language models with external tools.

# Chunk 3: It supports document processing.

# Important parameters:

# - Chunk Size: Maximum size of each text chunk.
# - Chunk Overlap: Number of characters repeated between neighboring chunks.

# Overlap helps preserve context between chunks.

# ## 6. Embeddings

# Embeddings are numerical representations of text.

# An embedding model converts words, sentences or paragraphs into lists of numbers called vectors.

# For example:

# "Cricket is a popular sport."

# The embedding model converts this sentence into a numerical vector.

# Why are embeddings useful?

# Computers cannot directly understand the meaning of human language. Embeddings help represent semantic meaning numerically.

# Similar sentences generally have vectors that are close to each other in the embedding space.

# Applications:
# - Semantic search.
# - Recommendation systems.
# - Document retrieval.
# - Question-answering systems.

# ## 7. Cosine Similarity

# Cosine similarity measures how similar two vectors are based on the angle between them.

# It is commonly used to compare text embeddings.

# Its value generally ranges from -1 to 1.

# - 1 means the vectors point in the same direction.
# - 0 means they are perpendicular.
# - -1 means they point in opposite directions.

# Example:

# Document 1: "I love playing cricket."

# Document 2: "Cricket is my favourite sport."

# Document 3: "I enjoy cooking food."

# If a user searches for "cricket", the first two documents are likely to have higher semantic similarity than the third.

# ## 8. Vector Databases

# A vector database stores numerical embeddings and helps retrieve similar vectors efficiently.

# Instead of searching only for exact keywords, it can search for information with similar meanings.

# Examples:
# - FAISS
# - Chroma
# - Pinecone
# - Milvus

# Vector databases are especially useful when working with large collections of documents.

# ## 9. Retrievers

# A retriever finds relevant documents based on a user's query.

# For example:

# User Query: "What is deep learning?"

# The retriever searches the stored document chunks and returns the most relevant information.

# A retriever usually works with a vector store, although other retrieval methods are also possible.

# ## 10. Retrieval-Augmented Generation (RAG)

# RAG stands for Retrieval-Augmented Generation.

# It is a technique that combines information retrieval with text generation.

# The main purpose of RAG is to help an LLM generate answers using relevant external information.

# How RAG works:

# Step 1: Collect documents.

# Step 2: Load documents using document loaders.

# Step 3: Split documents into smaller chunks.

# Step 4: Convert chunks into embeddings.

# Step 5: Store embeddings in a vector database.

# Step 6: Receive a user's question.

# Step 7: Retrieve the most relevant chunks.

# Step 8: Send the retrieved information and question to the LLM.

# Step 9: Generate the final answer.

# Example:

# '''
# result=chain.invoke({'text':text})
# print(result)
# chain.get_graph().print_ascii()




from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate simple notes from the text: {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate quiz questions from the text: {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the notes and quiz together.\nNotes: {notes}\nQuiz: {quiz}',
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

model1 = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)

model2 = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.2,
    max_completion_tokens=2048,
)

parall = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

seq = prompt3 | model1 | parser

chain = parall | seq


text = """
LangChain is an open-source Python framework.
It helps developers build applications using Large Language Models.
It supports prompts, chains, document loaders, embeddings and RAG.
"""


result = chain.invoke({'text': text})
print(result)

chain.get_graph().print_ascii()