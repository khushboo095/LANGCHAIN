
# from dotenv import load_dotenv
# from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# # Load API key
# load_dotenv()

# # Initialize embedding model
# embeddings = NVIDIAEmbeddings(
#     model="nvidia/nemotron-3.5-embed-1b"
# )

# # Generate query embedding
# result = embeddings.embed_query("What is LangChain?")

# print(result)

# print(str(result))
# # print("Embedding length:", len(result))









from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# Load API key
load_dotenv()
doc=(
"what is the capital of delhi"
"wht is langchain "
""
"what is lagchain")
# Initialize embedding model
embeddings = NVIDIAEmbeddings(
    model="nvidia/nemotron-3.5-embed-1b"
)

# Generate query embedding
result = embeddings.embed_query(doc)

print(result)

print(str(result))
# print("Embedding length  
