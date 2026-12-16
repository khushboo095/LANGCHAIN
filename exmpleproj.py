# from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
# from sklearn.metrics.pairwise import cosine_similarity
# from dotenv import load_dotenv
# import numpy as np
# load_dotenv()
# doc=(
# 'where is taj mahal'
# 'where is the capital of india'
# 'where is the ganga start flowing')
# query='taj mahal'
# emb=NVIDIAEmbeddings(model='nvidia/nemotron-3.5-embed-1b',dimesnsion=300)
# d_e=emb.embed_query(doc)
# q_e=emb.embed_query(query)


# score=cosine_similarity(d_e,q_e)
# i,s=sorted(list(enumerate(score))),key=lambda x:x[-1]





from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import numpy as np

load_dotenv()

doc = [
    'where is taj mahal',
    'where is the capital of india',
    'where does the ganga start flowing'
]

query = 'taj mahal'

# Initialize embedding model
emb = NVIDIAEmbeddings(
    model='nvidia/nemotron-3.5-embed-1b'
)

# Generate document embeddings
d_e = emb.embed_documents(doc)

# Generate query embedding
q_e = emb.embed_query(query)

# Calculate cosine similarity
score = cosine_similarity([q_e], d_e)

# Sort documents by similarity score
i, s = sorted(
    enumerate(score[0]),
    key=lambda x: x[-1],
    reverse=True
)[0]

print("Most relevant document:", doc[i])
print("Similarity score:", s)
