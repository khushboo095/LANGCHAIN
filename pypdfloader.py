from langchain_community.document_loaders import PyPDFLoader
loader=PyPDFLoader('/Users/akritipandit/Documents/langchain/Khushboo_Kumari_Resume-2.pdf')
d=loader.load()
print(d)
print(len(d))
