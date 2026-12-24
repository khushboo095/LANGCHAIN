from langchain_community.document_loaders import CSVLoader
loader=CSVLoader('/Users/akritipandit/Documents/langchain/aptitude_quiz_dataset_500.csv')
d=loader.load()
print(d)
print(d[0])
print(type(d))