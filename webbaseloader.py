from langchain_community.document_loaders import WebBaseLoader
from bs4 import BeautifulSoup
url='https://www.geeksforgeeks.org/courses?source=google&medium=cpc&device=c&keyword=geeksforgeeks&matchtype=b&campaignid=20039445781&adgroup=147845288105&gad_source=1&gad_campaignid=20039445781&gbraid=0AAAAAC9yBkD0WAEKRJVJpkfgZgX6A3SEP&gclid=Cj0KCQiAorPZBhDGARIsALE1dIax8mHbIeyIVZL8stVFRFXVnwfBWV5PPaM9PsTCOkp-QPN79AlR9IYaAhj6EALw_wcB'
loader=WebBaseLoader(url)
docs=loader.load()
print(docs)
print(len(docs))