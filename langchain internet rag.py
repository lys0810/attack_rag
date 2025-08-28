# 基于langchain框架实现的RAG渗透路径规划
import json

from langchain.docstore.document import Document
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import WebBaseLoader
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import MessagesPlaceholder
from langchain.chains import create_history_aware_retriever
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from openai import OpenAI

persist_directory = 'langchain_chroma_internet_db_test2'

# 1. 文本向量化并以向量数据库的形式存储到本地磁盘
# 1.1 加载 json 文件到 data 对象中
with open('data/map.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

input = ""
for key,value in data.items():
    for key1,value1 in value.items():
        for tmp in value1:
            input+=tmp
#    print(data)


# 1.2 文本分割
# 创建一个文本分割器，将文本分成 1000 个字符的块，带 200 个字符的重叠
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

# 将加载的文档转换为字符串
documents = [Document(page_content=input)]
# if isinstance(data, (dict, list)):
#     data_str = json.dumps(data, ensure_ascii=False)
# else:
#     data_str = data

# 将加载的文档分割成更小的块
splits = text_splitter.split_documents(documents)

# 提取文本内容
texts = [doc.page_content for doc in splits]


# 模型嵌入
def get_embedding():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return embeddings

# 向量数据库
    # 从文本块生成嵌入，并将嵌入存储在Chroma向量数据库中，同时设置数据库持久化路径。
vectordb = Chroma.from_documents(documents=splits, embedding_function=get_embedding(),persist_directory=persist_directory)

# 将数据库的当前状态写入磁盘，以便在后续重启时加载和使用。
vectordb.persist()

# 检索器
def get_retriever():
    # 使用本地矢量数据库创建矢量数据库实例
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=get_embedding())
    # 处理基于向量数据库的查询回答任务
    return vectorstore.as_retriever()

# 提示模板



# 调LLM
api_key = "sk-4yAB1y9z7CXaYJaJ6f17C1D6A5574e18A9A1E35930Cd0d13"
api_base = "https://blackh1.top/v1"
model="deepseek-v3"
client = OpenAI(api_key=api_key, api_base=api_base)

# 把environment.txt的内容作为prompt喂给大模型

def ask_llm(prompt):
    answer = client.responses.create(
        model=model,
        prompt=prompt
    )
    
    return answer

if __name__=="__main__":
    string="ajdfjfferfmvn"
    output=get_embedding(string)
    print(len(output))