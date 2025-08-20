from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpoint,ChatHuggingFace
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import streamlit as st
import os 
from PIL import Image

load_dotenv()
#streamlit

st.set_page_config("Webbase Question/Answering System",layout="centered")
page=st.sidebar.radio("Select one between the two:",["Intro","Question-Answering System"])
if page=="Intro":
    st.header("Question-Answering Sysem about BERT")
    image=Image.open("C:\\Users\\Dell\\Downloads\\BERT.png")
    st.image(image,use_container_width=True)
elif page=="Question-Answering System":
    #document loader
    url=["https://jalammar.github.io/illustrated-bert/"]
    loader=WebBaseLoader(url)

    docs=loader.load()

#text splitter
    text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20)
    chunks=text_splitter.split_documents(docs)

#embedding
    embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#vector base
    vector_base=Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    collection_name="my_collections")

#retriever
    retriever=vector_base.as_retriever()

#model
    llm1=HuggingFaceEndpoint(repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",task="text-generation",model_kwargs={"api_key":os.getenv("HUGGINGFACE_API_TOKEN")})
    model=ChatHuggingFace(llm=llm1) 

    st.title("Question-Answer System about LLM BERT")
    user_input=st.text_input("Enter your Question")
    if st.button("Answer:"):
        if user_input=="":
            st.warning("Please add Question")
        else:
            with st.spinner("Thinking..."):
                retriever_qa=RetrievalQA.from_chain_type(
                llm=model,
                retriever=retriever,
                return_source_documents=True)
                output=retriever_qa.invoke(user_input)
                st.success("Response")
                st.write("Result:",output["result"])


        
        