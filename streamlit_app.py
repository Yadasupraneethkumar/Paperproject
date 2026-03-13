import streamlit as st
import requests


st.title("Research Paper Multi-Agent System")

query = st.text_input(
    "Enter research topic"
)

if st.button("Search"):

    response = requests.get(
        "http://localhost:8000/search",
        params={"query": query}
    )

    data = response.json()

    for paper in data["results"]:

        st.subheader(paper["title"])
        st.write(paper["summary"])