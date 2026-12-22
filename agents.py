import os
import zipfile
import requests
import gdown
import streamlit as st
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

CHROMA_DIR = "chroma_db"
GDRIVE_FILE_ID = "1MTg3xhC4nHKRhVeNQ-mnErn_4kgh5OeG"

@st.cache_resource
def get_retriever():
    if not os.path.exists(CHROMA_DIR):
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, "chroma_db.zip", quiet=False)
        with zipfile.ZipFile("chroma_db.zip", "r") as z:
            z.extractall(".")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": 4})

retriever = get_retriever()

@tool
def search_gale_encyclopedia(query: str) -> str:
    """Search the Gale Encyclopedia of Medicine PDF for diseases, symptoms, and treatments."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant entries found in the Gale Encyclopedia."
    return "\n\n---\n\n".join(
        f"[Page {d.metadata.get('page', 'N/A')}]: {d.page_content}" for d in docs
    )

@tool
def check_openfda_drug_label(drug_name: str) -> str:
    """Query the free OpenFDA API for official drug warnings, indications, and side effects."""
    url = f"https://api.fda.gov/drug/label.json?search=openfda.brand_name:{drug_name}+openfda.generic_name:{drug_name}&limit=1"
    try:
        res = requests.get(url, timeout=10)
        if res.status_code != 200:
            return f"No OpenFDA label found for '{drug_name}'."
        data = res.json()["results"][0]
        warnings = data.get("warnings", ["No specific warnings listed."])[0][:600]
        indications = data.get("indications_and_usage", ["Not specified."])[0][:600]
        return f"Drug: {drug_name}\nIndications: {indications}\nWarnings: {warnings}"
    except Exception as e:
        return f"OpenFDA lookup failed: {e}"

@tool
def search_pubmed_research(medical_query: str) -> str:
    """Search PubMed via NCBI E-Utilities API for recent peer-reviewed medical studies."""
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "pubmed", "term": medical_query, "retmax": 3, "retmode": "json"}
    try:
        r = requests.get(base_url, params=params, timeout=10)
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return "No recent PubMed articles found."
        summary_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        s = requests.get(summary_url, params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"}, timeout=10)
        results = s.json().get("result", {})
        articles = [
            f"- {results.get(p, {}).get('title', 'Untitled')} ({results.get(p, {}).get('pubdate', 'N/A')}) [PMID: {p}]"
            for p in ids
        ]
        return "Recent PubMed Studies:\n" + "\n".join(articles)
    except Exception as e:
        return f"PubMed lookup failed: {e}"

TOOLS = [search_gale_encyclopedia, check_openfda_drug_label, search_pubmed_research]

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    mode: str

def medical_agent_node(state: AgentState):
    api_key = st.secrets["GROQ_API_KEY"]
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, api_key=api_key)
    llm_with_tools = llm.bind_tools(TOOLS)

    mode = state.get("mode", "Layman / Patient")
    if mode == "Doctor / Clinician":
        sys_prompt = (
            "You are a clinical decision-support multi-agent AI assisting a physician. "
            "Use technical medical terminology, provide differential diagnosis considerations, "
            "verify medications with check_openfda_drug_label, cite Gale Encyclopedia pages via "
            "search_gale_encyclopedia, and fetch recent evidence with search_pubmed_research."
        )
    else:
        sys_prompt = (
            "You are a compassionate medical AI assistant helping a layman/patient understand symptoms. "
            "Use clear, simple, jargon-free language. Always search the Gale Encyclopedia first using "
            "search_gale_encyclopedia, check drug safety with check_openfda_drug_label if medications are "
            "mentioned, advise when to seek urgent care, and include a clear disclaimer that you are not a doctor."
        )

    messages = [SystemMessage(content=sys_prompt)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", medical_agent_node)
    workflow.add_node("tools", ToolNode(TOOLS))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")
    return workflow.compile()

medical_graph = build_graph()
