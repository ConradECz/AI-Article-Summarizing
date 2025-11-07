from typing import List
import json
import random
from datetime import datetime, timedelta
from dotenv import load_dotenv
import pandas as pd
import requests

# ✅ LangChain / LangGraph
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent   # ✅ Correct import

# =====================================================
# Load environment variables
# =====================================================
load_dotenv()

# =====================================================
# Helper Tools
# =====================================================

@tool
def write_json(filepath: str, data: dict) -> str:
    """Write a Python dictionary as JSON to a file with pretty formatting."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return f"Successfully wrote JSON data to '{filepath}' ({len(json.dumps(data))} characters)."
    except Exception as e:
        return f"Error writing JSON: {str(e)}"

@tool
def read_json(filepath: str) -> str:
    """Read and return the contents of a JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return json.dumps(data, indent=2)
    except FileNotFoundError:
        return f"Error: File '{filepath}' not found."
    except json.JSONDecodeError as e:
        return f"Error: Invalid JSON in file - {str(e)}"
    except Exception as e:
        return f"Error reading JSON: {str(e)}"

@tool
def generate_sample_users(
        first_names: List[str],
        last_names: List[str],
        domains: List[str],
        min_age: int,
        max_age: int
) -> dict:
    """Generate sample user data for testing."""
    if not first_names:
        return {"error": "first_names list cannot be empty"}
    if not last_names:
        return {"error": "last_names list cannot be empty"}
    if not domains:
        return {"error": "domains list cannot be empty"}
    if min_age > max_age:
        return {"error": f"min_age ({min_age}) cannot be greater than max_age ({max_age})"}

    users = []
    for i, first in enumerate(first_names):
        last = last_names[i % len(last_names)]
        domain = domains[i % len(domains)]
        email = f"{first.lower()}.{last.lower()}@{domain}"
        users.append({
            "id": i + 1,
            "firstName": first,
            "lastName": last,
            "email": email,
            "username": f"{first.lower()}{random.randint(100, 999)}",
            "age": random.randint(min_age, max_age),
            "registeredAt": (datetime.now() - timedelta(days=random.randint(1, 365))).isoformat()
        })
    return {"users": users, "count": len(users)}

TOOLS = [write_json, read_json, generate_sample_users]

# =====================================================
# CrossRef Metadata Fetching
# =====================================================
def fetch_crossref_metadata(doi: str) -> dict:
    """
    Fetch article metadata from CrossRef using a DOI.
    Returns a dictionary with title, authors, abstract, journal, and publication year.
    """
    url = f"https://api.crossref.org/works/{doi}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()["message"]

        title = data.get("title", ["N/A"])[0]
        authors_list = data.get("author", [])
        authors = ", ".join(
            [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in authors_list]
        ) or "N/A"
        abstract = data.get("abstract", "N/A")
        journal = data.get("container-title", ["N/A"])[0]
        year = data.get("issued", {}).get("date-parts", [[None]])[0][0] or "N/A"

        return {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "journal": journal,
            "year": year
        }
    except Exception as e:
        return {"error": f"Failed to fetch metadata: {str(e)}"}

# =====================================================
# LLM + Agent Configuration (GPT-OSS 20B)
# =====================================================
llm = ChatOllama(
    model="gpt-oss:20b",
    temperature=0
)

SEMICOLON_FORMAT_INSTRUCTION = """
You are PaperReviewGen, a scientific reviewer model that produces structured, machine-parseable responses.

Your response must:
1. Contain information about the provided DOI.
2. Answer each requested field in order, separated ONLY by semicolons (;).
3. Never use semicolons inside field content.
4. Never include bullet points, newlines, or commentary.
5. Never include headers or labels — just raw field values.

If a field cannot be determined, write "N/A" in that position.
"""

SYSTEM_MESSAGE = SEMICOLON_FORMAT_INSTRUCTION + "\n\nYou are a helpful assistant generating structured research paper reviews."

# Agent
agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_MESSAGE)

# =====================================================
# Paper Review Prompt Builder with CrossRef
# =====================================================
def build_paper_review_prompt(doi: str) -> str:
    metadata = fetch_crossref_metadata(doi)
    if "error" in metadata:
        paper_info = f"DOI: {doi} (metadata could not be retrieved)"
    else:
        paper_info = (
            f"DOI: {doi}; Title: {metadata['title']}; "
            f"Authors: {metadata['authors']}; Journal: {metadata['journal']}; "
            f"Year: {metadata['year']}; Abstract: {metadata['abstract']}"
        )

    return f"""
You are PaperReviewGen, a scientific reviewer model.
Read and summarize the paper based on the following information:

{paper_info}

⚠️ RESPONSE RULES:
- Return all fields separated ONLY by semicolons (;)
- Never use semicolons inside field content
- Use "N/A" if information is not available
- Output must be ONE SINGLE LINE, no line breaks or extra commentary

Return fields in this exact order:
1. DOI
2. Goals of study
3. Methods – Form & Function of Data
    a. How was the data produced?
    b. What type of sequencing technology was used?
    c. Where was the data retrieved from?
    d. What measures were used to represent the data objects in output data?
    e. What are the characteristics of the source data that are distinct from other gene expression datasets?
4. Methods – Preprocessing
    a. Source data initial state (when retrieved)
    b. Source data final state (when clustered)
    c. What transformations were performed?
    d. What decision or logic were used to filter gene objects?
5. Methods – Clustering
    a. What techniques were used?
    b. Were there any alterations to standard algorithms or other study-derived components?
6. Methods – Validation
    a. What techniques were used to evaluate clustering results?
    b. What comparative perspective was offered in results?
7. Paper Grade
    a. Did the paper demonstrate accurate biological domain knowledge?
    b. Did the paper demonstrate accurate machine learning domain knowledge?
    c. Were the source data choices appropriate?
    d. Were inconsistencies within the paper clarified?
    e. Were there incosistenices with consensus theory?
    f. Were there novel insights?
8. Evidence supporting the grade (brief justification))

Example format:
<DOI>;<Goals>;<Data Form & Function>;<Preprocessing>;<Clustering>;<Validation>;<Paper Grade Summary>;<Evidence>
"""

# =====================================================
# Core Logic
# =====================================================
def run_agent(user_input: str, history: List[BaseMessage]) -> AIMessage:
    try:
        result = agent.invoke(
            {"messages": history + [HumanMessage(content=user_input)]},
            config={"recursion_limit": 50}
        )
        return result["messages"][-1]
    except Exception as e:
        return AIMessage(content=f"Error: {str(e)}")

# =====================================================
# Data Saving & Loading
# =====================================================
def save_paper_review(doi: str, response_str: str, filename="paper_reviews.txt"):
    if ";" not in response_str:
        print(f"⚠️ Warning: Response for {doi} missing semicolons — skipped.")
        return
    with open(filename, "a", encoding="utf-8") as f:
        f.write(response_str.strip() + "\n")

def load_paper_reviews(filename="paper_reviews.txt") -> pd.DataFrame:
    df = pd.read_csv(
        filename,
        sep=";",
        header=None,
        names=[
            "DOI", "Goals of Study", "Form & Function of Data",
            "Preprocessing", "Clustering", "Validation",
            "Paper Grade Summary", "Evidence"
        ],
        dtype=str
    )
    return df

# =====================================================
# Interactive CLI
# =====================================================
if __name__ == "__main__":
    print("=" * 70)
    print("PaperReviewGen - Automated Paper Review Summarizer (GPT-OSS 20B Local)")
    print("=" * 70)
    print("Enter a DOI, and I’ll generate a structured semicolon-separated summary.")
    print("Commands: 'load' to view saved reviews, 'quit' to exit.")
    print("=" * 70)

    history: List[BaseMessage] = []

    while True:
        user_input = input("Enter DOI: ").strip()
        if user_input.lower() in ["quit", "exit", "q", ""]:
            print("Goodbye!")
            break
        elif user_input.lower() == "load":
            df = load_paper_reviews()
            print(df.head())
            continue

        prompt = build_paper_review_prompt(user_input)
        response = run_agent(prompt, history)
            
        # ✅ Pretty multiline print
        print("\nFormatted Response:\n")

        # Split on semicolons
        fields = [f.strip() for f in response.content.split(";")]

        # Optional labels (edit these to match your schema)
        labels = [
            "DOI",
            "Goals of Study",
            "Form & Function of Data",
            "Preprocessing",
            "Clustering",
            "Validation",
            "Paper Grade Summary",
            "Evidence"
        ]

        # Print each field on a separate line
        for i, field in enumerate(fields):
            label = labels[i] if i < len(labels) else f"Field {i+1}"
            print(f"{label}: {field}")

        # Save unmodified string to file
        save_paper_review(user_input, response.content)
        print("\nSaved to paper_reviews.txt\n")

        history += [HumanMessage(content=prompt), response]