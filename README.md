# 🔟 Top 10 Text Splitting Techniques in LangChain (2025)

Text splitting is a fundamental step in **Retrieval-Augmented Generation (RAG)** and **document processing pipelines**.  
Below are the **10 most popular and effective text splitting techniques** used in LangChain today — each optimized for different document types and AI model use cases.

---

## 🏆 Top 10 Techniques

| Rank | Technique | Description | Best Use Case |
|------|------------|--------------|----------------|
| 1️⃣ | **RecursiveCharacterTextSplitter** | Splits text hierarchically (paragraph → sentence → word) to preserve meaning. | General-purpose text (most common for RAG, QA). |
| 2️⃣ | **TokenTextSplitter** | Splits text based on token count using model encodings (e.g., GPT, Gemini). | When working with models having token limits. |
| 3️⃣ | **CharacterTextSplitter** | Simple fixed-length chunks by character count. | For uniform chunking or pre-processing. |
| 4️⃣ | **MarkdownHeaderTextSplitter** | Splits Markdown documents by headers (#, ##, ###). | Technical docs, blogs, notebooks. |
| 5️⃣ | **HTMLHeaderTextSplitter** | Parses HTML and splits text by HTML tag hierarchy. | Websites, blog scraping, HTML content. |
| 6️⃣ | **NLTKTextSplitter / SpacyTextSplitter** | Uses NLP libraries to split by sentences or linguistic structure. | Natural language text requiring precise sentence-level splitting. |
| 7️⃣ | **SemanticChunker** | Uses embeddings to split text when meaning changes (semantic breakpoints). | Advanced RAG, semantic retrieval, summarization. |
| 8️⃣ | **CodeTextSplitter** | Specialized splitter for programming code — splits by function or class definitions. | Technical repos, code analysis, AI code agents. |
| 9️⃣ | **DocumentSpecificSplitter** | Custom splitters for formats like PDF, CSV, PowerPoint. | Enterprise or document-heavy pipelines. |
| 🔟 | **RecursiveJsonSplitter / JSONSplitter** | Splits JSON data recursively based on keys or schema hierarchy. | Structured data (e.g., logs, configs, metadata). |

---

## 🧠 Most Commonly Used (Top 4 in Industry)

1. 🥇 **RecursiveCharacterTextSplitter** → Default in LangChain (used in 90% of RAG pipelines)  
2. ⚙️ **TokenTextSplitter** → Used with OpenAI, Gemini, or Claude APIs  
3. 📚 **MarkdownHeaderTextSplitter** → Ideal for Notion, GitHub, and technical docs  
4. 🧩 **SemanticChunker** → For high-quality retrieval and topic-aware chunking  

---

## 💻 Example Code for All 10 Splitters

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
    NLTKTextSplitter,
    SpacyTextSplitter,
    SemanticChunker,
    CodeTextSplitter,
)
from langchain.embeddings import OpenAIEmbeddings
import json

text = "Your sample document text goes here..."

# 1. RecursiveCharacterTextSplitter
recursive = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks1 = recursive.split_text(text)

# 2. TokenTextSplitter
token_splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=10)
chunks2 = token_splitter.split_text(text)

# 3. CharacterTextSplitter
char_splitter = CharacterTextSplitter(separator="\n", chunk_size=300, chunk_overlap=30)
chunks3 = char_splitter.split_text(text)

# 4. MarkdownHeaderTextSplitter
markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=["#", "##", "###"])
chunks4 = markdown_splitter.split_text("# Title\n## Subsection\nContent here.")

# 5. HTMLHeaderTextSplitter
html_splitter = HTMLHeaderTextSplitter(headers_to_split_on=["h1", "h2", "h3"])
chunks5 = html_splitter.split_text("<h1>Main</h1><p>Paragraph</p><h2>Sub</h2>")

# 6. NLTKTextSplitter
nltk_splitter = NLTKTextSplitter(chunk_size=200)
chunks6 = nltk_splitter.split_text(text)

# 7. SpacyTextSplitter
spacy_splitter = SpacyTextSplitter(chunk_size=200)
chunks7 = spacy_splitter.split_text(text)

# 8. SemanticChunker
embeddings = OpenAIEmbeddings()
semantic_splitter = SemanticChunker(embeddings)
chunks8 = semantic_splitter.create_documents([text])

# 9. CodeTextSplitter
code_text = "def func():\n    print('Hello')\nclass MyClass:\n    pass"
code_splitter = CodeTextSplitter(language="python")
chunks9 = code_splitter.split_text(code_text)

# 10. JSONSplitter (custom logic)
json_data = json.dumps({"user": {"name": "Vyomesh", "age": 22, "skills": ["AI", "ML"]}})
json_splitter = RecursiveCharacterTextSplitter(chunk_size=100)
chunks10 = json_splitter.split_text(json_data)
