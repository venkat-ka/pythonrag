from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load PDF
loader = PyPDFLoader("data/company_policy.pdf")
docs = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs)

print(f"Loaded {len(docs)} pages")
print(f"Created {len(chunks)} chunks")

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Store in Chroma DB
db = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./vectordb"
)

db.persist()

print("✅ Ingestion complete. Vector DB created in ./vectordb")
