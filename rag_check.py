import warnings
warnings.filterwarnings('ignore')


import os
import openai
import numpy as np
from trulens_eval import Tru
from llama_index.core import (
    SimpleDirectoryReader, 
    Document, 
    VectorStoreIndex, 
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.llms.openai import OpenAI
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.prompts import PromptTemplate
# import nest_asyncio
# from trulens_eval import OpenAI as fOpenAI
# from trulens_eval import Feedback
# TruLlama
# from trulens_eval.feedback import Groundedness


tru = Tru()
tru.reset_database()

documents = SimpleDirectoryReader(
    input_files=["./2c Microscopic Worlds Explore & Discover.pdf"]
).load_data()

print("start")
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])

document = Document(text="\n\n".\
                    join([doc.text for doc in documents]))

# create the sentence window node parser w/ default settings
node_parser = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text",
)


llm = OpenAI(model="gpt-4o-mini", temperature=0.1)

Settings.llm = llm
Settings.embed_model = "local:BAAI/bge-small-en-v1.5"
Settings.node_parser = node_parser

# 2. Load or Build the Vector Index
PERSIST_DIR = "./sentence_index"

if not os.path.exists(PERSIST_DIR):
    print("Building new vector index from PDF...")
    documents = SimpleDirectoryReader(
        input_files=["./2c Microscopic Worlds Explore & Discover.pdf"]
    ).load_data()
    
    document = Document(text="\n\n".join([doc.text for doc in documents]))
    
    sentence_index = VectorStoreIndex.from_documents([document])
    sentence_index.storage_context.persist(persist_dir=PERSIST_DIR)
    print("Index saved to disk!")
else:
    print("Loading existing vector index from disk...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    sentence_index = load_index_from_storage(storage_context)

sentence_index.storage_context.persist(persist_dir="./sentence_index")

# 3. Set up Sentence Window Post-Processor & Teacher Persona Prompt
postproc = MetadataReplacementPostProcessor(target_metadata_key="window")

teacher_prompt_tmpl = (
    "You are a helpful, encouraging K-12 science teacher. "
    "Use ONLY the curriculum context provided below to answer the student's question. "
    "Explain concepts clearly at a middle school reading level, and end with one quick check-for-understanding question. "
    "If the answer is not in the provided curriculum, say you do not see that in today's lesson materials.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Student Question: {query_str}\n"
    "Teacher Response: "
)
teacher_prompt = PromptTemplate(teacher_prompt_tmpl)

# 4. Create the Query Engine
query_engine = sentence_index.as_query_engine(
    similarity_top_k=3,
    node_postprocessors=[postproc],
    text_qa_template=teacher_prompt,
)

# 5. Run the Interactive Teacher Bot Loop
print("\nTeacher AI Bot is ready! Type 'exit' to quit.\n")
while True:
    user_question = input("Ask a question about Microscopic Worlds: ")
    if user_question.strip().lower() in ["exit", "quit"]:
        break
    if not user_question.strip():
        continue
        
    response = query_engine.query(user_question)
    print("\nTeacher Bot:", response, "\n")

# TDB - add RAG vaildations 
# nest_asyncio.apply()

# provider = fOpenAI()

# f_qa_relevance = Feedback(
#     provider.relevance_with_cot_reasons,
#     name="Answer Relevance"
# ).on_input_output()

# context_selection = TruLlama.select_source_nodes().node.text

# f_qs_relevance = (
#     Feedback(provider.qs_relevance_with_cot_reasons,
#              name="Context Relevance")
#     .on_input()
#     .on(context_selection)
#     .aggregate(np.mean)
# )

# grounded = Groundedness(groundedness_provider=provider)

# f_groundedness = (
#     Feedback(grounded.groundedness_measure_with_cot_reasons,
#              name="Groundedness"
#             )
#     .on(context_selection)
#     .on_output()
#     .aggregate(grounded.grounded_statements_aggregator)
# )