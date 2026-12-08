# Alpha AI

A lightweight RAG (Retrieval-Augmented Generation) bot I built for K–12 STEM classes. Standard chatbots tend to drift off-topic or pull random facts from the internet that don't match what we're actually covering in class. This project indexes my lesson PDFs directly so students can ask questions and get answers strictly grounded in that day's curriculum.

How It Works

Sentence-Window Retrieval: Instead of chopping PDFs into big, clunky chunks, it splits the text into single sentences (SentenceWindowNodeParser) for accurate vector matching, then grabs the 3 sentences around the match (MetadataReplacementPostProcessor) so the model has enough context to give a complete answer.

Local Embeddings: Uses BAAI/bge-small-en-v1.5 locally so I don't have to pay for or wait on external API calls just to index a lesson.

Saved Index on Disk: Saves the vector index to ./sentence_index on the first run so it loads immediately the next time I run the script.

Classroom Guardrails: Uses a custom prompt template with gpt-4o-mini (temperature=0.1) to keep the bot focused on three things:

Only answer using the uploaded lesson PDF (if it's not in the lesson, say so).

Keep explanations clear and at a middle-school reading level.

End every answer with a quick follow-up question to check if the student actually understood it.

Setup

# 1. Create a virtual environment using Python 3.12
python3.12 -m venv venv

# 2. Activate it
source venv/bin/activate

# 3. Install dependencies inside the new environment
pip install -r requirements.txt


Add your OpenAI API key to your terminal session before running:

export OPENAI_API_KEY="your-openai-api-key"


Running It

Drop your curriculum PDF into the root folder (right now it points to 2c Microscopic Worlds Explore & Discover.pdf) and run:

python rag_check.py


On the first run, it parses the PDF and saves the ./sentence_index folder. Every run after that loads the saved index and opens a terminal prompt where you can ask questions (type exit or quit to stop).



