# Why RAG exists

A language model answers from what it learned during training. It does not know your private documents, and it can state a wrong fact in a confident tone. Such a mistake is called a hallucination.

RAG stands for retrieval-augmented generation. Before the model answers, the program finds relevant passages and adds them to the prompt. The model then writes its answer from those passages.

# Chunking

A long document is first cut into small pieces called chunks. A chunk that is too large mixes several ideas, so the search becomes less precise. A chunk that is too small loses the context that gives a sentence its meaning.

Each chunk should keep its location, such as a page number or a time in a video. Without the location, the program cannot show where an answer came from.

# Embeddings

An embedding is a list of numbers that represents the meaning of a text. Two texts with a similar meaning get vectors that point in a similar direction, even when they use different words.

The chunks are embedded once, when the document is added. The question is embedded each time the learner asks. The same embedding model must be used for both, because vectors from different models cannot be compared.

# Retrieval

Cosine similarity measures the angle between two vectors. The chunks with the highest similarity to the question are sent to the model. This small group is often called the top k.

Retrieval always returns the closest chunks, even when none of them contains the answer. For this reason the model needs permission to say that the answer was not found.

# Checking the answer

A citation written by the model is only text, so it can also be invented. A program can compare the quoted words with the original chunk. If the words are not there, the citation is rejected.

A quote check proves that the words exist in the source. It does not prove that the answer interprets them correctly, so a person should still read the source for important decisions.

# Agents

A chatbot returns text. An agent can also choose actions by calling tools that the program offers, look at the results and decide what to do next.

An agent needs limits. A maximum number of steps stops endless loops, and code should validate every result before it is saved.
