from sentence_transformers import SentenceTransformer

if __package__:
    from .cosine_similarity import calculate_cosine_similarity
else:
    from cosine_similarity import calculate_cosine_similarity


class EmbeddingClient:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        # TODO 1:
        # Load the model and store it in self.model
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self.model = SentenceTransformer(model_name)

    def generate_embedding(
        self,
        text: str
    ) -> list[float]:

        # TODO 2:
        # Validate text is a non-empty string
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        # TODO 3:
        # Generate embedding using self.model.encode()
        embedding = self.model.encode(text)

        # TODO 4:
        # Convert NumPy array into a Python list
        embedding_list = embedding.tolist()

        # TODO 5:
        # Return the embedding
        return embedding_list

    def generate_embeddings(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        # TODO 6:
        # Validate texts is a non-empty list
        if not isinstance(texts, list) or not texts:
            raise ValueError("texts must be a non-empty list.")

        # TODO 7:
        # Validate every element is a non-empty string
        if not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("All elements in texts must be non-empty strings.")

        # TODO 8:
        # Generate embeddings in a single batch
        embeddings = self.model.encode(texts)

        # TODO 9:
        # Convert the result into a nested Python list
        return embeddings.tolist()


if __name__ == "__main__":

    client = EmbeddingClient()

    sentences = [
        "Where is my order?",
        "Track my shipment.",
        "I want to cancel my order.",
        "What is the weather today?"
    ]

    # TODO 10:
    # Generate embeddings for all sentences
    embeddings = client.generate_embeddings(sentences)

    # TODO 11:
    # Print the number of embeddings
    print(f"Number of embeddings: {len(embeddings)}")

    # TODO 12:
    # Print the dimensions of the first embedding
    print(f"Embedding dimensions: {len(embeddings[0])}")

    # TODO 13:
    # Compare sentence 1 with sentence 2
    sim_1_2 = calculate_cosine_similarity(embeddings[0], embeddings[1])

    # TODO 14:
    # Compare sentence 1 with sentence 3
    sim_1_3 = calculate_cosine_similarity(embeddings[0], embeddings[2])

    # TODO 15:
    # Compare sentence 1 with sentence 4
    sim_1_4 = calculate_cosine_similarity(embeddings[0], embeddings[3])

    # TODO 16:
    # Print all three similarity scores
    print(f"Similarity (Order vs Track): {sim_1_2:.4f}")
    print(f"Similarity (Order vs Cancel): {sim_1_3:.4f}")
    print(f"Similarity (Order vs Weather): {sim_1_4:.4f}")
