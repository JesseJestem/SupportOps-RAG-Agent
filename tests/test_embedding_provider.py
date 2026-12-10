from supportops.embeddings.provider import EmbeddingProvider


class FakeEmbeddingProvider:
    @property
    def model(self) -> str:
        return "fake-embedding-model"

    @property
    def dimensions(self) -> int:
        return 3

    def embed_text(self, text: str) -> list[float]:
        return [
            float(len(text)),
            float(sum(ord(char) for char in text)),
            float(len(text.split())),
        ]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


def test_provider_contract() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    assert provider.model == "fake-embedding-model"
    assert provider.dimensions == 3

    vector = provider.embed_text("abc")

    assert vector == [3.0, 294.0, 1.0]


def test_embedding_dimensions() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    texts = [
        "Refund policy",
        "Reset password",
        "日本語",
    ]

    vectors = provider.embed_texts(texts)

    assert len(vectors) == len(texts)

    for vector in vectors:
        assert len(vector) == provider.dimensions
        assert all(isinstance(value, float) for value in vector)


def test_deterministic_embeddings() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider()

    texts = ["Refund", "Password", "Refund"]

    first = provider.embed_texts(texts)
    second = provider.embed_texts(texts)

    assert first == second
    assert first[0] == first[2]
    assert first[0] != first[1]

    assert first == [provider.embed_text(text) for text in texts]
