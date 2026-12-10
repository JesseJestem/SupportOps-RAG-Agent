import tiktoken


def get_encoding(
    model: str = "text-embedding-3-small",
) -> tiktoken.Encoding:
    return tiktoken.encoding_for_model(model)


def count_tokens(
    text: str,
    model: str = "text-embedding-3-small",
) -> int:
    encoding = get_encoding(model)
    tokens = encoding.encode_ordinary(text)

    return len(tokens)
