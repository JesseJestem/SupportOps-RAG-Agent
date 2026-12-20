from supportops.bootstrap import build_chat_service
from supportops.config import AppConfig
from supportops.schemas import ChatRequest


def main() -> None:
    config = AppConfig()

    questions = [
        "How can I reset my password?",
        "What is the refund policy?",
        "How can I enable two-factor authentication?",
        "What is the capital of France?",
    ]

    with build_chat_service(config) as service:
        for question in questions:
            request = ChatRequest(
                message=question,
                top_k=5,
            )

            print("=" * 70)
            print(f"Question: {question}")
            print()

            response = service.generate_answer(request)

            print(f"Answer: {response.answer}")
            print()

            print("Sources:")

            for source in response.sources:
                print(f"  - {source}")

            print()


if __name__ == "__main__":
    main()
