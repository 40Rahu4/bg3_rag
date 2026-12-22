import json
import os

import numpy as np

from build_index import connect, embed


INSTRUCTION = (
    "You are an assistant for Baldur's Gate 3 Honour Mode. "
    "Answer in Russian using 1-3 sentences. "
    "Answer only about the boss mentioned in the question. "
    "Ignore sources about other bosses. "
    "If sources are provided, use only relevant information "
    "and cite the source ID. "
    "If information is missing, admit it."
)


def search(records, question_vector):
    results = []
    question_length = np.linalg.norm(question_vector)
    for record in records:
        vector = record["embedding"]
        length = np.linalg.norm(vector)
        if length == 0 or len(vector) != len(question_vector):
            raise ValueError("Проверь модель и пересобери индекс")
        score = np.dot(question_vector, vector) / (question_length * length)
        results.append((score, record))

    results.sort(key=lambda pair: pair[0], reverse=True)
    return results[:3]


def answer(client, prompt):
    response = client.responses.create(
        model=os.environ["LLM_MODEL"],
        input=INSTRUCTION + "\n\n" + prompt,
        max_output_tokens=250,
        temperature=0.1
    )
    return response.output_text


def main():
    client = connect()
    with open("index.json", encoding="utf-8") as file:
        records = json.load(file)

    question = input("Вопрос: ").strip()
    if not question:
        raise SystemExit("Введи непустой вопрос")
    vector = embed(client, question, os.getenv("QUERY_PREFIX", ""))
    top = search(records, vector)

    fragments = []
    for score, record in top:
        print(f'{record["id"]}  {score:.3f}  {record["source"]}')
        fragments.append(
            f'[{record["id"]}] {record["text_ru"]}\nOriginal: {record["text"]}'
        )

    prompt = "Question: " + question
    context = "\n\n".join(fragments)
    rag_prompt = "Sources:\n" + context + "\n\n" + prompt
    print("\nЗапрос с RAG:\n", rag_prompt)
    print("\nС RAG:\n", answer(client, rag_prompt))
    print("\nБез RAG:\n", answer(client, prompt))


if __name__ == "__main__":
    main()
