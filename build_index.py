import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


def connect():
    load_dotenv()
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "EMBEDDING_MODEL", "LLM_MODEL"):
        if not os.getenv(name):
            raise SystemExit(f"Заполни {name} в файле .env")
    return OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])


def embed(client, text, prefix):
    response = client.embeddings.create(
        model=os.environ["EMBEDDING_MODEL"],
        input=prefix + text
    )
    vector = response.data[0].embedding
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Модель вернула некорректный вектор")
    return vector


def main():
    client = connect()
    prefix = os.getenv("DOCUMENT_PREFIX", "")
    with open("corpus.json", encoding="utf-8") as file:
        records = json.load(file)

    ids = {record["id"] for record in records}
    if len(ids) != len(records) or len(records) < 3:
        raise ValueError("Нужны минимум три записи с уникальными id")

    for record in records:
        vector = embed(client, record["text_ru"] + "\n" + record["text"], prefix)
        record["embedding"] = vector
        print(record["id"], "Размерность вектора:", len(vector))

    dimensions = {len(record["embedding"]) for record in records}
    if len(dimensions) != 1:
        raise ValueError("Размерности векторов различаются")

    with open("index.json", "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
    print("Записей в индексе:", len(records))


if __name__ == "__main__":
    main()
