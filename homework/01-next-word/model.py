from collections import defaultdict


class TestLLM:
    def __init__(self):
        self.ngram_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.train_data: list[str] = []
    def train(self, data):
        for sentence in data:
            words = sentence.split()
            pair_count = len(words) - 1

            for i in range(pair_count):
                self.ngram_counts[words[i]][words[i + 1]] += 1
                

    def predict_next_word(self, start_word: str) -> str:
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."

        next_words: defaultdict[str, int] = self.ngram_counts[start_word]

        if not next_words:
            return "Нет данных для предсказания."

        most_frequent: str = max(next_words, key=next_words.get)

        return most_frequent


data: list[str] = [
    "кот спит на диване",
    "кот ест рыбу",
    "кот играет с мячом",
    "кот спит на окне",
    "кот гуляет по улице",
    "кот ест молоко",
    "кот играет с мышкой",
    "кот спит в коробке",
    "кот смотрит в окно",
    "кот гуляет в парке"
]

test_llm_model: TestLLM = TestLLM()

# Этот метод обучения необходимо реализовать
test_llm_model.train(data)

test_word: str = "кот"
prediction_word: str = test_llm_model.predict_next_word(test_word)

print(f"Входное слово: '{test_word}'")
print(f"Предсказанное следующее слово: '{prediction_word}'")
