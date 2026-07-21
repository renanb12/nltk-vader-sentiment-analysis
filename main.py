from nltk.sentiment.vader import SentimentIntensityAnalyzer


def classify_sentiment(compound: float) -> str:
    """Transforma o valor compound em uma classificação textual."""
    if compound >= 0.05:
        return "Positivo"

    if compound <= -0.05:
        return "Negativo"

    return "Neutro"


def analyze_text(
    analyzer: SentimentIntensityAnalyzer,
    text: str,
) -> None:
    """Analisa e exibe o sentimento de uma frase."""
    scores = analyzer.polarity_scores(text)
    classification = classify_sentiment(scores["compound"])

    print("\nResultado")
    print("-" * 40)
    print(f"Texto: {text}")
    print(f"Classificação: {classification}")
    print(f"Compound: {scores['compound']}")
    print(f"Positivo: {scores['pos']}")
    print(f"Negativo: {scores['neg']}")
    print(f"Neutro: {scores['neu']}")
    print("-" * 40)


def main() -> None:
    analyzer = SentimentIntensityAnalyzer()

    print("Analisador de sentimentos com VADER")
    print("Digite uma frase em inglês.")
    print("Digite 'sair' para encerrar.\n")

    while True:
        text = input("Frase: ").strip()

        if text.lower() == "sair":
            print("Programa encerrado.")
            break

        if not text:
            print("Digite alguma frase.")
            continue

        analyze_text(analyzer, text)


if __name__ == "__main__":
    main()