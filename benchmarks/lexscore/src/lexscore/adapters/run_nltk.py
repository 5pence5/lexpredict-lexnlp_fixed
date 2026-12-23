from protocol import serve

NAMES = {"en": "english", "de": "german", "es": "spanish", "pt": "portuguese"}


def build(capability, language):
    if capability != "sentence" or language not in NAMES:
        raise NotImplementedError
    from nltk.tokenize.punkt import PunktTokenizer

    splitter = PunktTokenizer(NAMES[language])
    return lambda text: ((start, end, None) for start, end in splitter.span_tokenize(text))


if __name__ == "__main__":
    serve(build)
