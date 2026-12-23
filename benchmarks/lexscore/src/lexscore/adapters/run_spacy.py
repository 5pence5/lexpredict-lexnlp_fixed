from protocol import serve

LABELS = {
    "date": {"DATE"},
    "party": {"ORG"},
    "company": {"ORG"},
    "money": {"MONEY"},
    "percent": {"PERCENT"},
    "law": {"LAW"},
}


def build(capability, language):
    if capability not in LABELS or language != "en":
        raise NotImplementedError
    import spacy

    model = spacy.load("en_core_web_sm", disable=["lemmatizer", "parser", "attribute_ruler", "tagger"])
    model.max_length = 10_000_000
    wanted = LABELS[capability]
    return lambda text: ((e.start_char, e.end_char, None) for e in model(text).ents if e.label_ in wanted)


if __name__ == "__main__":
    serve(build)
