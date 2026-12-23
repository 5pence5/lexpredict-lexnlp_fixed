from protocol import locate, serve


def build(capability, language):
    if capability != "sentence":
        raise NotImplementedError
    import nupunkt

    return lambda text: locate(text, nupunkt.sent_tokenize(text))


if __name__ == "__main__":
    serve(build)
