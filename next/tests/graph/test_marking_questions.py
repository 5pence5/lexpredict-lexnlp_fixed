# SPDX-License-Identifier: MIT
"""Questions about a missing marking identify both the label and the written item."""

from dataclasses import replace

import pytest

from lexnext.graph import Facts, Query, ask, build_graph, find, read_question

from .helpers import norm, party


def terms(*rows, trigger=""):
    text = "These terms bind Brook and Fern."
    duties = []
    for key, actor, action in rows:
        sentence = f"{actor} must {action}."
        text += " " + sentence
        duties.append(norm(text, key, sentence, bearer=actor, action=action))
    if trigger:
        sentence = f"{trigger}, Fern may request confirmation."
        text += " " + sentence
        duties.append(
            norm(
                text,
                "confirm",
                sentence,
                bearer="Fern",
                kind="permission",
                action="request confirmation",
                conditions=(trigger,),
            )
        )
    return build_graph(
        Facts(
            doc="markings",
            text=text,
            parties=(party(text, "b", "Brook"), party(text, "f", "Fern")),
            norms=tuple(duties),
        )
    )


@pytest.fixture(scope="module")
def files():
    return terms(
        ("write", "Brook", "mark all written confidential information as confidential"),
        ("keep", "Brook", "retain every document marked confidential"),
        ("draw", "Brook", "stamp technical drawings as restricted"),
        ("sample", "Fern", "label the samples confidential"),
        ("report", "Brook", "mark inspection reports as reviewed"),
        trigger="If Brook fails to mark written information as confidential",
    )


@pytest.mark.parametrize(
    "question",
    [
        "Is it a problem if Brook forgot to label the file confidential?",
        'Does it matter that we forgot to stamp "Confidential" on the report?',
        "Have we lost protection by not labelling the letter confidential?",
        "Do we lose protection if we forget to stamp confidential on the slides?",
        "What if Brook leaves the confidential label off the documents?",
        "What if we send the notes without a confidential marking?",
        "If Brook forgot to mark the drawings confidential, what happens?",
        "What if Brook did not stamp \u201cconfidential\u201d on the presentation?",
    ],
)
def test_recover_the_rule_and_flag_the_uncertain_application(files, question):
    answer = ask(files, question, asked_by="b")
    assert answer.query == read_question(files, question, asked_by="b")
    assert answer.query.party == "b"
    assert answer.query.consequences
    assert [m.duty for m in answer.matches] == ["write"]
    match = answer.matches[0]
    assert any("Check that this material" in note for note in match.notes)
    assert [c.duty for c in match.consequences] == ["confirm"]
    assert find(files, Query.from_json(answer.query.to_json())) == answer


@pytest.mark.parametrize(
    "question",
    [
        "What if Fern did not mark the drawings confidential?",
        "What if Brook forgot to label the samples confidential?",
        "What if we forget to label the oral statements confidential?",
        "What if Brook fails to stamp the audio files confidential?",
        "What if we forgot to mark a call confidential?",
        "What if Brook fails to mark the reports as proprietary?",
        "What if Brook forgets to mark the drawings as secret?",
        "Does it matter if Brook forgot to label the design drawings restricted?",
        "What if Brook has not failed to mark the slides confidential?",
        "Is it a problem if we did not forget to stamp confidential on the files?",
        "What if Brook forgot to stamp not confidential on the files?",
        "What if we forget to label the reports as not confidential?",
        "What if Brook forgets to mark a confidential document as approved?",
    ],
)
def test_do_not_substitute_an_actor_label_or_medium(files, question):
    answer = ask(files, question, asked_by="b")
    assert not answer.matches
    assert not answer.unnamed
    assert find(files, answer.query) == answer


@pytest.mark.parametrize(
    ("action", "wanted"),
    [
        ('stamp "CONFIDENTIAL" on the reports in red ink', True),
        ("label the reports with the word 'confidential'", True),
        ("mark reports as confidential before delivery", True),
        ("mark the report ledger as confidential", False),
        ("mark the reports as not confidential", False),
        ("mark confidential reports as approved", False),
        ("retain confidential reports", False),
    ],
)
@pytest.mark.parametrize("unlinked", [False, True])
def test_require_the_same_label_on_the_right_object_even_in_an_unlinked_trigger(
    action, wanted, unlinked
):
    graph = (
        terms(trigger=f"If Brook fails to {action}")
        if unlinked
        else terms(("mark", "Brook", action))
    )
    answer = ask(graph, "What if Brook forgets to label the reports confidential?")
    if wanted:
        assert [m.duty for m in answer.matches] == ["confirm" if unlinked else "mark"]
    else:
        assert not answer.matches


def test_ordinary_identification_and_a_changed_topic_remain_separate(files):
    graph = terms(("list", "Brook", "identify confidential contractors"))
    result = ask(graph, "What if Brook fails to identify confidential contractors?")
    assert [m.duty for m in result.matches] == ["list"]
    requested = read_question(files, "What if Brook forgets to label the files confidential?")
    changed = replace(requested, topic=frozenset({"retain", "docu"}))
    assert [m.duty for m in find(files, changed).matches] == ["keep"]
