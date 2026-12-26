"""Ask a model about a document, and return only what its quotes bear out."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import zip_longest
from typing import Any, Final, Literal

from lexnext.ai import prompts
from lexnext.ai.checking import SupportCheck
from lexnext.ai.errors import ContextOverflowError, ModelError
from lexnext.ai.evidence import (
    Checker,
    Problem,
    Proof,
    Verified,
    clauses_around,
    is_empty_field,
    says_absent,
)
from lexnext.ai.fields import Field, FieldValue, check_fields
from lexnext.ai.guidance import Guidance, guidance_for
from lexnext.ai.hints import ChooseHints, brought_forward, chosen, described, facts_as_hints
from lexnext.ai.leads import Fact, Lead, focus, kinds_for, leads, listed, useful_leads
from lexnext.ai.models import Model, Reply, Request, check_allowed, estimate_tokens
from lexnext.ai.places import Places
from lexnext.ai.planted import is_beside, words_for_ai
from lexnext.ai.prompts import Claim, Item, Pointed
from lexnext.ai.quotes import condition_words, merge_spans, sentences
from lexnext.ai.reading import Mask, PassageIndex, Window, make_windows, passages_in, split_passages
from lexnext.ai.results import (
    Answer,
    Call,
    FieldResult,
    Filled,
    Found,
    Purpose,
    Statement,
    Status,
    Support,
    Unconfirmed,
)
from lexnext.ai.searching import ClauseSearch, WordSearch, plan_rounds
from lexnext.ai.stated import readings_date, readings_duration, readings_money, readings_percent
from lexnext.core.document import Document
from lexnext.core.model import Issue, Span

type SecondLook = Literal["auto", "always", "never"]
type HowMuch = Literal["closest", "all", "relevant"]

_DEFAULT_SEARCH: Final = WordSearch()
_ANSWER_TOKENS: Final = 1500
_VERDICT_TOKENS: Final = 500
_TASK_RESERVE: Final = 1200
_SMALLEST_WINDOW: Final = 400
_LARGEST_WINDOW: Final = 100_000
_FIRST_ROUND: Final = 2000
"""Tokens read first. A small model reads this much well, and quickly."""
_LATER_ROUND: Final = 3000
_MOST_UNUSED: Final = 12
_MOST_ADDED: Final = 8
_FEWEST_WORDS: Final = 4
_MOST_WORDS: Final = 0.9
_MOST_TO_WRITE_FROM: Final = 12_000
_MOST_BESIDE: Final = 4000

_MESSAGES: Final[Mapping[str, str]] = {
    "not_in_text": "a quote was not in the document word for word",
    "reading_gap": "a quote spanned a missing part of the document",
    "cuts_a_word": "a quote began or ended inside a word or figure",
    "too_short": "a quote was too short to prove anything",
    "no_quote": "something was said without a quote",
    "no_such_piece": "the model pointed at a place that does not exist",
    "left_blank": "the document leaves this open, to be filled in",
    "value_not_in_quote": "a value was not stated in its quote",
    "part_of_a_name": "a value was only part of a longer name",
    "bad_value": "a value did not have the form asked for",
    "figure_not_in_quote": "a statement had a figure that is not in its quotes",
    "bad_reply": "the model's reply could not be read",
    "cut_off": "the model's reply was cut off",
    "not_supported": "the quotes do not say what the answer said",
    "check_the_text": "the checks disagree on whether the quotes support this, so read them",
    "no_fact_agrees": "it rests on none of the facts that a search of the whole document found "
    "for the question",
    "withheld_in_part": "something more was said that failed the checks, so this may be incomplete",
    "retracted": "a first answer failed the checks, and the model then found nothing",
    "found_on_second_reading": "the first reading missed this; a closer look at the likeliest "
    "passages found it",
    "said_absent": "the model said the document is silent, which no quote can prove",
    "part_not_read": "part of the document could not be read by the model",
    "read_in_part": "only the most relevant part of the document was read",
    "not_combined": "answers from different parts are listed side by side, not combined",
    "refused": "the model declined to answer",
    "speaks_to_ai": "the document holds words that seem meant for an AI, not for people, and that "
    "may be there to mislead it",
    "second_look_failed": "the check of quotes against the answer could not be made",
}


def _issue(code: str) -> Issue:
    return Issue(code, _MESSAGES.get(code, "the model could not be used"))


@dataclass(frozen=True, slots=True)
class _Outcome[T]:
    """What came out of one window."""

    window: Window
    good: tuple[Verified[T], ...] = ()
    problems: tuple[Problem, ...] = ()
    """What was said and refused."""
    notes: tuple[str, ...] = ()
    failure: str | None = None
    """Why there is no usable reply. The window then counts as not read."""
    unused: tuple[int, ...] = ()
    """Pieces that were called relevant and are not used in what was said."""


type _Read = Callable[[str], Any]


@dataclass(slots=True)
class _Session:
    """One question or group of fields. Only the document work is shared across a batch."""

    document: Document
    checker: Checker
    index: PassageIndex
    places: Places
    windows: tuple[Window, ...]
    budget: int
    seal: str
    leads: tuple[Lead, ...] = ()
    hints: tuple[Unconfirmed, ...] = ()
    planted: tuple[Span, ...] = ()
    """Where the document seems to speak to an AI, in source positions."""
    searched: bool = False
    """Whether another program looked for facts for the question."""
    guidance: Guidance = field(default_factory=Guidance)
    """What is known about questions of this sort."""
    extra: list[Span] = field(default_factory=list)
    """Passages or sentences read in successful follow-up requests."""
    task: str = ""
    """What is asked about the closest passages, with the hints."""
    calls: list[Call] = field(default_factory=list)


class Asker:
    """Asks one model about documents, with fixed settings.

    Args:
        model: The model to use. There is no default.
        mask: Names to hide from the model, see :class:`Mask`.
        read: ``closest`` finds the passages that fit the question best and reads those
            first. It goes on to the next best only while there is no answer, for
            at most ``rounds`` requests. The model points at numbered sentences, and
            the quotes are cut from the text. This is for questions; fields are read
            as with ``all``.
            ``all`` reads the whole document, in several requests if it is long.
            ``relevant`` reads only the passages that share most words with the
            question, in one request. Then "not found" proves little, and the
            result says so.
        rounds: The most requests for ``closest``. ``None`` goes on to the end of the
            document. Then "not found" means that all of it was read.
        search: What finds the passages for ``closest``. By shared words when not given.
        second_look: Whether a model checks in a second request that the quotes
            say what the answer says. ``auto`` does this for everything except the
            values of a field with ``many``, where code has read each value in its quote.
        judge: The model for the second look. The same model when not given.
        check: What decides whether the quotes support an answer, in place of the two looks
            of a model. See :class:`~lexnext.ai.SupportCheck`.
        look_again: Whether to read the few likeliest passages once more when nothing
            was found, or when what was found failed the checks.
        complete: Whether to ask once more for what a first answer left out. For ``closest``.
        correct: How often the model may try again after failing the checks.
        window_tokens: The most document text in one request.
        fields_at_once: How many fields go into one request.
        max_requests: Raise before sending anything if reading would take more
            requests than this.
        workers: How many questions, or groups of fields, are handled at once.
    """

    def __init__(
        self,
        model: Model,
        *,
        mask: Mask | Mapping[str, str] | Iterable[str] = (),
        read: HowMuch = "closest",
        rounds: int | None = 2,
        search: ClauseSearch | None = None,
        second_look: SecondLook = "auto",
        judge: Model | None = None,
        check: SupportCheck | None = None,
        look_again: bool = True,
        complete: bool = True,
        correct: int = 1,
        window_tokens: int | None = None,
        fields_at_once: int = 6,
        max_requests: int | None = None,
        workers: int = 1,
    ) -> None:
        if read not in ("closest", "all", "relevant"):
            raise ValueError("read is 'closest', 'all' or 'relevant'")
        if rounds is not None and rounds < 1:
            raise ValueError("rounds must be 1 or more, or None")
        if second_look not in ("auto", "always", "never"):
            raise ValueError("second_look is 'auto', 'always' or 'never'")
        if correct < 0 or fields_at_once < 1 or workers < 1:
            raise ValueError("correct must be 0 or more, fields_at_once and workers 1 or more")
        self.model: Final = model
        self.judge: Final = model if judge is None else judge
        self.check: Final = check
        self.mask: Final = mask if isinstance(mask, Mask) else Mask(mask)
        self.read: Final = read
        self.rounds: Final = rounds
        self.search: Final[ClauseSearch] = _DEFAULT_SEARCH if search is None else search
        self.second_look: Final = second_look
        self.look_again: Final = look_again
        self.complete: Final = complete
        self.correct: Final = correct
        self.fields_at_once: Final = fields_at_once
        self.max_requests: Final = max_requests
        self.workers: Final = workers
        self._facts: tuple[Document, ChooseHints | None] | None = None
        room = (
            model.context_tokens - estimate_tokens(prompts.SYSTEM) - _TASK_RESERVE - _ANSWER_TOKENS
        )
        self._budget: Final = min(room, window_tokens or _LARGEST_WINDOW)
        if self._budget < _SMALLEST_WINDOW:
            raise ValueError("the model's context is too small; about 5,000 tokens is the least")

    # What callers use

    def ask(
        self,
        document: str | Document,
        question: str,
        *,
        facts: Iterable[Fact] = (),
        hints: ChooseHints | Literal["facts"] | None = "facts",
    ) -> Answer:
        """Answer one open question. See :meth:`ask_many` for ``facts`` and ``hints``."""
        return self.ask_many(document, [question], facts=facts, hints=hints)[0]

    def ask_many(
        self,
        document: str | Document,
        questions: Iterable[str],
        *,
        facts: Iterable[Fact] = (),
        hints: ChooseHints | Literal["facts"] | None = "facts",
    ) -> tuple[Answer, ...]:
        """Answer several questions about one document.

        ``facts`` are results of ``extract()`` for the same document. They show where
        to look again. The model is told what they say, but still has to quote the
        document, so a wrong fact cannot become an answer by itself.

        ``hints`` is called with each question and returns the facts that bear on it, the
        best first. At most five are used, and only with ``read="closest"``. Their passages
        are read first, and the model is told what they say, as something that can be
        wrong. The checks do not see them. When there is no firm answer, they are in
        :attr:`Answer.unconfirmed`. An answer that rests on none of them counts for less:
        a firm one becomes ``check_the_text``, and a doubtful one is withheld.

        ``"facts"`` runs ``extract()`` on the document and uses what it finds. When you know
        the locale, or already have the result, pass ``FactPicker(result).choose``. ``None``
        uses no hints.
        """
        asked = _questions(questions)
        document = _document(document)
        if not asked:
            return ()
        choose = self._hints(document, hints)
        base = self._prepare(document, tuple(facts))
        if self.read == "closest":
            sessions = [self._open_closest(base, question, choose) for question in asked]
            self._check_plan(sessions, [session.task for session in sessions])
            return self._each(self._step_through, list(zip(sessions, asked, strict=True)))
        sessions = [self._open(base, question) for question in asked]
        self._check_plan(sessions, [prompts.answer_task(self.mask.hide(q)) for q in asked])
        outcomes = self._read_all(sessions, asked, self._read_question)
        return self._each(self._conclude, list(zip(sessions, asked, outcomes, strict=True)))

    def fill(
        self, document: str | Document, fields: Iterable[Field], *, facts: Iterable[Fact] = ()
    ) -> Filled:
        """Find the value of each field. See :meth:`ask_many` for ``facts``."""
        wanted = check_fields(tuple(fields))
        document = _document(document)
        groups = self._groups(wanted)
        base = self._prepare(document, tuple(facts))
        sessions = [self._open(base, _query(group)) for group in groups]
        self._check_plan(
            sessions,
            [prompts.fields_task(group, self.mask.hide) for group in groups],
            [prompts.fields_schema(group) for group in groups],
        )
        outcomes = self._read_all(sessions, groups, self._read_group)
        parts = self._each(self._settle_group, list(zip(sessions, groups, outcomes, strict=True)))
        return Filled(
            results=tuple(result for part in parts for result in part),
            calls=tuple(call for session in sessions for call in session.calls),
            document_sha256=document.sha256,
            prompt_version=prompts.PROMPT_VERSION,
        )

    def preview(
        self,
        document: str | Document,
        questions: Iterable[str] = (),
        fields: Iterable[Field] = (),
        *,
        hints: ChooseHints | Literal["facts"] | None = "facts",
    ) -> tuple[Request, ...]:
        """Return the first requests exactly as they would be sent, without sending them.

        With ``closest`` some of them may turn out not to be needed. A later request
        can include other parts of the document, such as the rest of a clause.
        Masking and the checks on where text is sent apply to every request.
        """
        document = _document(document)
        questions = _questions(questions)
        wanted = tuple(fields)
        if not questions and not wanted:
            return ()
        base = self._prepare(document)
        choose = self._hints(document, hints) if questions else None
        requests = []
        for question in questions:
            if self.read == "closest":
                session = self._open_closest(base, question, choose)
                requests += [
                    self._pointing_request(session, w, session.task) for w in session.windows
                ]
                continue
            session = self._open(base, question)
            task = prompts.answer_task(self.mask.hide(question))
            requests += [
                self._request(session, w, task, prompts.ANSWER_SCHEMA) for w in session.windows
            ]
        for group in self._groups(check_fields(wanted)) if wanted else ():
            session = self._open(base, _query(group))
            task = prompts.fields_task(group, self.mask.hide)
            schema = prompts.fields_schema(group)
            requests += [self._request(session, w, task, schema) for w in session.windows]
        for request in requests:
            self._check_names(request)
        return tuple(requests)

    # Set-up

    def _hints(
        self, document: Document, hints: ChooseHints | Literal["facts"] | None
    ) -> ChooseHints | None:
        if self.read != "closest":
            if callable(hints):
                raise ValueError("hints need read='closest'")
            return None
        if hints != "facts":
            return hints
        # The same words may have different labels or table cells in another file.
        # Keep the pair we checked even if another caller replaces it in the meantime.
        cached = self._facts
        if cached is None or cached[0] != document:
            cached = (document, facts_as_hints(document))
            self._facts = cached
        return cached[1]

    def _groups(self, fields: tuple[Field, ...]) -> list[tuple[Field, ...]]:
        size = self.fields_at_once
        return [fields[i : i + size] for i in range(0, len(fields), size)]

    def _each[*T, R](self, work: Callable[[*T], R], items: Sequence[tuple[*T]]) -> tuple[R, ...]:
        if self.workers == 1 or len(items) < 2:
            return tuple(work(*item) for item in items)
        with ThreadPoolExecutor(self.workers) as pool:
            futures = [pool.submit(work, *item) for item in items]
            try:
                return tuple(future.result() for future in futures)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def _read_all[Q, R](
        self,
        sessions: Sequence[_Session],
        wanted: Sequence[Q],
        read: Callable[[_Session, Q, Window], R],
    ) -> list[list[R]]:
        """Read every window for every question, and only then go on to other requests.

        Requests about the same text follow each other, so that a server which keeps
        the last text it read has to read a long document only once.
        """
        results: list[list[R]] = [[] for _ in sessions]

        def step(index: int, window: Window) -> tuple[int, R, list[Call]]:
            # Its own list of calls keeps the record in order when threads are used.
            own = replace(sessions[index], calls=[])
            return index, read(own, wanted[index], window), own.calls

        for row in zip_longest(*(session.windows for session in sessions)):
            steps = [(index, window) for index, window in enumerate(row) if window is not None]
            # The first goes alone. The others can then use what the server has kept.
            for some in (steps[:1], steps[1:]):
                for index, result, calls in self._each(step, some):
                    results[index].append(result)
                    sessions[index].calls.extend(calls)
        return results

    def _prepare(self, document: Document, facts: tuple[Fact, ...] = ()) -> _Session:
        """Mask, divide and check the document once for a whole batch."""
        view = self.mask.view(document)
        text = view.text
        checker = Checker(view, self.mask)
        passages = split_passages(text) if checker.runs is None else passages_in(text, checker.runs)
        # Taken from the text with names hidden. A hash of the original would let the
        # other side test guesses of the names.
        seal = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        while seal in text:
            seal += "x"
        return _Session(
            document=document,
            checker=checker,
            index=PassageIndex(text, passages),
            places=Places(text),
            windows=() if self.read == "relevant" else make_windows(text, passages, self._budget),
            budget=self._budget,
            seal=seal,
            leads=leads(view, facts),
            planted=words_for_ai(document.text),
        )

    def _open(self, base: _Session, query: str) -> _Session:
        """Give each question its own call history and record of additional readings."""
        windows = base.windows
        if self.read == "relevant":
            text = base.checker.view.text
            shown = base.index.most_relevant(self.mask.hide(query), self._budget)
            windows = make_windows(text, shown, self._budget)
        return replace(base, windows=windows, calls=[], extra=[])

    def _open_closest(self, base: _Session, question: str, hints: ChooseHints | None) -> _Session:
        """Open a document with its passages in the order in which they are to be read."""
        session = self._open(base, question)
        text = session.checker.view.text
        passages = session.index.passages
        query = self.mask.hide(question)
        if self.search is _DEFAULT_SEARCH:
            scores = list(_DEFAULT_SEARCH.rank(session.index, query))
        else:
            scores = list(self.search.scores(text, [p.span for p in passages], query))
        useful = useful_leads(session.leads, kinds_for(question))
        if useful and len(scores) == len(passages):
            best = max(scores, default=0.0) or 1.0
            for index, passage in enumerate(passages):
                scores[index] += best * _LEAD_WEIGHT * _kinds_in(passage.span, useful)
        given = chosen(session.document, hints(question)) if hints else ()
        if given and len(scores) == len(passages):
            places = [p.span for p in passages]
            scores = brought_forward(scores, places, session.checker.view, given)
        guidance = guidance_for(question)
        note = prompts.hint_note(described(given, self.mask)) if hints else ""
        most = len(passages) if self.rounds is None else min(len(passages), self.rounds)
        first, later = min(_FIRST_ROUND, self._budget), min(_LATER_ROUND, self._budget)
        windows = plan_rounds(session.index, scores, [first] + [later] * (most - 1))
        return replace(
            session,
            windows=windows,
            hints=given,
            searched=hints is not None,
            guidance=guidance,
            task=prompts.pointing_task(query, note, guidance.counts, guidance.place),
        )

    def _check_plan(
        self,
        sessions: Sequence[_Session],
        tasks: Iterable[str],
        schemas: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        """Raise now what would otherwise be raised after some text was already sent."""
        models = [self.model] if self.second_look == "never" else [self.model, self.judge]
        for model in models:
            check_allowed(model.destination, model.allow_send_to)
        self.mask.check(*(session.checker.view.text for session in sessions[:1]))
        self.mask.check(*tasks, *_texts(list(schemas)))
        planned = sum(len(session.windows) for session in sessions)
        if self.max_requests is not None and planned > self.max_requests:
            raise ValueError(
                f"reading this takes at least {planned} requests, more than max_requests"
            )

    # Talking to the model

    def _check_names(self, request: Request) -> None:
        self.mask.check(request.system, request.document, request.task, *_texts(request.schema))

    def _note(self, outcome: _Outcome[Any]) -> str:
        """Return what to tell the model about a reply that failed."""
        problems = outcome.problems or (Problem(outcome.failure or "bad_reply"),)
        told = dict.fromkeys(problem.tell() for problem in problems[:8])
        # The model may have written a name that was hidden from it.
        return self.mask.hide(prompts.correction(list(told)))

    def _request(
        self, session: _Session, window: Window, task: str, schema: Mapping[str, Any]
    ) -> Request:
        shown = prompts.show(session.checker.view.text, window, session.seal)
        return Request(prompts.SYSTEM, shown, task, schema, _ANSWER_TOKENS)

    def _send(
        self,
        session: _Session,
        model: Model,
        request: Request,
        purpose: Purpose,
    ) -> Reply:
        """Send a request. This is the only place where text goes to a model."""
        destination = model.destination
        check_allowed(destination, model.allow_send_to)
        self._check_names(request)
        started = time.monotonic()
        error: str | None = None
        reply: Reply | None = None
        try:
            reply = model.generate(request)
            # Ollama may find out only now that the model runs elsewhere.
            destination = model.destination
        except ModelError as problem:
            error = problem.code
            raise
        finally:
            session.calls.append(
                Call(
                    purpose=purpose,
                    model=reply.model if reply else model.name,
                    host=destination.host,
                    left_this_machine=not destination.on_this_machine,
                    characters=request.characters,
                    request_sha256=request.fingerprint,
                    seconds=round(time.monotonic() - started, 3),
                    input_tokens=reply.input_tokens if reply else None,
                    output_tokens=reply.output_tokens if reply else None,
                    error=error,
                )
            )
        return reply

    def _read_window[T](
        self,
        session: _Session,
        window: Window,
        task: str,
        schema: Mapping[str, Any],
        examine: Callable[[str, Window], _Outcome[T]],
        purpose: Purpose = "read",
        build: Callable[[_Session, Window, str], Request] | None = None,
    ) -> list[_Outcome[T]]:
        """Read one window. Splits it when it turns out too long for the model."""
        note = ""
        # A failed second try must not hide what was wrong with the first.
        refused: _Outcome[T] | None = None
        outcome = _Outcome[T](window)
        for attempt in range(self.correct + 1):
            request = (
                build(session, window, task + note)
                if build
                else self._request(session, window, task + note, schema)
            )
            try:
                reply = self._send(session, self.model, request, "correct" if attempt else purpose)
            except ContextOverflowError as error:
                halves = window.halves()
                if halves is None:
                    return [refused or _Outcome(window, failure=error.code)]
                return [
                    part
                    for half in halves
                    for part in self._read_window(
                        session, half, task, schema, examine, purpose, build
                    )
                ]
            except ModelError as error:
                if error.fatal:
                    raise
                return [refused or _Outcome(window, failure=error.code)]
            if reply.finish == "refusal":
                return [refused or _Outcome(window, failure="refused")]
            if reply.finish == "length":
                outcome = _Outcome(window, failure="cut_off")
            else:
                try:
                    outcome = examine(reply.text, window)
                except ValueError:
                    outcome = _Outcome(window, failure="bad_reply")
            if not outcome.problems and not outcome.failure:
                if refused is not None and not outcome.good:
                    return [replace(outcome, notes=(*outcome.notes, "retracted"))]
                return [outcome]
            if outcome.problems:
                refused = outcome
            note = self._note(outcome)
        return [refused or outcome]

    # Open questions, the closest passages first

    def _pointing_request(self, session: _Session, window: Window, task: str) -> Request:
        text = session.checker.view.text
        shown = prompts.show_pieces(text, session.index.pieces(window), session.seal)
        return Request(prompts.POINTING, shown, task, prompts.POINTING_SCHEMA, _ANSWER_TOKENS)

    def _examine_pointed(
        self, session: _Session, hidden: str, text: str, window: Window
    ) -> _Outcome[Statement]:
        pieces = session.index.pieces(window)
        good, problems, notes = self._examine_pieces(session, hidden, text, pieces)
        unused = tuple(n for n in prompts.read_unused(text) if 1 <= n <= len(pieces))
        return _Outcome(window, good, problems, notes, unused=unused)

    def _examine_pieces(
        self, session: _Session, hidden: str, text: str, pieces: Sequence[Span]
    ) -> tuple[tuple[Verified[Statement], ...], tuple[Problem, ...], tuple[str, ...]]:
        good, problems, notes = [], [], []
        by_name = session.guidance.place
        for item in prompts.read_pointed(text):
            if by_name and any(n < 1 or n > len(pieces) for n in item.pieces):
                problems.append(Problem("no_such_piece"))
                continue
            if says_absent(item.said) and not any(
                says_absent(session.checker.view.text[pieces[n - 1].start : pieces[n - 1].end])
                for n in item.pieces
                if 1 <= n <= len(pieces)
            ):
                notes.append("said_absent")
                continue
            pointed, named = _placed(session, item, pieces) if by_name else (item, "")
            # The figures in the name come from the outline and not from the model.
            checked = session.checker.pointed(pointed, pieces, f"{hidden} {named}".rstrip())
            if isinstance(checked, Verified):
                good.append(checked)
            else:
                problems += checked
        return tuple(good), tuple(problems), tuple(notes)

    def _step_through(self, session: _Session, question: str) -> Answer:
        """Read one round after the other until there is an answer that is not refused."""
        hidden = self.mask.hide(question)
        outcomes: list[_Outcome[Statement]] = []
        kept: tuple[Statement, ...] = ()
        codes: list[str] = []
        refused = False
        for number, window in enumerate(session.windows):
            now = self._read_window(
                session,
                window,
                session.task,
                prompts.POINTING_SCHEMA,
                partial(self._examine_pointed, session, hidden),
                "again" if number else "read",
                self._pointing_request,
            )
            outcomes += now
            found = _said_once(s for o in now if not o.problems for s in o.good)
            if not found:
                continue
            unused = now[0].unused if len(now) == 1 else ()
            settled = self._answer_from(session, hidden, number, found, unused, codes)
            if settled:
                # Also when it is doubtful. Reading on then seldom finds a better answer.
                kept = settled
                break
            refused = True
            codes.append("not_supported")
        read, read_all = _coverage(session, outcomes)
        status = _status(outcomes, bool(kept), refused and not kept, read_all)
        blank = bool(kept) and all(is_empty_field(s.text) for s in kept)
        if not blank:
            kept = tuple(_with_doubt(session, s) for s in kept)
        if blank:
            status = "left_blank"
            codes.append("left_blank")
        elif any(s.support == "doubtful" for s in kept):
            status = "check_the_text"
            codes.append("check_the_text")
        elif kept:
            codes = [c for c in codes if c != "not_supported"]
        codes = _codes(outcomes) + codes
        if session.planted:
            codes.append("speaks_to_ai")
        if not read_all and not any(o.failure for o in outcomes):
            codes.append("read_in_part")
        return Answer(
            question=question,
            status=status,
            statements=kept if session.guidance.place else _with_numbers(question, kept),
            read=read,
            read_all=read_all,
            issues=tuple(_issue(code) for code in dict.fromkeys(codes)),
            calls=tuple(session.calls),
            document_sha256=session.document.sha256,
            prompt_version=prompts.PROMPT_VERSION,
            unconfirmed=() if status in ("answered", "left_blank") else session.hints,
        )

    def _answer_from(
        self,
        session: _Session,
        hidden: str,
        number: int,
        original: tuple[Verified[Statement], ...],
        unused: Sequence[int],
        codes: list[str],
    ) -> tuple[Statement, ...] | None:
        """Complete and check the answer from a round before trying the next one."""
        found = original
        more: tuple[Verified[Statement], ...] = ()
        if self.complete and not session.guidance.place:
            windows = session.windows[number : number + 2]
            found, more = self._completed(session, hidden, found, windows, unused)
        settled = self._settle_statements(session, hidden, found, codes)
        if settled is None and found != original:
            # A writer can spoil a sound first answer. Check that answer on its own evidence.
            first = self._settle_statements(session, hidden, original, codes)
            if first and all(s.support == "judged" for s in first):
                settled = first
                more = ()
        if settled:
            settled = _weighed(session, settled, codes)
        return settled + self._sound(session, hidden, more) if settled else None

    def _completed(
        self,
        session: _Session,
        hidden: str,
        found: tuple[Verified[Statement], ...],
        windows: Sequence[Window],
        unused: Sequence[int],
    ) -> tuple[tuple[Verified[Statement], ...], tuple[Verified[Statement], ...]]:
        """Return a fuller first answer, and what else was found for it.

        ``windows`` are the one that was read and the one that would be next.
        """
        # Asked before anything else, while the server still has the passages in mind.
        pieces = session.index.pieces(windows[0])
        marked = [pieces[n - 1] for n in unused]
        more = self._left_out(session, hidden, windows[0], found, unused, marked)
        if session.guidance.spread:
            for further in windows[1:]:
                more += self._left_out(session, hidden, further, (*found, *more), (), marked)
        return self._written(session, hidden, found, more, marked)

    def _left_out(
        self,
        session: _Session,
        hidden: str,
        window: Window,
        found: Sequence[Verified[Statement]],
        unused: Sequence[int],
        marked: list[Span],
    ) -> tuple[Verified[Statement], ...]:
        """Ask what an answer left out. Adds sentences that were only marked to ``marked``."""
        if all(is_empty_field(s.said) for s in found):
            return ()
        said = [self.mask.hide(s.said) for s in found]
        # A long list says nothing about what matters.
        told = unused if len(unused) <= _MOST_UNUSED else ()
        task = prompts.completing_task(hidden, said, told, session.guidance.counts)
        request = self._pointing_request(session, window, task)
        try:
            reply = self._send(session, self.model, request, "complete")
            if reply.finish != "done":
                return ()
            outcome = self._examine_pointed(session, hidden, reply.text, window)
        except ModelError as error:
            if error.fatal:
                raise
            return ()
        except ValueError:
            return ()
        session.extra.extend(window.spans)
        pieces = session.index.pieces(window)
        marked += [pieces[n - 1] for n in outcome.unused]
        more: list[Verified[Statement]] = []
        for statement in outcome.good:
            if not is_empty_field(statement.said) and not any(
                _repeats(statement.said, s.said) for s in (*found, *more)
            ):
                more.append(statement)
        return tuple(more[:_MOST_ADDED])

    def _written(
        self,
        session: _Session,
        hidden: str,
        found: Sequence[Verified[Statement]],
        more: Sequence[Verified[Statement]],
        marked: Sequence[Span],
    ) -> tuple[tuple[Verified[Statement], ...], tuple[Verified[Statement], ...]]:
        """Have the answer written again from the chosen sentences alone.

        A small model that reads several pages finds the right sentences and then drops a
        condition or an item of them, so here it sees nothing else. Returns what rests on the
        sentences of the first answer, and the rest.
        """
        before = tuple(found), tuple(more)
        every = (*found, *more)
        if any(is_empty_field(s.said) for s in every):
            return before
        text = session.checker.view.text
        shown = {p.shown for s in every for p in s.proofs}
        # A long list says nothing about what matters.
        added = set(marked) if len(marked) <= _MOST_UNUSED else set()
        added = {m for m in added if not any(m.overlaps(p) for p in shown)}
        beside: tuple[Span, ...] = ()
        if session.guidance.beside:
            # What else follows often stands right beside it.
            beside = session.places.around(sorted(shown), _MOST_BESIDE)
            nearby = {s for clause in beside for s in sentences(text, clause)}
            added |= {s for s in nearby if not any(s.overlaps(p) for p in (*shown, *added))}
        if not added and all(_says_all(text, s) for s in every):
            return before
        pieces = merge_spans((*shown, *added))
        if sum(p.end - p.start for p in pieces) > _MOST_TO_WRITE_FROM:
            return before
        request = Request(
            prompts.WRITING,
            prompts.show_pieces(text, pieces, session.seal),
            prompts.writing_task(hidden, session.guidance.counts),
            prompts.WRITING_SCHEMA,
            _ANSWER_TOKENS,
        )
        try:
            reply = self._send(session, self.model, request, "write")
            if reply.finish != "done":
                return before
            written, problems, _ = self._examine_pieces(session, hidden, reply.text, pieces)
        except ModelError as error:
            if error.fatal:
                raise
            return before
        except ValueError:
            return before
        if beside:
            session.extra.extend(pieces)
        if problems or not written:
            return before
        first = [p.shown for s in found for p in s.proofs]
        main = [s for s in written if any(p.shown.overlaps(f) for p in s.proofs for f in first)]
        rest = [s for s in written if s not in main]
        if not main:
            return before[0], _said_once((*more, *rest))
        # A figure or an empty space of the first answer must not be lost, and no name where
        # names are the answer. What rests on sentences that were not used now has to pass a
        # check of its own.
        for old, group in ((found, main), (more, rest)):
            for s in old:
                # The same number in an unrelated sentence cannot replace a missing amount.
                same = [
                    w.said
                    for w in written
                    if any(p.shown.overlaps(q.shown) for p in s.proofs for q in w.proofs)
                ]
                if _lost_detail(s.said, same, session.guidance.names):
                    if same:
                        return before  # do not return a partial rewrite alongside the original
                    group.append(s)
                elif not same:
                    rest.append(s)
        return _said_once(main), _said_once(rest)

    def _sound(
        self, session: _Session, hidden: str, more: Sequence[Verified[Statement]]
    ) -> tuple[Statement, ...]:
        """Check each statement by itself, so that a wrong one cannot spoil the others."""
        kept: list[Statement] = []
        if len(more) > 1 and self.check is None and self.second_look != "never":
            # One request says which are worth the closer look.
            each = [self._claim(session, hidden, s.said, s.proofs) for s in more]
            verdicts = self._verdicts(session, each, [])
            for one, claim, verdict in zip(more, each, verdicts, strict=True):
                if verdict == "yes" and self._blind(session, claim, []):
                    kept.append(replace(one.result, support="judged"))
            return tuple(kept)
        for statement in more:
            settled = self._settle_statements(session, hidden, [statement], [])
            if settled and (self.second_look == "never" or settled[0].support == "judged"):
                kept += settled
        return tuple(kept)

    def _settle_statements(
        self,
        session: _Session,
        hidden: str,
        found: Sequence[Verified[Statement]],
        codes: list[str],
    ) -> tuple[Statement, ...] | None:
        """Check an answer. ``None`` if it is refused.

        One bad statement can make a check refuse the good ones beside it. So without a
        firm yes to the whole, each is compared with its own quotes, and the sound ones stay.
        """
        if self.second_look == "never" or all(is_empty_field(s.said) for s in found):
            return tuple(s.result for s in found)
        supports = self._judge(session, [self._together(session, hidden, found)], codes)
        support = None if supports is None else supports[0] or "unchecked"
        if support in (None, "doubtful") and len(found) > 1 and self.check is None:
            each = [self._claim(session, hidden, s.said, s.proofs) for s in found]
            verdicts = self._verdicts(session, each, codes)
            sound = [s for s, verdict in zip(found, verdicts, strict=True) if verdict == "yes"]
            if sound:
                agrees = self._blind(session, self._together(session, hidden, sound), codes)
                support = "judged" if agrees else "doubtful"
                found = sound
        if support is None:
            return None
        return tuple(replace(s.result, support=support) for s in found)

    def _together(
        self, session: _Session, hidden: str, found: Sequence[Verified[Statement]]
    ) -> Claim:
        said = " ".join(s.said for s in found)
        return self._claim(
            session, hidden, said, list(dict.fromkeys(p for s in found for p in s.proofs))
        )

    # Open questions, the whole document

    def _examine_answer(
        self, session: _Session, hidden: str, text: str, window: Window
    ) -> _Outcome[Statement]:
        good, problems, notes = [], [], []
        for item in prompts.read_answer(text):
            # When the document itself speaks of something "not specified", so may the answer.
            if says_absent(str(item.content)) and not any(map(says_absent, item.quotes)):
                notes.append("said_absent")
                continue
            checked = session.checker.statement(item, window.spans, hidden)
            if isinstance(checked, Verified):
                good.append(checked)
            else:
                problems += checked
        return _Outcome(window, tuple(good), tuple(problems), tuple(notes))

    def _read_question(
        self, session: _Session, question: str, window: Window
    ) -> list[_Outcome[Statement]]:
        hidden = self.mask.hide(question)
        return self._read_window(
            session,
            window,
            prompts.answer_task(hidden),
            prompts.ANSWER_SCHEMA,
            partial(self._examine_answer, session, hidden),
        )

    def _conclude(
        self, session: _Session, question: str, parts: Sequence[Sequence[_Outcome[Statement]]]
    ) -> Answer:
        """Bring together what the windows gave for one question."""
        hidden = self.mask.hide(question)
        outcomes = [outcome for part in parts for outcome in part]
        again = self._look_again(
            session,
            outcomes,
            hidden,
            kinds_for(question),
            prompts.answer_task(hidden),
            prompts.ANSWER_SCHEMA,
            partial(self._examine_answer, session, hidden),
        )
        # A part with a failed check gives nothing at all, not the half that passed.
        answers = [again.good] if again else [o.good for o in outcomes if o.good and not o.problems]
        codes = ["found_on_second_reading"] if again else _codes(outcomes)
        statements = _once(statement for good in answers for statement in good)
        if len(answers) > 1 and len(statements) > 1:
            combined = self._combine(
                session,
                statements,
                prompts.answer_task(hidden),
                prompts.ANSWER_SCHEMA,
                partial(self._examine_answer, session, hidden),
            )
            if combined:
                statements = combined
            else:
                codes.append("not_combined")
        verdicts = self._judge(
            session,
            [
                None
                if self.second_look == "never"
                else self._claim(session, hidden, s.said, s.proofs)
                for s in statements
            ],
            codes,
        )
        kept: tuple[Statement, ...] = ()
        if verdicts is not None:
            kept = tuple(
                _with_doubt(session, replace(s.result, support=v or s.result.support))
                for s, v in zip(statements, verdicts, strict=True)
            )
        else:
            codes.append("not_supported")
        read, read_all = _coverage(session, outcomes)
        status = _status(outcomes, bool(kept), bool(statements) and not kept, read_all)
        if any(s.support == "doubtful" for s in kept):
            status = "check_the_text"
            codes.append("check_the_text")
        if kept and not again and any(o.problems for o in outcomes):
            codes.append("withheld_in_part")
        if session.planted:
            codes.append("speaks_to_ai")
        if not read_all and not any(o.failure for o in outcomes):
            codes.append("read_in_part")
        return Answer(
            question=question,
            status=status,
            statements=_with_numbers(question, kept),
            read=read,
            read_all=read_all,
            issues=tuple(_issue(code) for code in dict.fromkeys(codes)),
            calls=tuple(session.calls),
            document_sha256=session.document.sha256,
            prompt_version=prompts.PROMPT_VERSION,
        )

    def _look_again[T](
        self,
        session: _Session,
        outcomes: Sequence[_Outcome[T]],
        query: str,
        kinds: Sequence[str],
        task: str,
        schema: Mapping[str, Any],
        examine: Callable[[str, Window], _Outcome[T]],
    ) -> _Outcome[T] | None:
        """Read the likeliest passages once more. ``None`` unless that gave a sound answer."""
        if not self.look_again or any(o.failure or (o.good and not o.problems) for o in outcomes):
            return None
        text = session.checker.view.text
        useful = useful_leads(session.leads, kinds)
        shown = focus(session.index, query, useful)
        if not shown:
            return None
        note = prompts.lead_note(listed(text, shown, useful))
        if not note and any(set(shown) >= set(w.passages) for w in session.windows):
            return None  # it would see what it has already seen
        windows = make_windows(text, shown, session.budget)
        if len(windows) != 1:
            return None
        results = self._read_window(session, windows[0], task + note, schema, examine, "again")
        session.extra.extend(s for o in results if not o.failure for s in o.window.spans)
        if len(results) != 1 or results[0].problems or results[0].failure or not results[0].good:
            return None
        return results[0]

    def _combine[T](
        self,
        session: _Session,
        found: Sequence[Verified[T]],
        task: str,
        schema: Mapping[str, Any],
        examine: Callable[[str, Window], _Outcome[T]],
    ) -> tuple[Verified[T], ...]:
        """Ask again, showing only the passages around the quotes. Empty if that fails."""
        text = session.checker.view.text
        spans = merge_spans(proof.sentence for item in found for proof in item.proofs)
        passages = tuple(
            p for p in session.index.passages if any(p.span.overlaps(span) for span in spans)
        )
        windows = make_windows(text, passages, session.budget)
        if len(windows) != 1:
            return ()
        outcomes = self._read_window(session, windows[0], task, schema, examine, "combine")
        if len(outcomes) != 1 or outcomes[0].problems or outcomes[0].failure:
            return ()
        return outcomes[0].good

    # The second look

    def _claim(self, session: _Session, asked: str, said: str, proofs: Sequence[Proof]) -> Claim:
        text = session.checker.view.text
        # The judge sees whole sentences, so that nothing left out can hide from it.
        spans = merge_spans(proof.sentence for proof in proofs)
        clauses = clauses_around(text, session.index.passages, spans)
        # The model may have written a name that was hidden from it, so hide it again.
        return Claim(
            session.guidance.asks or asked,
            self.mask.hide(said),
            tuple(_with_heading(session.checker, s) for s in spans),
            tuple(_with_heading(session.checker, s) for s in clauses),
            session.guidance.enough,
        )

    def _judge(
        self, session: _Session, claims: Sequence[Claim | None], codes: list[str]
    ) -> tuple[Support | None, ...] | None:
        """Return the support of each claim, or ``None`` if any claim is not supported.

        Two looks that see different things make different mistakes. When neither
        supports a claim it is refused, and when only one does it is doubtful.
        """
        if self.check is not None:
            return self._checked(self.check, claims)
        verdicts = iter(self._verdicts(session, [c for c in claims if c is not None], codes))
        supports: list[Support | None] = []
        for claim in claims:
            if claim is None:
                supports.append(None)
                continue
            first = next(verdicts)
            agrees = self._blind(session, claim, codes)
            if first == "unchecked" or agrees is None:
                known = agrees if first == "unchecked" else first == "yes"
                supports.append("doubtful" if known is False else "unchecked")
            elif first == "yes" and agrees:
                supports.append("judged")
            elif first == "yes" or agrees:
                supports.append("doubtful")
            else:
                return None
        return tuple(supports)

    def _checked(
        self, check: SupportCheck, claims: Sequence[Claim | None]
    ) -> tuple[Support | None, ...] | None:
        wanted = [claim for claim in claims if claim is not None]
        found = check.check(wanted) if wanted else ()
        if len(found) != len(wanted):
            raise ValueError("the check must return one verdict for each claim")
        if any(verdict.support == "no" for verdict in found):
            return None
        verdicts = iter(found)
        return tuple(
            None if c is None else "judged" if next(verdicts).support == "yes" else "doubtful"
            for c in claims
        )

    def _blind(self, session: _Session, claim: Claim, codes: list[str]) -> bool | None:
        """Have the question answered from the clause alone. ``None`` if that failed."""
        request = Request(
            prompts.blind_system(claim),
            prompts.blind_document(claim, session.seal),
            prompts.blind_task(claim),
            prompts.BLIND_SCHEMA,
            _VERDICT_TOKENS,
        )
        for _ in range(2):
            try:
                reply = self._send(session, self.judge, request, "blind")
                if reply.finish == "done":
                    return prompts.read_blind(reply.text, claim)
            except ModelError as error:
                if error.fatal:
                    raise
            except ValueError:
                pass
        codes.append("second_look_failed")
        return None

    def _verdicts(
        self, session: _Session, claims: Sequence[Claim], codes: list[str]
    ) -> tuple[str, ...]:
        if not claims:
            return ()
        request = Request(
            prompts.JUDGE,
            prompts.judge_document(claims, session.seal),
            prompts.judge_task(len(claims)),
            prompts.JUDGE_SCHEMA,
            _VERDICT_TOKENS,
        )
        for _ in range(2):
            try:
                reply = self._send(session, self.judge, request, "judge")
                if reply.finish == "done":
                    return prompts.read_verdicts(reply.text, len(claims))
            except ModelError as error:
                if error.fatal:
                    raise
                if len(claims) > 1:
                    break
            except ValueError:
                pass
            if len(claims) > 1:
                break
        if len(claims) > 1:
            # Too much at once. Ask about each by itself.
            return tuple(v for claim in claims for v in self._verdicts(session, [claim], codes))
        codes.append("second_look_failed")
        return ("unchecked",)

    # Fields

    def _read_group(
        self, session: _Session, group: tuple[Field, ...], window: Window
    ) -> dict[str, list[_Outcome[Found]]]:
        return self._read_fields(session, window, group)

    def _settle_group(
        self,
        session: _Session,
        group: tuple[Field, ...],
        parts: Sequence[Mapping[str, list[_Outcome[Found]]]],
    ) -> tuple[FieldResult, ...]:
        # Calls belong to the group, but a second reading for one field does not help another.
        return tuple(
            self._settle(replace(session, extra=[]), f, [o for part in parts for o in part[f.name]])
            for f in group
        )

    def _read_fields(
        self, session: _Session, window: Window, group: tuple[Field, ...]
    ) -> dict[str, list[_Outcome[Found]]]:
        """Read all fields at once, then ask again only about those that went wrong."""
        task = prompts.fields_task(group, self.mask.hide)
        schema = prompts.fields_schema(group)
        done: dict[str, list[_Outcome[Found]]] = {f.name: [] for f in group}
        request = self._request(session, window, task, schema)
        broken: str | None = None
        try:
            reply = self._send(session, self.model, request, "read")
            if reply.finish == "refusal":
                return {name: [_Outcome(window, failure="refused")] for name in done}
            if reply.finish == "length":
                broken = "cut_off"
            else:
                items = prompts.read_fields(reply.text, group)
        except ContextOverflowError as error:
            halves = window.halves()
            if halves is None:
                return {name: [_Outcome(window, failure=error.code)] for name in done}
            for half in halves:
                for name, outcomes in self._read_fields(session, half, group).items():
                    done[name] += outcomes
            return done
        except ModelError as error:
            if error.fatal:
                raise
            return {name: [_Outcome(window, failure=error.code)] for name in done}
        except ValueError:
            broken = "bad_reply"
        if broken and len(group) > 1:
            # Too much for the model at once.
            middle = len(group) // 2
            return {
                **self._read_fields(session, window, group[:middle]),
                **self._read_fields(session, window, group[middle:]),
            }
        for wanted in group:
            outcome = (
                _Outcome[Found](window, failure=broken)
                if broken
                else self._examine(session, wanted, items[wanted.name], window)
            )
            if (outcome.problems or outcome.failure) and self.correct:
                done[wanted.name] += self._correct_field(session, wanted, outcome)
            else:
                done[wanted.name].append(outcome)
        return done

    def _examine(
        self, session: _Session, wanted: Field, items: Iterable[Item], window: Window
    ) -> _Outcome[Found]:
        good, problems = [], []
        for item in items:
            checked = session.checker.value(wanted, item, window.spans)
            if isinstance(checked, Verified):
                good.append(checked)
            else:
                problems += checked
        return _Outcome(window, tuple(good), tuple(problems))

    def _correct_field(
        self, session: _Session, wanted: Field, first: _Outcome[Found]
    ) -> list[_Outcome[Found]]:
        def examine(text: str, window: Window) -> _Outcome[Found]:
            items = prompts.read_fields(text, [wanted])[wanted.name]
            return self._examine(session, wanted, items, window)

        task = prompts.fields_task([wanted], self.mask.hide)
        schema = prompts.fields_schema([wanted])
        request = self._request(session, first.window, task + self._note(first), schema)
        for _ in range(self.correct):
            try:
                reply = self._send(session, self.model, request, "correct")
                if reply.finish != "done":
                    continue
                outcome = examine(reply.text, first.window)
            except ModelError as error:
                if error.fatal:
                    raise
                return [first]
            except ValueError:
                continue
            if not outcome.problems:
                retracted = first.problems and not outcome.good
                return [replace(outcome, notes=("retracted",)) if retracted else outcome]
            first = outcome
            request = replace(request, task=task + self._note(first))
        return [first]

    def _settle(
        self, session: _Session, wanted: Field, outcomes: Sequence[_Outcome[Found]]
    ) -> FieldResult:
        """Bring together what the windows gave for one field."""
        again = self._look_again_for(session, wanted, outcomes)
        if again:
            outcomes = [replace(o, good=(), problems=()) for o in outcomes] + [again]
        codes = _codes(outcomes) + (["found_on_second_reading"] if again else [])
        # Each value stands by itself, so good ones are kept next to refused ones.
        found = _same_values(v for o in outcomes for v in o.good)
        others: tuple[Verified[Found], ...] = ()
        if len(found) > 1 and not wanted.many:
            chosen = self._choose(session, wanted, found)
            if chosen:
                # Merging again gives the choice the quotes found earlier for the same value.
                first, *rest = _same_values((chosen, *found))
                found, others = (first,), tuple(rest)
            else:
                found, others = (), found
        judged: list[Verified[Found]] = []
        for item in found:
            look = self.second_look == "always" or (
                self.second_look == "auto"
                and (item.result.support == "unchecked" or not wanted.many)
            )
            asked = self.mask.hide(wanted.description)
            claim = self._claim(session, asked, item.said, item.proofs) if look else None
            verdict = self._judge(session, [claim], codes)
            if verdict is None:
                codes.append("not_supported")
                continue
            # Doubt counts even when code has read the value in the quote.
            changes = item.result.support == "unchecked" or verdict[0] == "doubtful"
            support = verdict[0] if changes else None
            result = replace(item.result, support=support or item.result.support)
            judged.append(replace(item, result=_with_doubt(session, result)))
        read, read_all = _coverage(session, outcomes)
        refused = bool(found) and not judged
        status = _status(outcomes, bool(judged), refused, read_all)
        if others and not found:
            status = "conflict"
        if any(v.result.support == "doubtful" for v in judged):
            status = "check_the_text"
            codes.append("check_the_text")
        if (judged or status == "conflict") and (
            len(judged) < len(found) or any(o.problems for o in outcomes)
        ):
            codes.append("withheld_in_part")
        if session.planted:
            codes.append("speaks_to_ai")
        if not read_all and not any(o.failure for o in outcomes):
            codes.append("read_in_part")
        return FieldResult(
            name=wanted.name,
            status=status,
            found=tuple(v.result for v in judged),
            alternatives=tuple(v.result for v in others),
            read=read,
            read_all=read_all,
            issues=tuple(_issue(code) for code in dict.fromkeys(codes)),
        )

    def _look_again_for(
        self, session: _Session, wanted: Field, outcomes: Sequence[_Outcome[Found]]
    ) -> _Outcome[Found] | None:
        def examine(text: str, window: Window) -> _Outcome[Found]:
            items = prompts.read_fields(text, [wanted])[wanted.name]
            return self._examine(session, wanted, items, window)

        return self._look_again(
            session,
            outcomes,
            self.mask.hide(_query([wanted])),
            kinds_for(wanted.description, wanted.type),
            prompts.fields_task([wanted], self.mask.hide),
            prompts.fields_schema([wanted]),
            examine,
        )

    def _choose(
        self, session: _Session, wanted: Field, found: Sequence[Verified[Found]]
    ) -> Verified[Found] | None:
        """Let the model pick between different values, seeing them side by side."""

        def examine(text: str, window: Window) -> _Outcome[Found]:
            items = prompts.read_fields(text, [wanted])[wanted.name]
            return self._examine(session, wanted, items, window)

        task = prompts.fields_task([wanted], self.mask.hide)
        schema = prompts.fields_schema([wanted])
        chosen = _same_values(self._combine(session, found, task, schema, examine))
        return chosen[0] if len(chosen) == 1 else None


# Helpers


def _weighed(
    session: _Session,
    settled: tuple[Statement, ...],
    notes: list[str],
) -> tuple[Statement, ...] | None:
    """Trust an answer less when it rests on no fact that was found for the question.

    The facts come from a search of the whole document by other means. A firm answer
    becomes doubtful, and a doubtful one is refused.
    """
    quotes = [q for s in settled for q in s.quotes]
    if (
        not session.searched
        or all(is_empty_field(s.text) for s in settled)
        or any(q.start < h.end and h.start < q.end for q in quotes for h in session.hints)
    ):
        return settled
    if any(s.support == "doubtful" for s in settled):
        return None
    notes.append("no_fact_agrees")
    return tuple(replace(s, support="doubtful") for s in settled)


def _with_doubt[R: (Statement, Found)](session: _Session, result: R) -> R:
    """Never call an answer sure when a quote stands beside words meant for an AI."""
    if any(is_beside(q.start, q.end, session.planted) for q in result.quotes):
        return replace(result, support="doubtful")
    return result


_LEAD_WEIGHT: Final = 0.5
"""A fact of the right kind counts as half of the best score. A second kind counts once more."""


def _kinds_in(span: Span, useful: Sequence[Lead]) -> int:
    return min(2, len({f.kind.split(".")[0] for f in useful if span.overlaps(f.span)}))


_FILLER: Final = frozenset(["a", "an", "and", "it", "is", "of", "that", "the", "this", "to"])


def _repeats(new: str, old: str) -> bool:
    """Return whether a statement only says again, in the same order, a stretch of another one.

    One word can turn the meaning round ("may assign", "may not assign"), so only filler
    words may differ.
    """
    said, known = (
        [
            word
            for word in re.findall(r"\w+(?:[.,]\d+)*|[^\w\s.,;:]", text.casefold())
            if word not in _FILLER
        ]
        for text in (new, old)
    )
    return any(
        known[start : start + len(said)] == said for start in range(len(known) - len(said) + 1)
    )


_WHICH_CLAUSE: Final = re.compile(
    r"\b(?:which|what|where)\b[^.?!]{0,40}\b(?:clause|section|article|paragraph|provision)s?\b",
    re.IGNORECASE,
)


def _with_numbers(question: str, kept: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """Name the clause when that is the question. Code reads the number, not the model."""
    if not _WHICH_CLAUSE.search(question):
        return kept
    named = []
    for statement in kept:
        numbers = dict.fromkeys(q.clause for q in statement.quotes if q.clause)
        missing = [
            n
            for n in numbers
            if not re.search(rf"(?<![\w.]){re.escape(n)}(?!\w|\.\d)", statement.text)
        ]
        named.append(
            replace(statement, text=f"{statement.text} ({', '.join(missing)})")
            if missing
            else statement
        )
    return tuple(named)


_WORD: Final = re.compile(r"[^\W\d_]{4,}")
_FIGURE: Final = re.compile(r"\d+(?:[.,]\d+)*")
_NAME_WORD: Final = re.compile(r"[^\W_]+")
_SPACE_LEFT: Final = re.compile(
    r"_{3,}|\.{5,}|\u2026{2,}|\[[^\]\w]*\]|\[(?:insert|name|date)\b", re.I
)


def _figures(text: str) -> set[object]:
    """Keep plain figures and blank fields as well as amounts with their units."""
    figures: set[object] = {
        *_FIGURE.findall(text),
        *readings_money(text),
        *readings_percent(text),
        *readings_duration(text),
        *readings_date(text),
    }
    if _SPACE_LEFT.search(text):
        figures.add("_")
    return figures


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def _lost_detail(old: str, now: Sequence[str], names: bool) -> bool:
    """Check each statement on the same evidence, keeping the units of each figure."""
    if old in now:
        return False
    if condition_words(old) - {w for s in now for w in condition_words(s)}:
        return True
    if names:
        # A party may come first, or have initials, a digit or a capital inside the name.
        needed = {
            w.casefold() for w in _NAME_WORD.findall(old) if any(c.isupper() for c in w)
        } - _FILLER
        if needed - {w.casefold() for s in now for w in _NAME_WORD.findall(s)}:
            return True
    figures = _figures(old)
    return bool(figures and figures - {f for s in now for f in _figures(s)})


def _says_all(text: str, statement: Verified[Statement]) -> bool:
    """Require every condition word as well as nearly all longer words of the quotes."""
    parts = [text[p.shown.start : p.shown.end] for p in statement.proofs]
    if {w for part in parts for w in condition_words(part)} - condition_words(statement.said):
        return False
    quoted = {w.lower() for part in parts for w in _WORD.findall(part)}
    return len(quoted & _words(statement.said)) >= _MOST_WORDS * len(quoted)


def _placed(session: _Session, item: Pointed, pieces: Sequence[Span]) -> tuple[Pointed, str]:
    """Let the outline name the clauses that the model pointed at, if they have numbers."""
    text = session.checker.view.text
    numbers = set(item.pieces)
    name = session.places.name([pieces[n - 1] for n in item.pieces])
    if name is None:
        return item, ""
    for number in item.pieces:
        # A number that stands on a line of its own is no quote without what follows it.
        piece = pieces[number - 1]
        if (
            number < len(pieces)
            and len(text[piece.start : piece.end].split()) < _FEWEST_WORDS
            and session.places.continues(piece, pieces[number])
        ):
            numbers.add(number + 1)
    return replace(item, pieces=tuple(sorted(numbers)), said=f"{name}."), name


def _with_heading(checker: Checker, span: Span) -> str:
    heading = checker.heading(span)
    words = checker.view.text[span.start : span.end]
    return f"(in: {heading})\n{words}" if heading else words


def _document(document: str | Document) -> Document:
    return document if isinstance(document, Document) else Document(document)


def _questions(questions: Iterable[str]) -> tuple[str, ...]:
    if isinstance(questions, str):
        raise TypeError("give a list of questions, not one string")
    asked = tuple(questions)
    if not all(isinstance(question, str) and question.strip() for question in asked):
        raise ValueError("a question must be text and not blank")
    return asked


def _texts(data: object) -> Iterable[str]:
    """Yield every text inside a schema as it is, without the escapes ``repr`` would add."""
    if isinstance(data, str):
        yield data
    elif isinstance(data, Mapping):
        for key, value in data.items():
            yield from _texts(key)
            yield from _texts(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from _texts(value)


def _query(fields: Iterable[Field]) -> str:
    return " ".join(f"{f.name.replace('_', ' ')} {f.description}" for f in fields)


def _once[T](items: Iterable[Verified[T]]) -> tuple[Verified[T], ...]:
    """Drop repeats that come from the passage two windows share.

    The same quote may prove two different statements, so those are both kept.
    """
    kept: dict[tuple[str, tuple[Span, ...]], Verified[T]] = {}
    for item in items:
        spans = tuple(sorted(p.quote.span for p in item.proofs))
        kept.setdefault((item.said, spans), item)
    return tuple(kept.values())


def _said_once(items: Iterable[Verified[Statement]]) -> tuple[Verified[Statement], ...]:
    """Merge statements that say the same, and keep the quotes of all of them."""
    kept: list[Verified[Statement]] = []
    for item in items:
        for place, old in enumerate(kept):
            if _repeats(item.said, old.said):
                quotes = dict.fromkeys((*old.result.quotes, *item.result.quotes))
                kept[place] = replace(
                    old,
                    result=replace(old.result, quotes=tuple(quotes)),
                    proofs=tuple(dict.fromkeys((*old.proofs, *item.proofs))),
                )
                break
        else:
            kept.append(item)
    return tuple(kept)


def _same_values(items: Iterable[Verified[Found]]) -> tuple[Verified[Found], ...]:
    """Merge results with the same value and keep all of their quotes."""
    kept: dict[tuple[type, FieldValue], Verified[Found]] = {}
    for item in items:
        value = item.result.value
        key = (type(value), " ".join(value.split()) if isinstance(value, str) else value)
        old = kept.get(key)
        if old is None:
            kept[key] = item
            continue
        new = [p for p in item.proofs if p.quote not in old.result.quotes]
        quotes = (*old.result.quotes, *(p.quote for p in new))
        kept[key] = replace(
            old, result=replace(old.result, quotes=quotes), proofs=(*old.proofs, *new)
        )
    return tuple(kept.values())


def _codes[T](outcomes: Iterable[_Outcome[T]]) -> list[str]:
    codes = []
    for outcome in outcomes:
        codes += [problem.code for problem in outcome.problems]
        codes += outcome.notes
        if outcome.failure:
            codes += [outcome.failure, "part_not_read"]
    return codes


_NONSPACE: Final = re.compile(r"\S")


def _covers(text: str, shown: Sequence[Span]) -> bool:
    """Whether the gaps between the merged spans are all whitespace."""
    end = 0
    for span in shown:
        if _NONSPACE.search(text, end, span.start):
            return False
        end = span.end
    return _NONSPACE.search(text, end) is None


def _coverage[T](
    session: _Session, outcomes: Sequence[_Outcome[T]]
) -> tuple[tuple[Span, ...], bool]:
    """Return what was read, in source positions, and whether it was everything."""
    view = session.checker.view
    windows = [s for o in outcomes if not o.failure for s in o.window.spans]
    shown = merge_spans((*windows, *session.extra))
    complete = not any(o.failure for o in outcomes) and _covers(view.text, shown)
    return tuple(view.to_source(s.start, s.end) for s in shown), complete


def _status[T](
    outcomes: Sequence[_Outcome[T]], answered: bool, refused: bool, read_all: bool
) -> Status:
    if answered:
        return "answered"
    if refused or any(o.problems for o in outcomes):
        return "withheld"
    if outcomes and all(o.failure for o in outcomes):
        return "failed"
    return "not_found" if read_all else "not_found_in_part_read"


# Shortcuts


def ask(
    document: str | Document,
    question: str,
    *,
    model: Model,
    facts: Iterable[Fact] = (),
    hints: ChooseHints | Literal["facts"] | None = "facts",
    **options: Any,
) -> Answer:
    """Answer one question about a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).ask(document, question, facts=facts, hints=hints)


def ask_many(
    document: str | Document,
    questions: Iterable[str],
    *,
    model: Model,
    facts: Iterable[Fact] = (),
    hints: ChooseHints | Literal["facts"] | None = "facts",
    **options: Any,
) -> tuple[Answer, ...]:
    """Answer several questions about a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).ask_many(document, questions, facts=facts, hints=hints)


def fill(
    document: str | Document,
    fields: Iterable[Field],
    *,
    model: Model,
    facts: Iterable[Fact] = (),
    **options: Any,
) -> Filled:
    """Find the value of each field in a document. Options are those of :class:`Asker`."""
    return Asker(model, **options).fill(document, fields, facts=facts)
