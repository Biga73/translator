from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..documents.epub import Chapter
from ..documents.inline import strip_tokens

CAP = r"[A-ZÀ-ÖØ-Þ]"
WORD = r"[\w’'’-]*"

# Слова, которые могут стоять перед именем в начале предложения и не являются
# его частью. Детерминанты (The, A, This) НЕ срезаются: они бывают частью
# прозвищ и названий («The Swede», «The Newspaper»).
LEADING_NOISE = {
    "but", "and", "so", "as", "if", "then", "when", "while", "after", "before",
    "yet", "still", "perhaps", "maybe", "yes", "no", "oh", "well", "now", "here",
    "there", "however", "although", "though", "because", "he", "she", "it",
    "they", "we", "you", "i", "his", "her", "their", "my", "your", "our", "its",
    "him", "them", "us", "me", "myself", "himself", "herself", "themselves",
    "may", "must", "can", "could", "would", "should", "will", "shall", "do",
    "does", "did", "have", "has", "had", "was", "were", "is", "are", "am", "be",
    "this", "that", "these", "those", "such", "some", "any", "all", "both",
    "each", "every", "many", "most", "more", "another", "other", "just", "only",
    "even", "also", "not", "never", "always", "often", "sometimes",
    "mr", "mrs", "ms", "dr", "prof", "sir", "madam", "miss", "mister",
    "i'm", "i've", "i'll", "i'd",
}

STOPWORDS = LEADING_NOISE | {
    "the", "a", "an", "in", "on", "at", "by", "for", "from", "with", "of", "to",
    "into", "over", "under", "about", "against", "between", "through", "during",
    "above", "below", "up", "down", "out", "off", "than", "what", "why", "how",
    "who", "whom", "whose", "which", "where", "when", "while", "one", "two",
    "god", "lord", "sir", "madam", "mister", "mrs", "mr", "ms", "dr", "st",
}

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "no", "vol",
    "col", "gen", "lt", "capt", "sgt", "rev", "hon", "mt", "ft", "st", "ave",
    "u.s", "a.m", "p.m", "e.g", "i.e",
}

PHRASE_RE = re.compile(
    rf"\b{CAP}{WORD}(?:[ \t]+(?:of|the|de|da|di|du|des|del|van|von|la|le)[ \t]+{CAP}{WORD}"
    rf"|[ \t]+{CAP}{WORD})+"
)

TOKEN_RE = re.compile(rf"{CAP}{WORD}")
LOWER_RE = re.compile(r"\b[a-z][a-z’'’-]*")
LOWER_WORD_RE = re.compile(r"(?<![A-Za-z])[a-z][a-z’'’-]*")

# Служебные и повествовательные слова: пара из них почти никогда не бывает
# термином. Содержательные слова (heavy, black, water) здесь намеренно
# отсутствуют — иначе пропадёт «heavy water».
COMMON_WORDS = {
    "said", "say", "says", "saying", "know", "knew", "known", "think", "thought",
    "want", "wanted", "need", "needed", "going", "went", "gone", "get", "gets",
    "got", "getting", "make", "makes", "made", "take", "takes", "took", "taken",
    "come", "comes", "came", "look", "looks", "looked", "see", "sees", "saw",
    "seen", "tell", "tells", "told", "ask", "asks", "asked", "give", "gives",
    "gave", "given", "put", "puts", "keep", "keeps", "kept", "let", "lets",
    "seem", "seems", "seemed", "feel", "feels", "felt", "try", "tries", "tried",
    "use", "uses", "used", "find", "finds", "found", "turn", "turns", "turned",
    "thing", "things", "time", "times", "way", "ways", "day", "days", "night",
    "nights", "man", "men", "woman", "women", "people", "person", "someone",
    "something", "nothing", "everyone", "anyone", "much", "many", "very",
    "only", "again", "around", "through", "another", "other", "same", "own",
    "few", "been", "ago", "later", "enough", "able", "having", "caught", "sight",
    "far", "away", "either", "side", "toward", "towards", "behind", "general",
    "close", "minutes", "moments", "hours", "years", "weeks", "meters", "miles",
    "steps", "hundred", "thousand",
}


@dataclass
class Candidate:
    text: str
    count: int
    kind: str
    variants: list[str] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "count": self.count,
            "kind": self.kind,
            "variants": self.variants,
            "contexts": self.contexts,
        }


def split_sentences(text: str) -> list[str]:
    starts = [0]
    for match in re.finditer(r"[.!?…]+[\"'”’)]?[ \t]+", text):
        before = text[max(0, match.start() - 24) : match.start()]
        word = re.search(r"([A-Za-z.]+)$", before)
        if word and word.group(1).lower().rstrip(".") in ABBREVIATIONS:
            continue
        next_index = match.end()
        following = text[next_index : next_index + 1]
        if following and (following.isupper() or following in "\"'“‘"):
            starts.append(next_index)
    parts: list[str] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        sentence = text[start:end].strip()
        if sentence:
            parts.append(sentence)
    return parts


def _normalize(token: str) -> str:
    token = token.strip(" \t.,;:!?()[]{}\"“”«»")
    lowered = token.casefold()
    for suffix in ("’s", "'s"):
        if lowered.endswith(suffix):
            token = token[: -len(suffix)]
            break
    return token.strip(" \t.,;:!?()[]{}\"“”«»-–—").rstrip("’'")


def _clean_phrase(phrase: str) -> str:
    words = phrase.split()
    while len(words) > 1 and _normalize(words[0]).casefold() in LEADING_NOISE:
        words.pop(0)
    # «The Institut du Radium» и «Institut du Radium» — одна сущность,
    # а «The Swede» — прозвище, где артикль значим.
    if len(words) >= 3 and _normalize(words[0]).casefold() in {"the", "a", "an"}:
        words.pop(0)
    elif (
        len(words) == 2
        and _normalize(words[0]).casefold() in {"the", "a", "an"}
        and _normalize(words[1]).isupper()
    ):
        words.pop(0)
    return _normalize(" ".join(words))


def _sentence_for(sentence: str, limit: int = 260) -> str:
    sentence = " ".join(sentence.split())
    return sentence if len(sentence) <= limit else sentence[: limit - 1] + "…"


def _is_stopword(text: str) -> bool:
    normalized = text.casefold().replace("’", "'")
    if normalized in STOPWORDS:
        return True
    return all(word.casefold().replace("’", "'") in STOPWORDS for word in text.split())


def _lowercase_occurrences(text: str, phrase: str) -> int:
    pattern = re.compile(re.escape(phrase), re.IGNORECASE)
    return sum(1 for match in pattern.finditer(text) if match.group(0)[:1].islower())


def index_text(text: str, min_count: int = 2, max_contexts: int = 2) -> list[Candidate]:
    lower_counter = Counter(LOWER_RE.findall(text))
    entries: dict[str, Candidate] = {}
    surfaces: dict[str, Counter[str]] = {}
    contexts: dict[str, list[str]] = {}

    def add(key: str, display: str, kind: str) -> Candidate:
        candidate = entries.get(key)
        if candidate is None:
            candidate = Candidate(text=display, count=0, kind=kind)
            entries[key] = candidate
            surfaces[key] = Counter()
        candidate.count += 1
        surfaces[key][display] += 1
        return candidate

    sentences = split_sentences(text)
    for sentence in sentences:
        phrase_spans: list[tuple[int, int]] = []
        for match in PHRASE_RE.finditer(sentence):
            cleaned = _clean_phrase(match.group(0))
            if not cleaned or " " not in cleaned or _is_stopword(cleaned):
                continue
            key = cleaned.casefold()
            add(key, cleaned, "multiword")
            if len(contexts.get(key, [])) < max_contexts:
                snippet = _sentence_for(sentence)
                bucket = contexts.setdefault(key, [])
                if snippet not in bucket:
                    bucket.append(snippet)
            phrase_spans.append((match.start(), match.end()))

        tokens = list(TOKEN_RE.finditer(sentence))
        for token_match in tokens:
            if any(start <= token_match.start() < end for start, end in phrase_spans):
                continue
            surface = token_match.group(0)
            cleaned = _normalize(surface)
            if len(cleaned) < 2 or _is_stopword(cleaned):
                continue
            # Первое слово предложения обычно не имя, если само слово
            # встречается строчными в других местах текста.
            prefix = sentence[: token_match.start()]
            sentence_start = re.search(r"[A-Za-z]", prefix) is None
            if sentence_start and cleaned.casefold() in lower_counter:
                continue
            key = cleaned.casefold()
            add(key, cleaned, "acronym" if cleaned.isupper() else "word")
            if len(contexts.get(key, [])) < max_contexts:
                snippet = _sentence_for(sentence)
                bucket = contexts.setdefault(key, [])
                if snippet not in bucket:
                    bucket.append(snippet)

    result: list[Candidate] = []
    for key, candidate in entries.items():
        if candidate.count < min_count:
            continue
        display = max(surfaces[key].items(), key=lambda item: (item[1], len(item[0])))[0]
        normalized = _normalize(display)
        if candidate.kind == "multiword":
            lowercase_count = _lowercase_occurrences(text, normalized)
        else:
            lowercase_count = lower_counter.get(normalized.casefold(), 0)
        if lowercase_count >= max(2, candidate.count):
            continue
        candidate.text = normalized
        candidate.variants = sorted(surfaces[key])
        candidate.contexts = contexts.get(key, [])
        result.append(candidate)
    result.sort(key=lambda item: (-item.count, item.text.casefold()))
    return result


def adjacent_runs(sentence: str) -> list[list[re.Match[str]]]:
    """Максимальные серии соседних строчных слов: между соседями — только
    пробелы и табы.

    N-грамма обязана быть соседствами исходника. Пропущенный между словами
    токен («heavy John water» без John), знак («heavy, cold water») или
    перенос строки (слова из разных блоков) разрывают серию — иначе ложная
    «heavy water» собиралась бы из несмежных слов.
    """
    runs: list[list[re.Match[str]]] = []
    run: list[re.Match[str]] = []
    for match in LOWER_WORD_RE.finditer(sentence):
        if run and re.search(r"[^ \t]", sentence[run[-1].end() : match.start()]):
            runs.append(run)
            run = []
        run.append(match)
    if run:
        runs.append(run)
    return runs


def lowercase_candidates(
    text: str,
    min_count: int = 8,
    max_n: int = 3,
    limit: int = 200,
) -> list[Candidate]:
    """Строчные термины («heavy water»): заглавные кандидаты их не ловят."""
    counter: Counter[str] = Counter()
    surfaces: dict[str, Counter[str]] = {}
    contexts: dict[str, list[str]] = {}

    for sentence in split_sentences(text):
        for run in adjacent_runs(sentence):
            words = [match.group(0) for match in run]
            for size in range(2, max_n + 1):
                for start in range(len(words) - size + 1):
                    gram = words[start : start + size]
                    folded = [word.casefold().replace("’", "'") for word in gram]
                    if any(len(word) < 3 for word in folded):
                        continue
                    if any("'" in word for word in folded):
                        continue
                    if any(word in STOPWORDS or word in COMMON_WORDS for word in folded):
                        continue
                    phrase = " ".join(gram)
                    key = phrase.casefold()
                    counter[key] += 1
                    surfaces.setdefault(key, Counter())[phrase] += 1
                    if key not in contexts:
                        contexts[key] = [_sentence_for(sentence)]

    result = [
        Candidate(
            text=max(surfaces[key].items(), key=lambda item: (item[1], len(item[0])))[0],
            count=count,
            kind="term",
            variants=sorted(surfaces[key]),
            contexts=contexts.get(key, []),
        )
        for key, count in counter.items()
        if count >= min_count
    ]
    result.sort(key=lambda item: (-item.count, item.text.casefold()))
    return result[:limit]


def _book_text(chapters: list[Chapter]) -> str:
    """Текст книги для индексатора: блоки через перенос строки.

    Пробелы внутри блока схлопываются — как это делает читалка, поэтому
    «heavy\nwater» внутри абзаца остаётся соседями. Перенос между блоками
    сохраняется: он граница абзаца, и n-грамма через него не собирается
    (adjacent_runs разрывает серию на не-пробельном знаке).
    """
    return "\n".join(
        " ".join(strip_tokens(block).split())
        for chapter in chapters
        for block in chapter.texts()
    )


def index_book(
    chapters: list[Chapter],
    min_count: int = 2,
    lowercase_min_count: int = 8,
    max_lowercase: int = 200,
) -> list[Candidate]:
    text = _book_text(chapters)
    candidates = index_text(text, min_count=min_count)
    if lowercase_min_count > 0:
        known = {candidate.text.casefold() for candidate in candidates}
        candidates.extend(
            candidate
            for candidate in lowercase_candidates(text, lowercase_min_count, limit=max_lowercase)
            if candidate.text.casefold() not in known
        )
    candidates.sort(key=lambda item: (-item.count, item.text.casefold()))
    return candidates


def book_stats(chapters: list[Chapter]) -> tuple[int, int]:
    text = _book_text(chapters)
    return len(text), len(text.split())


def save_candidates(
    candidates: list[Candidate],
    path: str | Path,
    source: str,
    sha256: str,
    chars: int,
    words: int,
    min_count: int,
) -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": source,
        "sha256": sha256,
        "chars": chars,
        "words": words,
        "min_count": min_count,
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_candidates(path: str | Path) -> tuple[list[Candidate], dict]:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: ожидался JSON-объект с кандидатами")
    candidates = []
    for item in data.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        candidates.append(
            Candidate(
                text=text,
                count=int(item.get("count") or 0),
                kind=str(item.get("kind") or ""),
                variants=[str(value) for value in item.get("variants") or []],
                contexts=[str(value) for value in item.get("contexts") or []],
            )
        )
    meta = {key: data.get(key) for key in ("source", "sha256", "chars", "words", "min_count")}
    return candidates, meta
