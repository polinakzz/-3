"""
Dialogue dataset — dialogues.txt (отфильтрованный датасет Koziev, ~140K пар).

Формат файла: блоки разделены пустой строкой, каждый блок:
  - Вопрос
  - Ответ

Поиск ответа: word-F1 по леммам (инвертированный индекс).
  F1 >= MIN_F1: оба направления совпадают ≥ 75% → связный ответ.
  Если совпадения нет → возвращает None → генератор в responses.py.
"""
import os
import re
import logging
from collections import defaultdict

import numpy as np

from nlp import lemmatize

logger = logging.getLogger(__name__)

MIN_F1    = 0.75   # порог совпадения (был 0.90 для Козиева; 0.75 достаточно для куратного датасета)
MAX_PAIRS = 150_000

_questions_raw: list[str] = []
_questions_lem: list[str] = []
_questions_lem_words: list[frozenset] = []   # предподготовленные множества слов
_answers: list[str] = []

# Быстрый путь: точное совпадение по очищенному тексту вопроса
_exact: dict[str, int] = {}

# Инвертированный индекс: слово → список индексов пар
_inv_index: dict[str, list[int]] = defaultdict(list)

_loaded = False

# Пост-фильтр плохих ответов
_BAD_ANSWER = re.compile(
    r'(?:^(?:уходи|убирайся|пошёл вон|пошел вон|проваливай)|'
    r'ты\s+мой\s+\w+|ты\s+моя\s+\w+|'
    r'\b(?:обернусь|превращусь|оборачусь)\b|'
    r'[А-ЯЁ][а-яё]{2,},\s+ты\s+мой|'
    r'по\s+(?:его|её|ее)\s+\w+|'
    r'что\s+(?:его|её|ее|ему|ей)\s|'
    r',\s*мам[аы]?\.?\s*$|'
    r'ты\s+уже\s+[а-яё]+(ла|лась)\b|'
    r'\bон\s+(?:будет|тебе|вам)\b|'              # "он тебе расскажет", "он будет петь"
    r'\b(?:епрст|япт|ёпт|нафиг|накрылся|накрылась)\b|'
    r'\bэпизод\b|'                               # съёмочная площадка / ТВ контекст
    r'придётся\s+переснимать|придется\s+переснимать|'
    r'^[А-ЯЁ][а-яё]+ли\s+и\s+[а-яё]+ли\b|'    # "Ломали и растаскивали" (прош. мн.ч.)
    r'(?:жижа|слизь|гной|блевот|рвот|вонял|портсигар))',
    re.I,
)

# Имя собственное в середине предложения: после строчной буквы или запятой → CapWord
_MID_PROPER = re.compile(r'(?:[а-яё,]\s+)([А-ЯЁ][а-яё]{2,})')

# Разрешённые слова с заглавной в середине (не имена персонажей)
_NOT_A_NAME = {
    # Служебные слова
    'вот', 'вон', 'так', 'нет', 'да', 'ну', 'не', 'же', 'бы', 'то', 'ли',
    'всё', 'всех', 'весь', 'вся', 'все', 'она', 'они', 'оно', 'его', 'её',
    'им', 'их', 'это', 'этот', 'эта', 'тот', 'та', 'того', 'той', 'там',
    'туда', 'тут', 'здесь', 'сюда', 'потом', 'теперь', 'сейчас', 'ещё',
    'уже', 'тоже', 'даже', 'ведь', 'хотя', 'когда', 'если', 'что', 'как',
    # Географические названия (встречаются в ответах про доставку)
    'россия', 'россии', 'россию', 'россией', 'российской', 'российская',
    'москва', 'москвы', 'москве', 'москву', 'москвой',
    'питер', 'питера', 'питере', 'питером',
    'петербург', 'петербурга', 'петербурге', 'петербургу',
    'новосибирск', 'новосибирска', 'новосибирске',
    'екатеринбург', 'екатеринбурге', 'екатеринбурга',
    'краснодар', 'краснодаре', 'краснодара',
    # Названия организаций/сервисов в ответах
    'почта', 'почты', 'почте', 'почтой', 'почту',
    'тоффи',
}

# Третье лицо в начале ответа
_THIRD_PERSON_START = re.compile(r'^(?:Его|Её|Ему|Ей|Им|Их|По\s+его|По\s+её|Теперь\s+он|Теперь\s+она)\b', re.I)

# Разрешённые слова с заглавной в начале (не имена)
_ALLOWED_STARTS = {
    'нет', 'да', 'хорошо', 'конечно', 'наверное', 'может', 'ладно', 'возможно',
    'понятно', 'не', 'ну', 'ой', 'эх', 'ах', 'всё', 'уже', 'вот', 'ещё',
    'тогда', 'если', 'так', 'надо', 'можно', 'нельзя', 'думаю', 'знаю',
    'слушай', 'смотри', 'подожди', 'стой', 'иди', 'пойдём', 'хватит',
    'извини', 'спасибо', 'пожалуйста', 'честно', 'правда', 'весь', 'вся',
    'потому', 'ничего', 'понял', 'понятно', 'хочу', 'хочешь', 'когда',
}


def _is_bad_answer(text: str) -> bool:
    t = text.strip()
    if _BAD_ANSWER.search(t):
        return True
    # Имена собственные в середине предложения
    for m in _MID_PROPER.finditer(t):
        word = m.group(1).lower()
        if word not in _NOT_A_NAME and len(word) >= 3:
            return True
    if _THIRD_PERSON_START.match(t):
        return True
    # Вокатив в начале: "Имя, ты/он/иди/…" — имя+запятая+местоимение/глагол
    m = re.match(
        r'^([А-ЯЁ][а-яёА-ЯЁ]{1,14}),\s+'
        r'(?:ты|вы|я|он|она|они|мы|иди|пойди|стой|скажи|помоги|послушай|смотри|подожди|брось|хватит|ну)',
        t, re.I,
    )
    if m and m.group(1).lower() not in _ALLOWED_STARTS:
        return True
    return False


def _clean(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r'[^\w\s]', '', text, flags=re.UNICODE)
    return re.sub(r'\s+', ' ', text).strip()


def _meaningful_words(lem: str) -> frozenset:
    """Слова длиной >= 3 символа — основа для F1."""
    return frozenset(w for w in lem.split() if len(w) >= 3)


def _word_f1(user_words: frozenset, db_words: frozenset) -> float:
    if not user_words or not db_words:
        return 0.0
    common = len(user_words & db_words)
    if not common:
        return 0.0
    precision = common / len(user_words)   # доля слов пользователя найденных в базе
    recall    = common / len(db_words)     # доля слов базы найденных у пользователя
    return 2 * precision * recall / (precision + recall)


def load(path: str = 'dialogues.txt'):
    global _loaded

    if _loaded:
        return

    if not os.path.exists(path):
        logger.warning('dialogues.txt не найден — поиск по диалогам недоступен.')
        _loaded = True
        return

    seen: set[str] = set()
    logger.info('Loading %s …', path)
    with open(path, encoding='utf-8') as f:
        content = f.read()

    for block in content.split('\n\n'):
        if len(_questions_raw) >= MAX_PAIRS:
            break
        lines = block.split('\n')[:2]
        if len(lines) != 2:
            continue
        q_raw = lines[0][2:] if lines[0].startswith('- ') else lines[0]
        a_raw = lines[1][2:] if lines[1].startswith('- ') else lines[1]
        q = _clean(q_raw)
        a = a_raw.strip()
        if not q or not a or q in seen:
            continue
        seen.add(q)
        _questions_raw.append(q)
        _answers.append(a)

    logger.info('Loaded %d pairs.', len(_questions_raw))

    if not _questions_raw:
        logger.warning('dialogues.txt пуст или неверный формат.')
        _loaded = True
        return

    logger.info('Lemmatising %d questions …', len(_questions_raw))
    for i, q in enumerate(_questions_raw):
        lem = lemmatize(q)
        _questions_lem.append(lem)
        words = _meaningful_words(lem)
        _questions_lem_words.append(words)
        for w in words:
            _inv_index[w].append(i)
        # Индекс точного совпадения (по очищенному тексту)
        if q not in _exact:
            _exact[q] = i

    _loaded = True
    logger.info('Dialogue index ready: %d pairs, %d unique words.',
                len(_answers), len(_inv_index))


def find_answer(phrase: str, lemmatised: str | None = None) -> str | None:
    if not _loaded or not _answers:
        return None

    cleaned = _clean(phrase)

    # Точное совпадение (быстрый путь: однословные фразы, приветствия и т.п.)
    if cleaned in _exact:
        ans = _answers[_exact[cleaned]]
        if not _is_bad_answer(ans):
            return ans

    lem = lemmatised if lemmatised is not None else lemmatize(cleaned)
    user_words = _meaningful_words(lem)

    if len(user_words) < 2:
        return None

    # Кандидаты из инвертированного индекса (пары, разделяющие ≥ 1 слово с пользователем)
    word_hits: dict[int, int] = defaultdict(int)
    for w in user_words:
        for idx in _inv_index.get(w, []):
            word_hits[idx] += 1

    candidates = [idx for idx, cnt in word_hits.items() if cnt >= 1]
    if not candidates:
        return None

    # Перебираем топ по F1, берём первый ответ прошедший пост-фильтр
    scored = []
    for idx in candidates:
        f1 = _word_f1(user_words, _questions_lem_words[idx])
        if f1 >= MIN_F1:
            scored.append((f1, idx))
    scored.sort(reverse=True)

    for _, idx in scored[:10]:
        ans = _answers[idx]
        if not _is_bad_answer(ans):
            return ans

    return None
