"""
NLP module — весь конвейер в одном файле:
  text processing (Natasha lemmatizer + spell corrector)
  sentiment analysis (lexicon-only, ~28 000 слов)
  emotion trajectory (LinearRegression trend)
  intent + topic classifiers (LinearSVC / LogisticRegression)
  full pipeline (clean → spell → lemma → intent → tone → topics)

Публичный API
-------------
lemmatize(text)           -> str
correct_phrase(text)      -> str
set_vocab(words)
extend_vocab(words)

analyze(text)             -> float          # sentiment score [-1,+1]
classify(text)            -> (tone, score)
score_only(text)          -> float
label_only(text)          -> str
proba_dict(text)          -> dict
label(score)              -> str            # positive/neutral/negative

emotion_analyse(scores)   -> dict
tone_apply(...)           -> str
reset_crisis(user_id)

intent_classifier         — .train(), .predict_proba(), .get_response(), ...
topic_classifier          — .classify(), .top_topic()

NLPResult                 — dataclass with all pipeline outputs
process(text)             -> NLPResult
"""
import csv
import os
import random
import re
from dataclasses import dataclass, field

import numpy as np
from natasha import MorphVocab, NewsEmbedding, NewsMorphTagger, Doc, Segmenter
from rapidfuzz.distance import Levenshtein
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Text processing (lemmatizer + spell corrector)
# ══════════════════════════════════════════════════════════════════════════════

_segmenter    = Segmenter()
_morph_vocab  = MorphVocab()
_emb          = NewsEmbedding()
_morph_tagger = NewsMorphTagger(_emb)


def lemmatize(text: str) -> str:
    doc = Doc(text)
    doc.segment(_segmenter)
    doc.tag_morph(_morph_tagger)
    for token in doc.tokens:
        token.lemmatize(_morph_vocab)
    return ' '.join(t.lemma for t in doc.tokens)


_vocab: list[str] = []
_extra: set[str]  = set()


def set_vocab(words: list[str]):
    """Replace core vocab (called by classifiers). Merges _extra words."""
    global _vocab
    _vocab = list(set(words) | _extra)


def extend_vocab(words):
    """Add words without replacing existing vocab (called by KB, FAQ)."""
    global _vocab, _extra
    new = set(w for w in words if w not in _extra)
    _extra.update(new)
    if _vocab:
        existing_set = set(_vocab)
        _vocab.extend(w for w in new if w not in existing_set)


def correct_word(word: str, max_dist: int = 2) -> str:
    """Return closest vocab word within max_dist edits, else word as-is."""
    if not _vocab or word in _vocab:
        return word
    best_word, best_dist = word, max_dist + 1
    for candidate in _vocab:
        d = Levenshtein.distance(word, candidate, score_cutoff=max_dist)
        if d <= max_dist and d < best_dist:
            best_dist = d
            best_word = candidate
    return best_word


def correct_phrase(phrase: str) -> str:
    return ' '.join(correct_word(w) for w in phrase.split())


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Sentiment analysis (lexicon-only, kartaslov emo_dict)
# ══════════════════════════════════════════════════════════════════════════════

_BUILTIN_SENT: dict[str, float] = {
    'хорошо': 0.7,   'отлично': 1.0,   'замечательно': 1.0, 'супер': 0.9,
    'класс': 0.8,    'круто': 0.8,      'люблю': 0.9,        'нравится': 0.7,
    'прекрасно': 0.9,'рад': 0.7,        'спасибо': 0.6,      'весело': 0.8,
    'вкусно': 0.9,   'обожаю': 1.0,     'ура': 1.0,
    'плохо': -0.7,   'ужасно': -1.0,    'грустно': -0.6,     'злой': -0.8,
    'ненавижу': -1.0,'надоело': -0.7,   'скучно': -0.5,      'устал': -0.4,
    'расстроен': -0.7,'тоскливо': -0.6, 'одиноко': -0.5,
    'нормально': 0.0,'ладно': 0.0,      'понял': 0.0,
    'боюсь': -0.5,   'тревожно': -0.5,  'беспокоюсь': -0.4,
    'удивительно': 0.4, 'неожиданно': 0.3, 'вау': 0.7,
    'благодарен': 0.8, 'признателен': 0.7,
}

_lex: dict[str, float] = {}


def _load_lex():
    global _lex
    path = os.path.join(os.path.dirname(__file__), 'data', 'emo_dict.csv')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                try:
                    word = row.get('term', row.get('word', '')).strip().lower()
                    pstv = float(row.get('pstv', 0) or 0)
                    ngtv = float(row.get('ngtv', 0) or 0)
                    if word:
                        _lex[word] = round(pstv - ngtv, 4)
                except (KeyError, ValueError):
                    pass
    if not _lex:
        _lex = dict(_BUILTIN_SENT)


_load_lex()

_ANGER_RE    = re.compile(
    r'\b(злюсь|бесит|достало|ненавижу|раздражает|злой|зол|зла|'
    r'в бешенстве|гнев|ярость|возмущён|возмущена|идиот|отстой|'
    r'расстроил|расстроила|расстроен|расстроена|ужасный|кошмар)\b', re.I)
_ANXIETY_RE  = re.compile(
    r'\b(боюсь|переживаю|тревожно|беспокоюсь|страшно|нервничаю|тревога|паника)\b', re.I)
_SURPRISE_RE = re.compile(
    r'\b(вау|ого|ничего себе|неожиданно|удивительно|поразительно|серьёзно)\b', re.I)
_GRATITUDE_RE = re.compile(
    r'\b(спасибо|благодарю|признателен|признательна|благодарен|благодарна)\b', re.I)
_SADNESS_RE  = re.compile(
    r'\b(грустно|грущу|печально|жаль|жалею|жаль что|расстраивает|обидно|плачу|слёзы)\b', re.I)


def analyze(text: str) -> float:
    """Лексический балл ∈ [−1, +1]."""
    words = text.lower().split()
    scored = [_lex[w] for w in words if w in _lex]
    return round(sum(scored) / len(scored), 3) if scored else 0.0


def label(score: float) -> str:
    if score > 0.2:  return 'positive'
    if score < -0.2: return 'negative'
    return 'neutral'


def classify(text: str) -> tuple[str, float]:
    """Возвращает (tone_label, score)."""
    score = max(-1.0, min(1.0, analyze(text)))
    if _ANGER_RE.search(text):    return 'anger',    min(score, -0.2)
    if _SADNESS_RE.search(text):  return 'sadness',  min(score, -0.15)
    if _ANXIETY_RE.search(text):  return 'anxiety',  min(score, -0.1)
    if _SURPRISE_RE.search(text): return 'surprise', max(score, 0.1)
    if _GRATITUDE_RE.search(text):return 'gratitude',max(score, 0.1)
    if score > 0.4:   return 'joy',     score
    if score > 0.1:   return 'neutral', score
    if score >= -0.2: return 'neutral', score
    if score >= -0.45:return 'sadness', score
    return 'anger', score


def score_only(text: str) -> float:
    _, s = classify(text); return s


def label_only(text: str) -> str:
    lbl, _ = classify(text); return lbl


def proba_dict(text: str) -> dict[str, float]:
    tone, _ = classify(text); return {tone: 1.0}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Emotion trajectory + tone-aware response wrapper
# ══════════════════════════════════════════════════════════════════════════════

_MIN_HISTORY        = 3
_CRISIS_THRESHOLD   = -0.45
_CRISIS_CONSECUTIVE = 3


def emotion_analyse(scores: list[float]) -> dict:
    """
    Parameters: scores (newest last).
    Returns dict with: trajectory, crisis, mood_label, avg, trend_slope.
    """
    result = {'trajectory': 'stable', 'crisis': False,
              'mood_label': 'neutral', 'avg': 0.0, 'trend_slope': 0.0}
    if not scores:
        return result

    avg = float(np.mean(scores))
    result['avg'] = round(avg, 3)

    if avg >= 0.35:    result['mood_label'] = 'very_positive'
    elif avg >= 0.12:  result['mood_label'] = 'positive'
    elif avg <= -0.35: result['mood_label'] = 'very_negative'
    elif avg <= -0.12: result['mood_label'] = 'negative'

    if len(scores) >= _CRISIS_CONSECUTIVE:
        if all(s <= _CRISIS_THRESHOLD for s in scores[-_CRISIS_CONSECUTIVE:]):
            result['crisis'] = True

    if len(scores) >= _MIN_HISTORY:
        x = np.arange(len(scores)).reshape(-1, 1)
        y = np.array(scores)
        lr = LinearRegression()
        lr.fit(x, y)
        slope = float(lr.coef_[0])
        result['trend_slope'] = round(slope, 4)
        if slope > 0.04:
            result['trajectory'] = 'improving'
        elif slope < -0.04:
            result['trajectory'] = 'declining'
        elif float(np.std(scores)) > 0.30:
            result['trajectory'] = 'volatile'

    return result


def mood_label_from_score(score: float) -> str:
    if score >= 0.35: return 'very_positive'
    if score >= 0.12: return 'positive'
    if score <= -0.35:return 'very_negative'
    if score <= -0.12:return 'negative'
    return 'neutral'


_PREFIXES: dict[str, tuple[float, float, list[str]]] = {
    'sadness': (-0.20, 0.88, [
        'Понимаю, это непросто. ', 'Сочувствую вам. ', 'Жаль это слышать. ',
        'Мне жаль. Надеюсь, скоро станет лучше. ', 'Слышу вас. ',
        'Это действительно тяжело. ', 'Понимаю ваши чувства. ',
    ]),
    'anger': (-0.18, 0.82, [
        'Понимаю ваше раздражение. ', 'Извините, если что-то пошло не так. ',
        'Постараюсь помочь разобраться. ', 'Слышу вас — это неприятно. ',
        'Понимаю ваше недовольство. ',
    ]),
    'anxiety': (-0.10, 0.85, [
        'Не переживайте — всё решаемо. ',
        'Понимаю вашу тревогу — разберёмся вместе. ',
        'Спокойно, я здесь помогу. ', 'Не волнуйтесь, найдём выход. ',
        'Всё будет хорошо. ',
    ]),
    'joy': (0.25, 0.55, ['😊 ', '🎉 ', 'Отлично! ', 'Здорово! ', 'Как приятно слышать! ']),
    'gratitude': (0.10, 0.92, [
        'Рад помочь! ', 'Пожалуйста! ', 'Всегда пожалуйста! 😊 ',
        'Для этого и здесь. ', 'Обращайтесь, всегда рады! ',
    ]),
    'surprise': (0.10, 0.65, [
        'Интересно, правда? 😊 ', 'Вот так бывает! ',
        'Да, это удивительно! ', 'Мир полон сюрпризов! ',
    ]),
    'negative': (-0.10, 0.70, [
        'Понимаю, не всё идёт по плану. ', 'Это неприятно, но решаемо. ',
    ]),
}

_SUFFIXES: dict[str, tuple[float, list[str]]] = {
    'sadness': (0.75, [
        ' Если хотите поговорить — я здесь.', ' Держитесь! Всё будет хорошо.',
        ' Если нужна поддержка — пишите.', ' Вы не одни.',
        ' Хочется верить, что станет лучше. 🍬',
    ]),
    'anger': (0.55, [
        ' Если что-то не устраивает — скажите, разберёмся.',
        ' Готов помочь всё исправить.',
    ]),
    'anxiety': (0.65, [
        ' Если нужна помощь — только спросите.',
        ' Вместе разберёмся.', ' Вы справитесь, я уверен.',
    ]),
    'negative': (0.50, [' Надеюсь, ситуация скоро улучшится.']),
}

_CRISIS_INSERTS = [
    'Я вижу, что сейчас вам нелегко. Если хочется просто поговорить — я слушаю. '
    'И знаете, иногда маленькое удовольствие — например, вкусная ириска — '
    'может немного поднять настроение. 🍬\n\n',

    'Судя по нашему разговору, у вас сейчас трудный период. '
    'Это нормально — бывает у всех. Я здесь, пишите. '
    'Постараюсь помочь чем смогу. 🤝\n\n',
]

_IMPROVING_NOTES = [
    'Рад, что настроение улучшается! ',
    'Хорошо слышать, что дела идут лучше! ',
    'Видно, что стало получше — отлично! 😊 ',
]

_crisis_notified: set[str] = set()


def tone_apply(
    base: str,
    tone: str,
    score: float,
    trajectory: str = 'stable',
    crisis: bool = False,
    user_id: str = '',
    name: str = '',
) -> str:
    """Wrap base response with tone-appropriate prefix/suffix."""
    result = base

    if crisis and user_id and user_id not in _crisis_notified:
        _crisis_notified.add(user_id)
        intro = _fmt(random.choice(_CRISIS_INSERTS), name)
        return intro + result

    if trajectory == 'improving' and score > 0.15 and random.random() < 0.30:
        result = random.choice(_IMPROVING_NOTES) + result

    if tone in _PREFIXES:
        threshold, prob, phrases = _PREFIXES[tone]
        applies = (
            (tone in ('sadness', 'anger', 'anxiety', 'negative') and score <= threshold)
            or
            (tone in ('joy', 'gratitude', 'surprise') and score >= threshold)
        )
        if applies and random.random() < prob:
            result = _fmt(random.choice(phrases), name) + result

    if tone in _SUFFIXES:
        prob, phrases = _SUFFIXES[tone]
        if score <= -0.10 and random.random() < prob:
            result = result.rstrip() + random.choice(phrases)

    return result


def _fmt(text: str, name: str) -> str:
    if name and '{name}' in text:
        return text.replace('{name}', name)
    return text


def reset_crisis(user_id: str):
    _crisis_notified.discard(user_id)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Intent + topic classifiers
# ══════════════════════════════════════════════════════════════════════════════

_INTENTS_DATA: dict = {
    "greeting": {
        "patterns": [
            "привет", "здравствуй", "здравствуйте", "добрый день", "добрый вечер",
            "доброе утро", "хай", "хэй", "приветствую", "салют", "хелло", "добрый",
            "ку", "приветики", "приветик", "хаюшки", "эй", "алло", "алё", "здрасьте",
            "здарова", "хеллоу", "бонжур", "вечер добрый", "утро доброе",
            "доброго дня", "доброго вечера", "приветствую вас"
        ],
        "responses": [
            "Привет! Как дела? 😊", "Здравствуйте! Рад вас видеть!",
            "Привет-привет! Чем могу помочь?", "Привет! Что вас интересует сегодня? 😊",
            "Здравствуйте! С удовольствием помогу. О чём поговорим?",
            "Привет! Я здесь 😊 Что хотите узнать?", "Добрый день! Чем могу быть полезен?",
            "Рад видеть вас! Задавайте любые вопросы 😊",
            "Привет! 👋 Готов ответить на любые вопросы — про ириски и не только!",
            "Здравствуйте! Хорошего вам дня. Чем могу помочь?"
        ]
    },
    "farewell": {
        "patterns": [
            "пока", "до свидания", "прощай", "до встречи", "всего хорошего",
            "бай", "увидимся", "до завтра", "ухожу", "выхожу", "до скорого",
            "спокойной ночи", "чао", "адью", "всего доброго", "счастливо",
            "покедова", "бывай", "прощайте", "удачи", "дай бог здоровья",
            "ладно пойду", "пора идти", "до скорого свидания"
        ],
        "responses": [
            "До свидания! Заходите ещё 😊", "Пока! Буду ждать вас снова!",
            "До встречи! Не забудьте про наши ириски 🍬",
            "Удачи! Если появятся вопросы — пишите 😊",
            "Пока! Будьте здоровы. Заходите за ирисками! 🍬",
            "До свидания! Было приятно пообщаться!",
            "Хорошего дня! Возвращайтесь 😊",
            "Счастливо! Если что — всегда здесь.",
            "До встречи! 👋 Было приятно помочь.",
            "Пока! Хорошего вам настроения 😊"
        ]
    },
    "how_are_you": {
        "patterns": [
            "как дела", "как ты", "как поживаешь", "что нового", "как жизнь",
            "как настроение", "как ты там", "всё нормально", "как ты себя чувствуешь",
            "как сам", "как живёшь", "чем занимаешься", "что у тебя",
            "как твои дела", "как поживает", "как ты поживаешь",
            "что происходит", "как у тебя дела",
            "что делаешь", "что ты делаешь", "что ты сейчас делаешь",
            "чем ты занимаешься", "чем ты сейчас занимаешься",
            "что ты поделываешь", "как поживает", "как ты себя чувствуешь",
            "как идут дела", "как у тебя дела идут", "всё ок", "как ты вообще"
        ],
        "responses": [
            "Всё отлично, спасибо что спросили! А у вас?",
            "Прекрасно! Готов помочь вам в любой момент.",
            "Замечательно! А как вы?",
            "Отлично! Помогаю людям выбирать ириски — работа мечты 😄 А у вас как?",
            "Прекрасно, спасибо! А что у вас нового?",
            "Всё хорошо, спасибо! Рад общению. Как вы сегодня?",
            "Отлично! Что нового у вас?", "Хорошо, спасибо! Чем могу помочь?",
            "Замечательно — всегда в хорошем настроении! 😊 А вы как?"
        ]
    },
    "thanks": {
        "patterns": [
            "спасибо", "благодарю", "спасибки", "спс", "большое спасибо",
            "очень благодарен", "благодарен вам", "спасибо большое",
            "благодарю вас", "мерси", "сенкс", "спасибо вам", "спс большое",
            "спасибо огромное", "очень помогли", "благодарность", "признателен"
        ],
        "responses": [
            "Пожалуйста! Рад помочь 😊",
            "Всегда пожалуйста! Если нужна помощь — обращайтесь.",
            "Не за что! Ещё вопросы есть?",
            "Рад был помочь! 😊 Если что-то ещё нужно — пишите.",
            "Обращайтесь! Я всегда здесь 😊",
            "Пожалуйста! Было приятно помочь.",
            "Всегда рад! 😊 Заходите если что."
        ]
    },
    "ok": {
        "patterns": [
            "ок", "окей", "ладно", "понятно", "ясно", "хорошо", "принято",
            "угу", "ага", "понял", "поняла", "добро", "договорились", "ok",
            "всё ясно", "понял тебя", "хорошо понял",
            "всё понятно", "ясно понятно", "принял", "усёк", "усвоил"
        ],
        "responses": [
            "Хорошо! Если нужна помощь — пишите 😊",
            "Отлично! Ещё чем-то могу помочь?",
            "Понял вас! Если возникнут вопросы — я здесь.",
            "Договорились! Если что — обращайтесь.",
            "Хорошо. Пишите если что! 😊",
            "Принято! О чём ещё поговорим? 😊"
        ]
    },
    "interesting": {
        "patterns": [
            "интересно", "вот это да", "не знал", "любопытно", "занятно",
            "это интересно", "не думал об этом", "впервые слышу",
            "вот это интересно", "надо же", "ничего себе", "неплохо",
            "любопытная информация", "не знала", "впервые слышу такое"
        ],
        "responses": [
            "Рад, что интересно! 😊 Хотите узнать что-то ещё?",
            "Правда любопытно! Если хотите — расскажу ещё.",
            "Да, это занятно! Что ещё вас интересует?",
            "Согласен, тема увлекательная! Спрашивайте — люблю рассказывать.",
            "Приятно слышать! 😊 О чём ещё хочется узнать?"
        ]
    },
    "joke": {
        "patterns": [
            "расскажи анекдот", "анекдот", "пошути", "смешное", "что-нибудь смешное",
            "рассмеши", "хочу посмеяться", "расскажи что-нибудь смешное",
            "есть анекдоты", "знаешь анекдоты", "смешной анекдот",
            "давай анекдот", "что-нибудь весёлое", "пошути надо мной"
        ],
        "responses": [
            "Какая конфета самая вежливая? Ириска — она всегда говорит «до свидания»! 😄",
            "Почему ириска не умеет врать? Она тает при первом же вопросе! 😄🍬",
            "Диета — это когда берёшь одну ириску... и берёшь ещё пять! 😄",
            "Что говорит ириска перед сном? «Сладких снов, я вас съем!» 😄🍬",
            "— Любишь ириски?\n— Обожаю!\n— Как и я. Вот почему их никогда не хватает 😄🍬"
        ]
    },
    "compliment": {
        "patterns": [
            "ты молодец", "умница", "умный бот", "ты хорошо справляешься",
            "ты классный", "ты лучший", "отличная работа", "браво", "ты крутой",
            "молоток", "хвалю тебя", "ты умный", "хорошо работаешь",
            "ты мне нравишься", "ты хороший", "замечательный бот"
        ],
        "responses": [
            "Спасибо! Стараюсь 😊 Рад что помогаю.",
            "Ой, приятно! Стараюсь для вас! 😊",
            "Благодарю! Учусь каждый день.",
            "Приятно слышать! 😊 Если что-то делаю не так — говорите.",
            "Спасибо, это мотивирует! 🌟 Продолжу стараться."
        ]
    },
    "weather": {
        "patterns": [
            "погода", "какая погода", "температура", "дождь", "снег", "солнце",
            "ветер", "прогноз", "на улице", "холодно", "тепло", "жарко", "мороз",
            "пасмурно", "облачно", "гроза", "за окном", "погода сегодня",
            "какая сегодня погода", "прогноз погоды", "солнечный день"
        ],
        "responses": [
            "Я не знаю текущей погоды, но в любую погоду хороши наши ириски! 🍬",
            "Погоду лучше смотреть в Яндекс.Погоде. В пасмурный день хорошо с чаем и ирисками!",
            "Погодный прогноз мне недоступен 😊 Но знаю: у нас всегда сладко!",
            "Я не синоптик, но в любую погоду наши ириски поднимут настроение 🍬",
            "За окном не вижу — я бот 😄 Но Яндекс.Погода точно подскажет!"
        ]
    },
    "about_bot": {
        "patterns": [
            "кто ты", "что ты умеешь", "ты бот", "расскажи о себе", "что ты такое",
            "ты робот", "как тебя зовут", "твоё имя", "ты человек", "ты искусственный",
            "кто ты такой", "что за бот", "ты нейросеть",
            "расскажи про себя", "что представляешь из себя", "ты программа"
        ],
        "responses": [
            "Я чат-бот, помогаю отвечать на вопросы и рассказываю о наших ирисках! 🍬",
            "Меня зовут ИрискаБот! Умею вести диалог, отвечать на вопросы и принимать заказы 😊",
            "Я бот-помощник. Могу поболтать, ответить на вопросы и помочь выбрать ириски!",
            "Я — ИрискаБот! Создан помогать с выбором ирисок и отвечать на любые вопросы. "
            "Знаю всё о наших ирисках и немного о жизни 😊",
            "Умный помощник ирискового магазина! Отвечу на вопросы о доставке, составе, "
            "вкусах — и просто поговорю.",
            "Бот-консультант! Знаю об ирисках всё, умею вести диалог, принимать заказы. "
            "Чем могу помочь? 😊"
        ]
    },
    "help": {
        "patterns": [
            "помощь", "помоги", "что делать", "не понимаю", "объясни", "подскажи",
            "помогите", "нужна помощь", "как это работает", "что ты можешь",
            "что умеешь", "в чём помогаешь", "чем поможешь",
            "расскажи как пользоваться", "покажи возможности", "как с тобой работать"
        ],
        "responses": [
            "Я здесь, чтобы помочь! Просто напишите ваш вопрос.",
            "Конечно помогу! Задайте ваш вопрос — я отвечу.",
            "Помочь? Запросто! Пишите, что вас интересует 😊",
            "Рад помочь! Умею: отвечать на вопросы, рассказывать об ирисках, "
            "принимать заказы 🍬 Что нужно?",
            "Конечно! Спросите о чём угодно: ириски, доставка, состав, "
            "или просто поболтаем 😊"
        ]
    },
    "positive": {
        "patterns": [
            "отлично", "здорово", "классно", "супер", "замечательно", "прекрасно",
            "хорошо", "ура", "круто", "восхитительно", "обожаю", "нравится", "люблю",
            "офигенно", "шикарно", "потрясающе", "великолепно", "чудесно",
            "это круто", "очень нравится", "обалденно"
        ],
        "responses": [
            "Рад слышать! 😊", "Вот это здорово!", "Замечательно! 😊",
            "Здорово! Приятно общаться с человеком в хорошем настроении 😊",
            "Отлично! Пусть так и продолжается! ✨", "Вот это да! 😊 Расскажите подробнее?"
        ]
    },
    "negative": {
        "patterns": [
            "плохо", "грустно", "ужасно", "всё плохо", "расстроен", "злой",
            "устал", "надоело", "скучно", "одиноко", "тоскливо", "обидно",
            "всё ужасно", "не очень", "невесело", "дела не очень",
            "жизнь несправедлива", "не до смеха", "печально", "тяжело"
        ],
        "responses": [
            "Сочувствую! Надеюсь, скоро всё наладится 😊",
            "Не расстраивайтесь! Всё будет хорошо.",
            "Понимаю вас. Если хотите — расскажите, что случилось?",
            "Слышу вас. Иногда бывает тяжело — это нормально. Хотите поговорить?",
            "Держитесь! 💪 Если что-то тревожит — я здесь, пишите.",
            "Понимаю... Расскажите подробнее, если хотите."
        ]
    },
    "buy_toffee": {
        "patterns": [
            "купить ириски", "хочу ириски", "ириски", "тоффи", "купить конфеты",
            "заказать ириски", "ирис", "жевательные конфеты", "карамель", "хочу конфет",
            "продайте", "покупка", "заказ", "заказать конфеты",
            "хочу попробовать ириски", "возьму ириски", "буду брать",
            "хочу заказать", "как купить ириски", "где купить ириски"
        ],
        "responses": [
            "Отличный выбор! У нас 10 вкусов ирисок 🍬 Выберите понравившийся в меню слева!",
            "Ириски — это любовь! 🍬 Загляните в каталог и выберите свой вкус.",
            "Добро пожаловать в мир вкуса! 🍬 10 видов ирисок на любой вкус — выбирайте в меню!",
            "Великолепный выбор! 🍬 Кликните на любые в меню — добавьте в корзину и оформите заказ."
        ]
    },
    "unknown": {
        "patterns": [],
        "responses": [
            "Интересная мысль! Расскажите подробнее?",
            "Хм, не совсем понял. Попробуйте перефразировать 😊",
            "Не уверен, что правильно вас понял. Можете уточнить?",
            "Интересно! Уточните, пожалуйста — постараюсь ответить точнее.",
            "Расскажите подробнее — хочу помочь как можно точнее!"
        ]
    },
}

_intent_pipeline: Pipeline | None = None
_intents: dict = {}
_AD_INTENTS = {'buy_toffee'}


def _train_intent():
    global _intent_pipeline, _intents
    _intents = dict(_INTENTS_DATA)
    X_text, y = [], []
    vocab_words: list[str] = []

    for intent, data in _intents.items():
        for pattern in data['patterns']:
            lem = lemmatize(pattern)
            X_text.append(lem)
            y.append(intent)
            vocab_words.extend(lem.split())

    set_vocab(vocab_words)

    word_tfidf = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True)
    char_tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), sublinear_tf=True)
    features   = FeatureUnion([('word', word_tfidf), ('char', char_tfidf)])
    base_clf   = LinearSVC(max_iter=2000, C=1.0)
    _cv        = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    calibrated = CalibratedClassifierCV(base_clf, cv=_cv)
    _intent_pipeline = Pipeline([('features', features), ('clf', calibrated)])
    _intent_pipeline.fit(X_text, y)


def _predict_proba(text: str) -> dict[str, float]:
    assert _intent_pipeline is not None, 'Call train() first'
    classes = _intent_pipeline.classes_
    probs   = _intent_pipeline.predict_proba([text])[0]
    return dict(zip(classes, probs))


def _get_response(intent: str) -> str:
    data = _intents.get(intent, _intents.get('unknown', {'responses': ['…']}))
    return random.choice(data['responses'])


class _IntentClassifier:
    def train(self):            _train_intent()
    def predict_proba(self, t): return _predict_proba(t)
    def predict(self, t):
        p = _predict_proba(t)
        return max(p, key=p.__getitem__)
    def get_response(self, i):  return _get_response(i)
    def is_ad_intent(self, i):  return i in _AD_INTENTS
    def all_intents(self):      return _intents


intent_classifier = _IntentClassifier()


# ── Topic classifier ──────────────────────────────────────────────────────────

_TOPIC_TRAIN: list[tuple[str, str]] = [
    ("ириски конфеты карамель шоколад сладости вкус", "sweets"),
    ("купить ириски заказать конфеты цена доставка", "sweets"),
    ("состав ирисок ингредиенты аллергены", "sweets"),
    ("мармелад зефир леденцы десерт сладкое печенье", "sweets"),
    ("халва пастила вафли торт пирожное конфеты", "sweets"),
    ("сахар молоко масло патока карамелизация сироп", "sweets"),
    ("хочу сладкого угостить порадовать ириску", "sweets"),
    ("молочные сливочные шоколадные ореховые ириски", "sweets"),
    ("классические кофейные мятные фруктовые ириски", "sweets"),
    ("вкус ирисок мягкие жёсткие размягчаются", "sweets"),
    ("глазурь помадка начинка конфеты обёртка", "sweets"),
    ("коробка конфет подарок сладкий подарочный набор", "sweets"),
    ("сколько стоят ириски цена за 100г", "sweets"),
    ("ванильные карамельные вкусные ириски", "sweets"),
    ("еда питание завтрак обед ужин приём пищи", "food"),
    ("рецепт готовить блюдо кухня ресторан варить жарить", "food"),
    ("голодный наесться перекусить поесть", "food"),
    ("фрукты овощи мясо рыба молоко хлеб", "food"),
    ("калории диета похудеть питание здоровое", "food"),
    ("вкусно поесть кафе столовая повар шеф", "food"),
    ("суп борщ салат котлеты пюре гарнир", "food"),
    ("выпечка хлеб пирог блины оладьи", "food"),
    ("продукты магазин покупать готовить дома", "food"),
    ("вегетарианский веган без мяса растительный", "food"),
    ("завтрак обедать ужинать перекус", "food"),
    ("компьютер телефон интернет приложение сайт", "technology"),
    ("программа код разработка программирование", "technology"),
    ("айфон андроид смартфон гаджет устройство", "technology"),
    ("нейросеть машинное обучение искусственный интеллект ИИ", "technology"),
    ("процессор память жёсткий диск оперативная", "technology"),
    ("социальные сети мессенджер чат переписка", "technology"),
    ("браузер поиск гугл яндекс запрос интернет", "technology"),
    ("ноутбук планшет монитор клавиатура мышь", "technology"),
    ("операционная система виндовс линукс макос", "technology"),
    ("wi-fi роутер сеть подключение интернет", "technology"),
    ("скачать установить приложение обновление", "technology"),
    ("программирование python javascript разработчик", "technology"),
    ("физика химия биология математика наука", "science"),
    ("наука эксперимент лаборатория исследование учёный", "science"),
    ("атом молекула реакция формула химический", "science"),
    ("теория гипотеза закон открытие научный", "science"),
    ("квантовая механика относительность Эйнштейн", "science"),
    ("генетика эволюция клетка организм ДНК", "science"),
    ("математика теорема уравнение геометрия", "science"),
    ("физический опыт измерение прибор", "science"),
    ("микроскоп лаборатория реактив опыт", "science"),
    ("периодическая таблица элементы вещества", "science"),
    ("научные факты открытия исследования", "science"),
    ("животные природа лес растения деревья", "nature"),
    ("собака кошка медведь волк птица животное", "nature"),
    ("экология окружающая среда климат загрязнение", "nature"),
    ("океан море река озеро горы пейзаж", "nature"),
    ("насекомые рыбы млекопитающие рептилии", "nature"),
    ("флора фауна биосфера экосистема лес", "nature"),
    ("медведь лиса заяц белка зверь лесной", "nature"),
    ("цветы трава кустарник дерево растение", "nature"),
    ("парк заповедник природа красота", "nature"),
    ("рыбалка охота лес прогулка природа", "nature"),
    ("кот пёс попугай хомяк домашнее животное", "nature"),
    ("дельфин кит акула морское животное", "nature"),
    ("космос планета звезда галактика вселенная", "space"),
    ("солнечная система луна марс земля венера", "space"),
    ("вселенная большой взрыв чёрная дыра сингулярность", "space"),
    ("астронавт ракета орбита спутник запуск", "space"),
    ("астрономия телескоп наблюдение звёздное небо", "space"),
    ("млечный путь андромеда созвездие туманность", "space"),
    ("МКС космическая станция невесомость полёт", "space"),
    ("юпитер сатурн уран нептун планеты", "space"),
    ("метеорит астероид комета небесное тело", "space"),
    ("гравитация притяжение сила космоса", "space"),
    ("грустно счастлив злюсь тревожно чувствую", "emotions"),
    ("чувство эмоция настроение душа переживаю", "emotions"),
    ("любовь дружба отношения поддержка близкий", "emotions"),
    ("стресс депрессия тревога страх беспокойство", "emotions"),
    ("радость горе обида ревность зависть", "emotions"),
    ("психология внутренний мир ощущения восприятие", "emotions"),
    ("одиночество скука тоска уныние меланхолия", "emotions"),
    ("счастье благодарность нежность восторг", "emotions"),
    ("злость гнев раздражение агрессия", "emotions"),
    ("вдохновение мотивация уверенность сила", "emotions"),
    ("ревность обида разочарование боль", "emotions"),
    ("футбол хоккей баскетбол теннис волейбол", "sports"),
    ("спорт тренировка фитнес упражнения зал", "sports"),
    ("чемпионат матч команда игрок гол", "sports"),
    ("бег плавание велосипед йога кросс", "sports"),
    ("олимпиада рекорд победа спортсмен чемпион", "sports"),
    ("тренажёр гантели штанга качалка спорт", "sports"),
    ("тренер клуб спортивная секция занятия", "sports"),
    ("стадион трибуны болельщик фанат матч", "sports"),
    ("баскетбольный мяч корзина бросок счёт", "sports"),
    ("марафон забег дистанция финиш старт", "sports"),
    ("погода дождь снег солнце ветер туча", "weather"),
    ("температура мороз жара прогноз погоды", "weather"),
    ("облачно туман гроза молния гром", "weather"),
    ("климат сезон зима лето осень весна", "weather"),
    ("холодно тепло жарко морозно снежно", "weather"),
    ("прогноз погоды завтра неделю", "weather"),
    ("дождливо ясно переменная облачность", "weather"),
    ("атмосферное давление влажность осадки", "weather"),
    ("фильм музыка игра кино концерт", "entertainment"),
    ("книга читать сериал актёр режиссёр", "entertainment"),
    ("песня альбом артист исполнитель слушать", "entertainment"),
    ("видеоигра консоль геймер игровой", "entertainment"),
    ("театр выставка музей галерея искусство", "entertainment"),
    ("шутка анекдот юмор смешно комедия", "entertainment"),
    ("мультфильм аниме мультик персонаж", "entertainment"),
    ("блогер YouTube Тикток видео стример", "entertainment"),
    ("подкаст радио передача шоу", "entertainment"),
    ("настольная игра квест развлечение", "entertainment"),
    ("история государство политика общество люди", "general"),
    ("работа карьера учёба образование профессия", "general"),
    ("здоровье медицина врач болезнь лечение", "general"),
    ("путешествие страна город туризм поездка", "general"),
    ("деньги экономика финансы покупка бюджет", "general"),
    ("семья дом быт отношения родители дети", "general"),
    ("новости события происходит мир страна", "general"),
    ("право закон суд гражданин", "general"),
    ("религия вера традиция культура обычай", "general"),
    ("архитектура строительство дизайн интерьер", "general"),
    ("мода одежда стиль образ внешний вид", "general"),
]

_Xt = [t for t, _ in _TOPIC_TRAIN]
_yt = [lbl for _, lbl in _TOPIC_TRAIN]

_topic_pipeline = Pipeline([
    ('features', FeatureUnion([
        ('word', TfidfVectorizer(
            analyzer='word', ngram_range=(1, 2),
            sublinear_tf=True, max_features=12_000,
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3, 4),
            sublinear_tf=True, max_features=8_000,
        )),
    ])),
    ('clf', LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')),
])
_topic_pipeline.fit(_Xt, _yt)
_TOPIC_CLASSES: list[str] = list(_topic_pipeline.classes_)


def _topic_classify(text: str) -> dict[str, float]:
    proba = _topic_pipeline.predict_proba([text])[0]
    return {cls: round(float(p), 4) for cls, p in zip(_TOPIC_CLASSES, proba)}


def _topic_top(text: str) -> str:
    scores = _topic_classify(text)
    return max(scores, key=scores.__getitem__)


class _TopicClassifier:
    def classify(self, text: str) -> dict[str, float]: return _topic_classify(text)
    def top_topic(self, text: str) -> str:             return _topic_top(text)


topic_classifier = _TopicClassifier()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Full NLP pipeline
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[^\w\s?!.,\-]', '', text, flags=re.UNICODE)
    return text.lower()


@dataclass
class NLPResult:
    raw: str
    cleaned: str
    spell_corrected: str
    lemmatized: str
    intent: str
    intent_proba: dict[str, float] = field(default_factory=dict)
    tone: str = 'neutral'
    sentiment_score: float = 0.0
    sentiment_label: str = 'neutral'
    sentiment_proba: dict[str, float] = field(default_factory=dict)
    topics: dict[str, float] = field(default_factory=dict)


def process(text: str) -> NLPResult:
    cleaned   = _clean(text)
    corrected = correct_phrase(cleaned)
    lemma     = lemmatize(corrected)

    proba  = intent_classifier.predict_proba(lemma)
    intent = max(proba, key=proba.__getitem__)
    if proba[intent] < 0.35:
        intent = 'unknown'

    tone, score  = classify(corrected)
    sent_proba   = proba_dict(corrected)

    if score > 0.15:   sent_label = 'positive'
    elif score < -0.15:sent_label = 'negative'
    else:              sent_label = 'neutral'

    topic_scores = topic_classifier.classify(corrected)

    return NLPResult(
        raw=text, cleaned=cleaned, spell_corrected=corrected, lemmatized=lemma,
        intent=intent, intent_proba=proba,
        tone=tone, sentiment_score=score, sentiment_label=sent_label,
        sentiment_proba=sent_proba, topics=topic_scores,
    )
