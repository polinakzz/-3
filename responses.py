"""
Response selector — бинарная маршрутизация.

Алгоритм (строго последовательный):
  1. Трекинг сентимента (emo_dict.csv)
  2. Знакомство с именем
  3. Бинарная классификация: вопрос об ирисках или нет?
     ДА  → карточка товара → FAQ → шаблонный ответ магазина
     НЕТ → dialogues.txt (LSA) → генератор фраз
"""
import re
import random
import logging

from nlp import NLPResult, intent_classifier, emotion_analyse
from catalog import SWEETS, SWEET_NAMES, format_card, find_faq
import dialogues
import shop as mem

logger = logging.getLogger(__name__)

# ── Бинарный классификатор темы ──────────────────────────────────────────────

_SHOP_RE = re.compile(
    r'(ириск|конфет|карамел|шоколадн|ванильн|кофейн|мятн|медов|клубничн|'
    r'молочн|сливочн|ореховн|фруктов|'
    r'состав|ингредиент|аллерген|калори|'
    r'цена|стоимост|купить|приобрести|заказ|доставк|оплат|хранени|упаковк|'
    r'ассортимент|каталог|магазин\s+ирис|товар|вкус\s+ирис)',
    re.I,
)


def _is_shop(text: str, lemmatized: str) -> bool:
    return bool(_SHOP_RE.search(text) or _SHOP_RE.search(lemmatized))


# ── Определение конкретного товара ───────────────────────────────────────────

_TOFFEE_ALIASES: dict[str, str] = {
    'классич': '🍬 Классические',
    'молочн':  '🍬 Молочные',
    'сливочн': '🍬 Сливочные',
    'шоколадн':'🍬 Шоколадные',
    'кофейн':  '🍬 Кофейные',
    'мятн':    '🍬 Мятные',
    'карамельн':'🍬 Карамельные',
    'ванильн': '🍬 Ванильные',
    'ореховн': '🍬 Ореховые',
    'фруктов': '🍬 Фруктовые',
}


def _detect_toffee(text: str) -> str | None:
    t = text.lower()
    for stem, name in _TOFFEE_ALIASES.items():
        if stem in t:
            return name
    return None


# ── Знакомство с именем ───────────────────────────────────────────────────────

_NAME_INTRO_RE = re.compile(
    r'(меня\s+зовут|я\s+[-–]\s*|мо[её]\s+имя\s+[-–]?\s*|называй\s+меня\s+)'
    r'\s*([А-ЯЁа-яёA-Za-z]+)',
    re.I,
)

_NAME_GREETINGS = [
    'Привет, {name}! Рад познакомиться 😊 Чем могу помочь?',
    'Очень приятно, {name}! Я здесь, чтобы помочь — спрашивайте.',
    'Отлично, {name}! Буду обращаться к вам по имени 😊',
]

# ── Запасные ответы магазина (если FAQ тоже не дал результата) ───────────────

_SHOP_FALLBACK = [
    'Могу рассказать о вкусах ирисок, составе, доставке или цене — что вас интересует?',
    'Хотите посмотреть наш каталог? У нас 10 видов ирисок на любой вкус! 🍬',
    'По нашему магазину готов ответить на любой вопрос: состав, доставка, цена, хранение.',
    'Уточните, пожалуйста — вас интересует конкретный вкус или общая информация о магазине?',
]

# ── Генератор фраз (fallback для свободного диалога) ─────────────────────────

_GEN_PATTERNS = [
    (
        re.compile(r'что\s+(такое|это|значит|означает)\s+(.+)', re.I),
        ['«{t}» — интересная тема! Расскажите, в каком контексте это важно?',
         'Хороший вопрос! «{t}» можно рассмотреть с разных сторон. Уточните аспект?'],
        2,
    ),
    (
        re.compile(r'(как|каким\s+образом)\s+(можно\s+)?(.+)', re.I),
        ['Чтобы {t}, подход зависит от ситуации. Расскажите подробнее?',
         'Хороший вопрос! Чтобы {t}, обычно действуют поэтапно. Уточните детали?'],
        3,
    ),
    (
        re.compile(r'почему\s+(.+)', re.I),
        ['Причин у «{t}» обычно несколько. Расскажите контекст подробнее?',
         'Интересный вопрос! Применительно к «{t}» есть несколько объяснений. Уточните ситуацию?'],
        1,
    ),
    (
        re.compile(r'(кто|кем)\s+(такой|такая|такие|является)?\s*(.+)', re.I),
        ['«{t}» — интересный вопрос! Расскажите, в каком контексте вас это интересует?',
         'По теме «{t}» многое зависит от контекста. Уточните?'],
        3,
    ),
    (
        re.compile(r'(расскажи|расскажите)\s+(мне\s+)?(?:про\s+)?(.+)', re.I),
        ['О «{t}» с удовольствием расскажу! С чего начнём — с основ или с интересных фактов?',
         '«{t}» — отличная тема! Какой аспект интересует больше всего?'],
        3,
    ),
    (
        re.compile(r'(где|куда|откуда)\s+(.+)', re.I),
        ['Вопрос о «{t}»! Детали важны — расскажите контекст, помогу точнее.',
         '«{t}» — хороший вопрос. Уточните ситуацию?'],
        2,
    ),
    (
        re.compile(r'(когда|сколько\s+времени)\s+(.+)', re.I),
        ['По поводу «{t}» — ответ зависит от конкретики. Уточните?',
         'Временной вопрос о «{t}»! Расскажите ситуацию подробнее?'],
        2,
    ),
]

_GEN_FALLBACK = [
    'Интересно! Расскажите подробнее — о чём именно хотите поговорить?',
    'Любопытный вопрос. Уточните детали — постараюсь ответить развёрнуто.',
    'Хм, давайте разберёмся вместе. Расскажите подробнее?',
    'Понял вас! Это интересная тема. С чего начнём?',
    'Расскажите больше — мне важно понять, что вас интересует.',
]


def _generate(text: str) -> str:
    for pattern, templates, group in _GEN_PATTERNS:
        m = pattern.search(text)
        if m:
            topic = m.group(group).strip().rstrip('?!.')
            return random.choice(templates).format(t=topic)
    return random.choice(_GEN_FALLBACK)


# ── Тон-обёртка ───────────────────────────────────────────────────────────────

_MOOD_PREFIX: dict[str, list[str]] = {
    'very_positive': ['Отлично! ', 'Замечательно! ', 'Здорово! '],
    'positive':      ['Хорошо! ', 'Приятно слышать! '],
    'negative':      ['Понимаю вас. ', 'Слышу вас. '],
    'very_negative': ['Сочувствую. ', 'Всё будет хорошо! '],
}


def _wrap(text: str, emotion_state: dict, user_id: str) -> str:
    mood = emotion_state.get('mood_label', 'neutral')
    prefixes = _MOOD_PREFIX.get(mood)
    if prefixes and random.random() < 0.3:
        text = random.choice(prefixes) + text
    return text


# ── Главная точка входа ───────────────────────────────────────────────────────

def build_response(result: NLPResult, msg_count: int, user_id: str = '') -> str:
    # 1. Трекинг сентимента
    mem.push_sentiment(user_id, result.sentiment_score)
    emotion_state = emotion_analyse(mem.get_scores(user_id))

    # 2. Знакомство с именем
    m = _NAME_INTRO_RE.search(result.raw)
    if m:
        name = m.group(2).capitalize()
        mem.set_fact(user_id, 'name', name)
        return _wrap(random.choice(_NAME_GREETINGS).format(name=name), emotion_state, user_id)

    # 3. Бинарная маршрутизация
    if _is_shop(result.raw, result.lemmatized):
        # 3a. Карточка конкретного товара
        product = _detect_toffee(result.raw)
        if product:
            card = format_card(product)
            if card:
                return _wrap(card, emotion_state, user_id)

        # 3b. FAQ магазина
        faq = find_faq(result.raw, result.lemmatized)
        if faq:
            return _wrap(faq, emotion_state, user_id)

        # 3c. Диалоги как дополнительный источник для вопросов о магазине
        answer = dialogues.find_answer(result.cleaned, result.lemmatized)
        if answer:
            return _wrap(answer, emotion_state, user_id)

        # 3d. Шаблонный ответ магазина
        return _wrap(random.choice(_SHOP_FALLBACK), emotion_state, user_id)

    # 4. Свободный диалог — ищем в dialogues.txt
    answer = dialogues.find_answer(result.cleaned, result.lemmatized)
    if answer:
        return _wrap(answer, emotion_state, user_id)

    # 5. Генератор фраз
    return _wrap(_generate(result.cleaned), emotion_state, user_id)
