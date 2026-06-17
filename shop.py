"""
Корзина, заказы, обратная связь + сессионное состояние пользователей.
(Объединены shop.py и memory.py)
"""
import datetime
from catalog import SWEETS

# ══════════════════════════════════════════════════════════════════════════════
# КОРЗИНА
# ══════════════════════════════════════════════════════════════════════════════

_carts: dict[str, dict[str, int]] = {}


def add(user_id: str, key: str, qty: int = 1):
    cart = _carts.setdefault(user_id, {})
    cart[key] = cart.get(key, 0) + qty


def remove(user_id: str, key: str):
    _carts.get(user_id, {}).pop(key, None)


def clear_cart(user_id: str):
    _carts[user_id] = {}


def get_cart(user_id: str) -> dict[str, int]:
    return dict(_carts.get(user_id, {}))


def is_empty(user_id: str) -> bool:
    return not any(q > 0 for q in _carts.get(user_id, {}).values())


def cart_total(user_id: str) -> int:
    return sum(SWEETS[k]['price'] * q for k, q in _carts.get(user_id, {}).items())


def format_cart(user_id: str) -> str:
    cart = get_cart(user_id)
    if not cart:
        return '🛒 Ваша корзина пуста.'
    lines = ['🛒 <b>Ваша корзина:</b>\n']
    for key, qty in cart.items():
        price = SWEETS[key]['price']
        lines.append(f'• {key} × {qty} шт. — {price * qty} ₽')
    lines.append(f'\n💰 <b>Итого: {cart_total(user_id)} ₽</b>')
    return '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# ЗАКАЗЫ
# ══════════════════════════════════════════════════════════════════════════════

_ORDER_STORE: dict[str, list[dict]] = {}
_COUNTERS:    dict[str, int]        = {}


def place(user_id: str, items: dict[str, int],
          phone: str, address: str) -> int:
    """Save a confirmed order. Returns the new order id."""
    total = sum(SWEETS[k]['price'] * q for k, q in items.items())
    orders = _ORDER_STORE.setdefault(user_id, [])
    oid = _COUNTERS.get(user_id, 1)
    _COUNTERS[user_id] = oid + 1
    orders.append({
        'id':         oid,
        'items':      dict(items),
        'total':      total,
        'phone':      phone,
        'address':    address,
        'status':     'active',
        'created_at': datetime.datetime.now().strftime('%d.%m.%Y %H:%M'),
    })
    return oid


def get_all(user_id: str) -> list[dict]:
    return list(_ORDER_STORE.get(user_id, []))


def cancel(user_id: str, order_id: int) -> bool:
    """Mark an active order as cancelled. Returns True on success."""
    for o in _ORDER_STORE.get(user_id, []):
        if o['id'] == order_id and o['status'] == 'active':
            o['status'] = 'cancelled'
            return True
    return False


def format_order(order: dict) -> str:
    items_text = '\n'.join(
        f'  • {name} × {qty} шт. — {SWEETS[name]["price"] * qty} ₽'
        for name, qty in order['items'].items()
    )
    emoji = '✅' if order['status'] == 'active' else '❌'
    label = 'Активен' if order['status'] == 'active' else 'Отменён'
    return (
        f'{emoji} <b>Заказ #{order["id"]}</b>  [{label}]\n'
        f'{items_text}\n'
        f'💰 Итого: {order["total"]} ₽\n'
        f'📱 {order["phone"]}\n'
        f'📍 {order["address"]}\n'
        f'🕐 {order["created_at"]}'
    )


# ══════════════════════════════════════════════════════════════════════════════
# ОБРАТНАЯ СВЯЗЬ
# ══════════════════════════════════════════════════════════════════════════════

_FEEDBACK_STORE: dict[str, list[dict]] = {}
_FB_COUNTERS:   dict[str, int]        = {}


def submit_feedback(user_id: str, text: str) -> int:
    feedbacks = _FEEDBACK_STORE.setdefault(user_id, [])
    fid = _FB_COUNTERS.get(user_id, 1)
    _FB_COUNTERS[user_id] = fid + 1
    feedbacks.append({
        'id':         fid,
        'text':       text,
        'created_at': datetime.datetime.now().strftime('%d.%m.%Y %H:%M'),
    })
    return fid


def get_feedback(user_id: str) -> list[dict]:
    return list(_FEEDBACK_STORE.get(user_id, []))


def format_feedback(fb: dict) -> str:
    return (
        f'📝 <b>Обращение #{fb["id"]}</b>\n'
        f'{fb["text"]}\n'
        f'<i>🕐 {fb["created_at"]}</i>'
    )


# ══════════════════════════════════════════════════════════════════════════════
# СЕССИОННОЕ СОСТОЯНИЕ (бывший memory.py)
# ══════════════════════════════════════════════════════════════════════════════

MAX_HISTORY  = 20
MAX_SCORES   = 10
_CTX_WINDOW  = 5

_msg_counters: dict[str, int]         = {}
_histories:    dict[str, list[dict]]  = {}
_scores:       dict[str, list[float]] = {}
_ctx_history:  dict[str, list[str]]   = {}
_facts:        dict[str, dict]        = {}


def increment(user_id: str) -> int:
    _msg_counters[user_id] = _msg_counters.get(user_id, 0) + 1
    return _msg_counters[user_id]


def get(user_id: str) -> int:
    return _msg_counters.get(user_id, 0)


def add_turn(user_id: str, user_text: str, assistant_text: str):
    h = _histories.setdefault(user_id, [])
    h.append({'role': 'user',      'content': user_text})
    h.append({'role': 'assistant', 'content': assistant_text})
    if len(h) > MAX_HISTORY:
        _histories[user_id] = h[-MAX_HISTORY:]


def get_history(user_id: str) -> list[dict]:
    return list(_histories.get(user_id, []))


def push_sentiment(user_id: str, score: float):
    s = _scores.setdefault(user_id, [])
    s.append(score)
    if len(s) > MAX_SCORES:
        _scores[user_id] = s[-MAX_SCORES:]


def mood(user_id: str) -> float:
    s = _scores.get(user_id, [])
    return round(sum(s) / len(s), 3) if s else 0.0


def get_scores(user_id: str) -> list[float]:
    return list(_scores.get(user_id, []))


def ctx_add(user_id: str, text: str):
    h = _ctx_history.setdefault(user_id, [])
    h.append(text)
    if len(h) > _CTX_WINDOW:
        h.pop(0)


def ctx_history(user_id: str) -> list[str]:
    return list(_ctx_history.get(user_id, []))


def set_fact(user_id: str, key: str, value):
    _facts.setdefault(user_id, {})[key] = value


def get_fact(user_id: str, key: str):
    return _facts.get(user_id, {}).get(key)


def context_query(user_id: str, current: str) -> str:
    history = ctx_history(user_id)[-2:]
    parts = history + [current]
    return ' '.join(parts)


def reset(user_id: str):
    """Reset ALL state for this user (session + context)."""
    _msg_counters[user_id] = 0
    _histories[user_id]    = []
    _scores[user_id]       = []
    _ctx_history[user_id]  = []
    _facts[user_id]        = {}
