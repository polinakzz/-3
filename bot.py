import asyncio
import logging
import os
import tempfile

from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import CommandStart, Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    Message, CallbackQuery,
    InlineKeyboardMarkup, InlineKeyboardButton,
    ReplyKeyboardMarkup, KeyboardButton,
)
from dotenv import load_dotenv
from natasha import (
    Segmenter, MorphVocab, NewsEmbedding,
    NewsMorphTagger, NewsNERTagger, NamesExtractor, Doc,
)

import shop
import dialogues
from catalog import SWEETS, SWEET_NAMES, format_card
from nlp import intent_classifier, process
from responses import build_response
from audio import transcribe, synthesize

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_proxy = os.getenv('PROXY_URL')
_session = AiohttpSession(proxy=_proxy) if _proxy else None
bot = Bot(token=os.getenv('TELEGRAM_BOT_TOKEN'), session=_session)
dp = Dispatcher(storage=MemoryStorage())

# ── Inline NER (was nlp/entities.py) ─────────────────────────────────────────

_seg       = Segmenter()
_morph_v   = MorphVocab()
_emb       = NewsEmbedding()
_morph_tag = NewsMorphTagger(_emb)
_ner_tag   = NewsNERTagger(_emb)
_names_ex  = NamesExtractor(_morph_v)


def _extract(text: str) -> dict[str, list[str]]:
    doc = Doc(text)
    doc.segment(_seg)
    doc.tag_morph(_morph_tag)
    doc.tag_ner(_ner_tag)
    result: dict[str, list[str]] = {'PER': [], 'LOC': [], 'ORG': []}
    for span in doc.spans:
        if span.type in result:
            result[span.type].append(span.text)
    return result


def _first_name(text: str) -> str | None:
    try:
        for match in _names_ex(text):
            if match.fact.first:
                return match.fact.first
    except Exception:
        pass
    return None


# ── FSM states ────────────────────────────────────────────────────────────────

class Checkout(StatesGroup):
    waiting_phone   = State()
    waiting_address = State()


class Feedback(StatesGroup):
    waiting_text = State()


# ── Keyboards ─────────────────────────────────────────────────────────────────

def _main_kb() -> ReplyKeyboardMarkup:
    rows = [
        [KeyboardButton(text='🍬 Каталог')],
        [
            KeyboardButton(text='🛒 Корзина'),
            KeyboardButton(text='📦 Мои заказы'),
        ],
        [
            KeyboardButton(text='📝 Обратная связь'),
            KeyboardButton(text='📋 Мои обращения'),
        ],
        [KeyboardButton(text='💬 Просто поговорить')],
    ]
    return ReplyKeyboardMarkup(
        keyboard=rows,
        resize_keyboard=True,
        is_persistent=True,
        input_field_placeholder='Напишите сообщение или выберите действие…',
    )


def _catalog_inline() -> InlineKeyboardMarkup:
    rows = []
    for i in range(0, len(SWEET_NAMES), 2):
        pair = SWEET_NAMES[i:i + 2]
        rows.append([
            InlineKeyboardButton(text=name, callback_data=f'cat:{i + j}')
            for j, name in enumerate(pair)
        ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _phone_kb() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text='📱 Поделиться номером', request_contact=True)]],
        resize_keyboard=True,
        one_time_keyboard=True,
    )


def _item_inline(key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [
            InlineKeyboardButton(text='➕ В корзину', callback_data=f'add:{key}'),
            InlineKeyboardButton(text='🛒 Корзина',   callback_data='view_cart'),
        ],
        [InlineKeyboardButton(text='🔙 К каталогу', callback_data='show_catalog')],
    ])


def _cart_inline() -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(text=f'❌ {k}', callback_data=f'rm:{k}')]
            for k in SWEET_NAMES]
    rows.append([InlineKeyboardButton(text='✅ Оформить заказ', callback_data='checkout')])
    rows.append([InlineKeyboardButton(text='🗑 Очистить',        callback_data='clear_cart')])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _confirm_inline() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text='✅ Подтвердить заказ', callback_data='confirm_order')],
        [InlineKeyboardButton(text='✏️ Изменить корзину',  callback_data='view_cart')],
    ])


def _orders_inline(user_id: str) -> InlineKeyboardMarkup | None:
    active = [o for o in shop.get_all(user_id) if o['status'] == 'active']
    if not active:
        return None
    rows = [
        [InlineKeyboardButton(
            text=f'❌ Отменить заказ #{o["id"]}',
            callback_data=f'cancel_order:{o["id"]}',
        )]
        for o in active
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


# ── Startup ───────────────────────────────────────────────────────────────────

async def on_startup():
    logger.info('Training intent classifier…')
    await asyncio.to_thread(intent_classifier.train)
    logger.info('Loading dialogues dataset…')
    await asyncio.to_thread(dialogues.load)

    from aiogram.types import BotCommand
    await bot.set_my_commands([
        BotCommand(command='start',   description='Начать разговор'),
        BotCommand(command='catalog', description='Каталог ирисок'),
        BotCommand(command='cart',    description='Моя корзина'),
        BotCommand(command='orders',  description='Мои заказы'),
        BotCommand(command='help',    description='Помощь'),
        BotCommand(command='reset',   description='Сбросить историю'),
    ])
    logger.info('Bot is ready.')


# ── Commands ──────────────────────────────────────────────────────────────────

@dp.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    user_id = str(message.from_user.id)
    name = message.from_user.first_name
    if name:
        shop.set_fact(user_id, 'name', name)
    greeting = f'👋 Привет, {name}!' if name else '👋 Привет!'
    await message.answer(
        f'{greeting} Я бот-помощник магазина ирисок.\n\n'
        '🍬 Нажмите «Каталог», чтобы выбрать из 10 вкусов ирисок — '
        'увидите состав, цену и сможете добавить в корзину.\n\n'
        'Можете также написать или сказать что-нибудь — я отвечу на любой вопрос!',
        reply_markup=_main_kb(),
    )


@dp.message(Command('catalog'))
async def cmd_catalog(message: Message):
    await message.answer(
        '🍬 <b>Каталог ирисок</b>\n\nВыберите вкус, чтобы узнать подробнее:',
        parse_mode='HTML',
        reply_markup=_catalog_inline(),
    )


@dp.message(Command('cart'))
async def cmd_cart(message: Message):
    await _show_cart(message, str(message.from_user.id))


@dp.message(Command('orders'))
async def cmd_orders(message: Message):
    await _show_orders(message, str(message.from_user.id))


@dp.message(Command('help'))
async def cmd_help(message: Message):
    await message.answer(
        '🤖 <b>Что я умею:</b>\n\n'
        '• Отвечать на вопросы на любую тему\n'
        '• Распознавать голосовые сообщения 🎙️\n'
        '• Рассказывать о наших ирисках 🍬\n'
        '• Добавлять товары в корзину 🛒\n'
        '• Принимать и отменять заказы 📦\n\n'
        'Просто напишите или скажите что-нибудь!',
        parse_mode='HTML',
        reply_markup=_main_kb(),
    )


@dp.message(Command('reset'))
async def cmd_reset(message: Message, state: FSMContext):
    user_id = str(message.from_user.id)
    shop.reset(user_id)
    await state.clear()
    await message.answer('История сброшена.', reply_markup=_main_kb())


# ── Cart helpers ──────────────────────────────────────────────────────────────

async def _show_cart(message: Message, user_id: str):
    if shop.is_empty(user_id):
        await message.answer(
            '🛒 Ваша корзина пуста.\n\nВыберите ириски из меню слева!',
            reply_markup=_main_kb(),
        )
        return
    await message.answer(
        shop.format_cart(user_id),
        parse_mode='HTML',
        reply_markup=_cart_inline(),
    )


# ── Orders helpers ────────────────────────────────────────────────────────────

async def _show_orders(message: Message, user_id: str):
    all_orders = shop.get_all(user_id)
    if not all_orders:
        await message.answer(
            '📦 У вас пока нет заказов.\n\nДобавьте ириски в корзину и оформите заказ!',
            reply_markup=_main_kb(),
        )
        return

    await message.answer(
        f'📦 <b>Ваши заказы ({len(all_orders)} шт.):</b>',
        parse_mode='HTML',
    )
    for o in reversed(all_orders):
        kb = None
        if o['status'] == 'active':
            kb = InlineKeyboardMarkup(inline_keyboard=[[
                InlineKeyboardButton(
                    text=f'❌ Отменить заказ #{o["id"]}',
                    callback_data=f'cancel_order:{o["id"]}',
                )
            ]])
        await message.answer(
            shop.format_order(o),
            parse_mode='HTML',
            reply_markup=kb,
        )


# ── Inline callbacks ──────────────────────────────────────────────────────────

@dp.callback_query(F.data.startswith('add:'))
async def cb_add(call: CallbackQuery):
    key = call.data[4:]
    user_id = str(call.from_user.id)
    shop.add(user_id, key)
    await call.answer(f'✅ {key} добавлены в корзину!')
    await call.message.edit_reply_markup(reply_markup=_item_inline(key))


@dp.callback_query(F.data == 'view_cart')
async def cb_view_cart(call: CallbackQuery):
    user_id = str(call.from_user.id)
    if shop.is_empty(user_id):
        await call.answer('Корзина пуста!', show_alert=True)
        return
    await call.message.answer(shop.format_cart(user_id), parse_mode='HTML',
                               reply_markup=_cart_inline())
    await call.answer()


@dp.callback_query(F.data.startswith('rm:'))
async def cb_remove(call: CallbackQuery):
    key = call.data[3:]
    user_id = str(call.from_user.id)
    shop.remove(user_id, key)
    await call.answer(f'Убрано: {key}')
    if shop.is_empty(user_id):
        await call.message.edit_text('🛒 Корзина пуста.')
    else:
        await call.message.edit_text(shop.format_cart(user_id), parse_mode='HTML',
                                     reply_markup=_cart_inline())


@dp.callback_query(F.data == 'clear_cart')
async def cb_clear(call: CallbackQuery):
    shop.clear_cart(str(call.from_user.id))
    await call.message.edit_text('🛒 Корзина очищена.')
    await call.answer()


@dp.callback_query(F.data == 'checkout')
async def cb_checkout(call: CallbackQuery, state: FSMContext):
    user_id = str(call.from_user.id)
    if shop.is_empty(user_id):
        await call.answer('Корзина пуста!', show_alert=True)
        return
    await state.set_state(Checkout.waiting_phone)
    await call.message.answer(
        '📦 <b>Оформление заказа</b>\n\n'
        'Шаг 1 из 2: введите ваш номер телефона или нажмите кнопку ниже.',
        parse_mode='HTML',
        reply_markup=_phone_kb(),
    )
    await call.answer()


@dp.callback_query(F.data == 'confirm_order')
async def cb_confirm(call: CallbackQuery, state: FSMContext):
    user_id = str(call.from_user.id)
    data    = await state.get_data()
    phone   = data.get('phone', '—')
    address = data.get('address', '—')
    items   = shop.get_cart(user_id)

    oid = shop.place(user_id, items, phone, address)
    logger.info('ORDER #%d: user=%s phone=%s address=%s items=%s',
                oid, user_id, phone, address, items)

    summary = (
        f'✅ <b>Заказ #{oid} подтверждён!</b>\n\n'
        f'{shop.format_cart(user_id)}\n\n'
        f'📱 Телефон: {phone}\n'
        f'📍 Адрес: {address}\n\n'
        f'Мы свяжемся с вами для уточнения деталей. Спасибо! 🍬\n\n'
        f'<i>Просмотреть или отменить заказ: /orders</i>'
    )
    await call.message.edit_text(summary, parse_mode='HTML')
    shop.clear_cart(user_id)
    await state.clear()
    await call.answer('Заказ оформлен!')


@dp.callback_query(F.data.startswith('cancel_order:'))
async def cb_cancel_order(call: CallbackQuery):
    user_id  = str(call.from_user.id)
    order_id = int(call.data.split(':')[1])
    success  = shop.cancel(user_id, order_id)
    if success:
        await call.message.edit_text(
            call.message.html_text.replace('✅', '❌').replace('[Активен]', '[Отменён]'),
            parse_mode='HTML',
            reply_markup=None,
        )
        await call.answer(f'Заказ #{order_id} отменён.')
    else:
        await call.answer('Не удалось отменить заказ (уже отменён или не найден).',
                          show_alert=True)


# ── Checkout FSM handlers ─────────────────────────────────────────────────────

@dp.message(Checkout.waiting_phone, F.contact)
async def checkout_contact(message: Message, state: FSMContext):
    phone = message.contact.phone_number
    await state.update_data(phone=phone)
    await state.set_state(Checkout.waiting_address)
    await message.answer(
        f'✅ Номер сохранён: {phone}\n\n'
        'Шаг 2 из 2: введите адрес доставки (город, улица, дом, квартира).',
        reply_markup=_main_kb(),
    )


@dp.message(Checkout.waiting_phone, F.text)
async def checkout_phone_text(message: Message, state: FSMContext):
    await state.update_data(phone=message.text.strip())
    await state.set_state(Checkout.waiting_address)
    await message.answer(
        '✅ Номер сохранён.\n\n'
        'Шаг 2 из 2: введите адрес доставки (город, улица, дом, квартира).',
        reply_markup=_main_kb(),
    )


@dp.message(Checkout.waiting_address, F.text)
async def checkout_address(message: Message, state: FSMContext):
    user_id = str(message.from_user.id)
    address = message.text.strip()
    await state.update_data(address=address)
    data  = await state.get_data()
    phone = data.get('phone', '—')
    summary = (
        f'📋 <b>Проверьте заказ:</b>\n\n'
        f'{shop.format_cart(user_id)}\n\n'
        f'📱 Телефон: {phone}\n'
        f'📍 Адрес: {address}'
    )
    await message.answer(summary, parse_mode='HTML', reply_markup=_confirm_inline())


# ── Catalog ───────────────────────────────────────────────────────────────────

@dp.message(F.text == '🍬 Каталог')
async def handle_catalog_btn(message: Message):
    await message.answer(
        '🍬 <b>Каталог ирисок</b>\n\nВыберите вкус, чтобы узнать подробнее:',
        parse_mode='HTML',
        reply_markup=_catalog_inline(),
    )


@dp.callback_query(F.data.startswith('cat:'))
async def cb_catalog_select(call: CallbackQuery):
    idx = int(call.data[4:])
    if idx < 0 or idx >= len(SWEET_NAMES):
        await call.answer('Товар не найден.')
        return
    key = SWEET_NAMES[idx]
    await call.message.answer(format_card(key), parse_mode='HTML', reply_markup=_item_inline(key))
    await call.answer()


@dp.callback_query(F.data == 'show_catalog')
async def cb_show_catalog(call: CallbackQuery):
    await call.message.answer(
        '🍬 <b>Каталог ирисок</b>\n\nВыберите вкус, чтобы узнать подробнее:',
        parse_mode='HTML',
        reply_markup=_catalog_inline(),
    )
    await call.answer()


# ── Sweet catalog tap (typed name or old text button) ─────────────────────────

@dp.message(F.text.in_(SWEET_NAMES))
async def handle_sweet_tap(message: Message, state: FSMContext):
    await state.clear()
    key = message.text
    await message.answer(format_card(key), parse_mode='HTML', reply_markup=_item_inline(key))


@dp.message(F.text == '🛒 Корзина')
async def handle_cart_btn(message: Message):
    await _show_cart(message, str(message.from_user.id))


@dp.message(F.text == '📦 Мои заказы')
async def handle_orders_btn(message: Message):
    await _show_orders(message, str(message.from_user.id))


@dp.message(F.text == '💬 Просто поговорить')
async def handle_chat_btn(message: Message):
    await message.answer(
        'Отлично! О чём поговорим? Задайте любой вопрос 😊',
        reply_markup=_main_kb(),
    )


# ── Feedback ──────────────────────────────────────────────────────────────────

@dp.message(F.text == '📝 Обратная связь')
async def handle_feedback_btn(message: Message, state: FSMContext):
    await state.set_state(Feedback.waiting_text)
    await message.answer(
        '📝 <b>Обратная связь</b>\n\n'
        'Напишите ваш отзыв, вопрос или пожелание — '
        'мы обязательно ответим в ближайшее время!\n\n'
        '<i>Нажмите «❌ Отмена», чтобы вернуться в главное меню.</i>',
        parse_mode='HTML',
        reply_markup=ReplyKeyboardMarkup(
            keyboard=[[KeyboardButton(text='❌ Отмена')]],
            resize_keyboard=True,
        ),
    )


@dp.message(Feedback.waiting_text, F.text)
async def feedback_received(message: Message, state: FSMContext):
    if message.text.strip() == '❌ Отмена':
        await state.clear()
        await message.answer('Отменено. Возвращаемся в главное меню.', reply_markup=_main_kb())
        return
    user_id = str(message.from_user.id)
    fid = shop.submit_feedback(user_id, message.text.strip())
    await state.clear()
    await message.answer(
        f'✅ <b>Обращение #{fid} принято!</b>\n\n'
        'Спасибо за обратную связь — мы рассмотрим ваше сообщение '
        'и ответим в ближайшее время. 🙏',
        parse_mode='HTML',
        reply_markup=_main_kb(),
    )


@dp.message(F.text == '📋 Мои обращения')
async def handle_feedback_list_btn(message: Message):
    user_id  = str(message.from_user.id)
    feedbacks = shop.get_feedback(user_id)
    if not feedbacks:
        await message.answer(
            '📋 У вас пока нет обращений.\n\n'
            'Нажмите «📝 Обратная связь», чтобы написать нам!',
            reply_markup=_main_kb(),
        )
        return
    await message.answer(
        f'📋 <b>Ваши обращения ({len(feedbacks)} шт.):</b>',
        parse_mode='HTML',
    )
    for fb in reversed(feedbacks):
        await message.answer(shop.format_feedback(fb), parse_mode='HTML')


# ── Voice ─────────────────────────────────────────────────────────────────────

@dp.message(F.voice)
async def handle_voice(message: Message, state: FSMContext):
    fsm = await state.get_state()
    if fsm in (Checkout.waiting_phone, Checkout.waiting_address):
        await message.answer('Пожалуйста, введите данные текстом.')
        return

    user_id = str(message.from_user.id)
    status  = await message.answer('🎙️ Распознаю голосовое сообщение…')

    file = await bot.get_file(message.voice.file_id)
    with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp:
        tmp_path = tmp.name
    await bot.download_file(file.file_path, tmp_path)

    try:
        text = await asyncio.to_thread(transcribe, tmp_path)
    finally:
        os.unlink(tmp_path)

    if not text:
        await status.edit_text(
            '❌ Не удалось распознать речь.\n'
            'Попробуйте написать текстом или говорите чётче и ближе к микрофону.'
        )
        return

    await status.delete()
    await _respond(message, user_id, text, voice_reply=True)


# ── Text ──────────────────────────────────────────────────────────────────────

@dp.message(F.text)
async def handle_text(message: Message, state: FSMContext):
    fsm = await state.get_state()
    if fsm in (Checkout.waiting_phone, Checkout.waiting_address):
        return
    user_id = str(message.from_user.id)
    await _respond(message, user_id, message.text, voice_reply=False)


# ── Core response ─────────────────────────────────────────────────────────────

async def _respond(message: Message, user_id: str, text: str, voice_reply: bool):
    ents = await asyncio.to_thread(_extract, text)
    if ents['PER'] and not shop.get_fact(user_id, 'name'):
        name = await asyncio.to_thread(_first_name, text)
        if name:
            shop.set_fact(user_id, 'name', name)

    shop.ctx_add(user_id, text)
    count  = shop.increment(user_id)
    result = await asyncio.to_thread(process, text)
    shop.push_sentiment(user_id, result.sentiment_score)
    response = await asyncio.to_thread(build_response, result, count, user_id)
    shop.add_turn(user_id, text, response)

    if voice_reply:
        try:
            from aiogram.types import BufferedInputFile
            audio_path = await asyncio.to_thread(synthesize, response)
            try:
                data = open(audio_path, 'rb').read()
                await message.answer_voice(BufferedInputFile(data, filename='voice.mp3'))
            finally:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
        except Exception as exc:
            logger.warning('Voice synthesis/send failed: %s', exc)

    await message.answer(response, reply_markup=_main_kb(), parse_mode='HTML')


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    dp.startup.register(on_startup)
    await dp.start_polling(bot)


if __name__ == '__main__':
    asyncio.run(main())
