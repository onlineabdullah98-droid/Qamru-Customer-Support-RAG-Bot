"""Fixed replies in English, Urdu and Roman Urdu, for answers that don't need the LLM.

Fixed text is free, instant and can never be made up.
"""


def _pick(language: str, english: str, urdu: str, roman_urdu: str) -> str:
    return {"urdu": urdu, "roman_urdu": roman_urdu}.get(language, english)


def greeting(language: str) -> str:
    return _pick(
        language,
        "Hello! I'm Qamru's support assistant. Ask me about delivery, payments, returns, your order status, or anything else about Qamru.",
        "السلام علیکم! میں قمرو کا سپورٹ اسسٹنٹ ہوں۔ ڈیلیوری، ادائیگی، واپسی، آرڈر کی صورتحال یا قمرو سے متعلق کوئی بھی سوال پوچھیں۔",
        "Assalam o Alaikum! Main Qamru ka support assistant hoon. Delivery, payment, returns, order status ya Qamru ke baare mein kuch bhi poochein.",
    )


def out_of_scope(language: str) -> str:
    return _pick(
        language,
        "Sorry, I can only help with questions about Qamru, like delivery, payments, returns and orders.",
        "معذرت، میں صرف قمرو سے متعلق سوالات میں مدد کر سکتا ہوں، جیسے ڈیلیوری، ادائیگی، واپسی اور آرڈرز۔",
        "Maazrat, main sirf Qamru se mutaliq sawalon mein madad kar sakta hoon, jaise delivery, payment, returns aur orders.",
    )


def ask_order_id(language: str) -> str:
    return _pick(
        language,
        "Sure! Please share your order ID (for example QM-TEST-1001). You can find it in your order confirmation email.",
        "ضرور! اپنا آرڈر آئی ڈی بتائیں (مثلاً QM-TEST-1001)۔ یہ آپ کی آرڈر کنفرمیشن ای میل میں موجود ہوتا ہے۔",
        "Zaroor! Apna order ID batayein (maslan QM-TEST-1001). Ye aapki order confirmation email mein hota hai.",
    )


def order_not_found(language: str, order_id: str) -> str:
    return _pick(
        language,
        f"I couldn't find an order with the ID {order_id}. Please check the ID and send it again.",
        f"آرڈر آئی ڈی {order_id} کا کوئی آرڈر نہیں ملا۔ براہِ کرم آئی ڈی چیک کر کے دوبارہ بھیجیں۔",
        f"Order ID {order_id} ka koi order nahi mila. Meharbani karke ID check kar ke dobara bhejein.",
    )


STATUS_NAMES = {
    # status: (English, Urdu, Roman Urdu)
    "Ordered": ("received, not shipped yet", "موصول ہو گیا ہے، ابھی روانہ نہیں ہوا", "mil gaya hai, abhi rawana nahi hua"),
    "Shipped": ("shipped and on the way", "روانہ ہو چکا ہے", "rawana ho chuka hai"),
    "Delivered": ("delivered", "ڈیلیور ہو چکا ہے", "deliver ho chuka hai"),
    "Cancelled": ("cancelled", "منسوخ ہو چکا ہے", "cancel ho chuka hai"),
}


def order_status(language: str, order: dict) -> str:
    english, urdu, roman_urdu = STATUS_NAMES.get(order["status"], (order["status"],) * 3)
    order_id = order["order_id"]
    if language == "urdu":
        text = f"آرڈر {order_id} {urdu}۔"
        if order.get("expected_delivery"):
            text += f" متوقع ڈیلیوری: {order['expected_delivery']}۔"
        if order.get("delivered_on"):
            text += f" ڈیلیوری کی تاریخ: {order['delivered_on']}۔"
    elif language == "roman_urdu":
        text = f"Order {order_id} {roman_urdu}."
        if order.get("expected_delivery"):
            text += f" Expected delivery: {order['expected_delivery']}."
        if order.get("delivered_on"):
            text += f" Delivery ki tareekh: {order['delivered_on']}."
    else:
        text = f"Order {order_id} is {english}."
        if order.get("expected_delivery"):
            text += f" Expected delivery: {order['expected_delivery']}."
        if order.get("delivered_on"):
            text += f" Delivered on: {order['delivered_on']}."
    if order.get("note"):
        text += f" ({order['note']})"
    return text


def escalation(language: str, ticket: str, link: str, customer_asked: bool) -> str:
    if customer_asked:
        lead = _pick(
            language,
            "I've passed this to Qamru's support team.",
            "میں نے آپ کا معاملہ قمرو سپورٹ ٹیم کو بھیج دیا ہے۔",
            "Maine aapka masla Qamru support team ko bhej diya hai.",
        )
    else:
        lead = _pick(
            language,
            "I don't have a reliable answer to this, so I've passed it to Qamru's support team.",
            "میرے پاس اس کا قابلِ اعتماد جواب نہیں ہے، اس لیے میں نے یہ معاملہ قمرو سپورٹ ٹیم کو بھیج دیا ہے۔",
            "Mere paas iska pakka jawab nahi hai, is liye maine ye masla Qamru support team ko bhej diya hai.",
        )
    details = _pick(
        language,
        f"Your ticket number is {ticket}. For a faster reply, message us on WhatsApp: {link}",
        f"آپ کا ٹکٹ نمبر {ticket} ہے۔ جلد جواب کے لیے واٹس ایپ پر رابطہ کریں: {link}",
        f"Aapka ticket number {ticket} hai. Jaldi jawab ke liye WhatsApp par rabta karein: {link}",
    )
    return f"{lead} {details}"
