"""Layer 8 — USSD channel (zero data, any GSM handset).

Implements the session protocol used by USSD aggregators such as Africa's Talking: each request carries the
session id, phone number, and the full input so far joined by ``*``; the response starts with ``CON`` (continue)
or ``END`` (final). Screens are kept under 182 characters, the usual USSD page limit.
"""

from __future__ import annotations

from ..models.language import CATALOGUE, ZONE_LEXICON

PRODUCTS = list(CATALOGUE["products"].items())  # (sku, label)
SHORT = {"rice_50kg": "Rice 50kg", "veg_oil_5l": "Veg oil 5L", "noodles_carton": "Noodles ctn",
         "detergent_pack": "Detergent", "water_bag": "Pure water bag", "tomato_basket": "Tomato basket"}
MAX_LEN = 182


def _zone(text: str) -> str | None:
    low = " " + text.lower().strip() + " "
    for phrase, zone in ZONE_LEXICON:
        if f" {phrase} " in low or low.strip() == phrase:
            return zone
    return None


def _menu_products() -> str:
    return "\n".join(f"{i}. {SHORT[s]}" for i, (s, _) in enumerate(PRODUCTS, 1))


def handle(live, session_id: str, phone: str, text: str) -> str:
    parts = [p for p in text.split("*")] if text else []
    if not parts:
        return "CON LagosChain Market\n1. Buy (best price)\n2. Track order\n3. Cancel order\n4. Check stock"
    choice = parts[0]
    if choice == "1":
        if len(parts) == 1:
            return "CON Choose product:\n" + _menu_products()
        try:
            sku = PRODUCTS[int(parts[1]) - 1][0]
        except (ValueError, IndexError):
            return "END Invalid product choice."
        if len(parts) == 2:
            return "CON Enter quantity (1-9):"
        if not parts[2].isdigit() or not 1 <= int(parts[2]) <= 9:
            return "END Invalid quantity."
        if len(parts) == 3:
            return "CON Enter delivery area (e.g. Yaba, Mile 12, Lekki):"
        zone = _zone(parts[3])
        if zone is None:
            return "END Area not served yet. Try Yaba, Oshodi, Ikeja, Lekki, Ajah or Mile 12."
        if len(parts) == 4:
            offers = live.offers(zone, sku, int(parts[2]))
            best = next((o for o in offers if o["feasible"]), offers[0] if offers else None)
            price = f"\nBest: N{best['total']:,.0f} ({best['company_name'].split()[0]})" if best else "\nNo stock online now"
            return f"CON {parts[2]} x {SHORT[sku]} to {CATALOGUE['zones'][zone]}{price}\n1. Confirm\n2. Cancel"[:MAX_LEN]
        if parts[4] != "1":
            return "END Order not placed."
        o = live.place_order(zone, sku, int(parts[2]), channel="ussd", user="ussd:" + phone)
        st = live.order_status(o.id)
        total = st["goods_ngn"] + st["delivery_quote_ngn"]
        return (f"END Order {o.id}: N{total:,.0f} from {st['company_name'].split()[0]}. Due {st['due']}. "
                f"SMS to {phone[-4:].rjust(len(phone), '*')}.")[:MAX_LEN]
    if choice in ("2", "3"):
        if len(parts) == 1:
            return "CON Enter order number (e.g. O123):"
        oid = parts[1].strip().upper()
        oid = oid if oid.startswith("O") else "O" + oid
        if choice == "2":
            st = live.order_status(oid)
            if st is None:
                return "END Order not found."
            extra = f" Delivered {st['delivered']}." if st["delivered"] else f" Due {st['due']}."
            return f"END {oid}: {st['status']}.{extra}"[:MAX_LEN]
        res = live.cancel_order(oid)
        return ("END Order cancelled." if res["ok"] else f"END Cannot cancel: {res['reason']}")[:MAX_LEN]
    if choice == "4":
        if len(parts) == 1:
            return "CON Choose product:\n" + _menu_products()
        try:
            sku = PRODUCTS[int(parts[1]) - 1][0]
        except (ValueError, IndexError):
            return "END Invalid product choice."
        if len(parts) == 2:
            return "CON Enter your area:"
        zone = _zone(parts[2])
        av = live.services.data.availability(sku, zone)
        total = sum(v[sku] for h, v in av["by_hub"].items() if av["online"][h])
        where = CATALOGUE["zones"].get(zone, "Lagos")
        return f"END {SHORT[sku]} for {where}: {'available' if total > 0 else 'out of stock'} ({total} units online)."[:MAX_LEN]
    return "END Invalid choice."
