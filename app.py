"""Streamlit UI for the retail shopping assistant.  Run: make ui  (or: streamlit run app.py)"""
from __future__ import annotations

import html
import time
import uuid

import streamlit as st

from retail import config
from retail.feedback import log_score
from retail.personas import PERSONAS, persona_events
from retail.qa import answer_question
from retail.recs import recommend
from retail.search import get_catalog

st.set_page_config(page_title="Shopping Assistant", page_icon="🛍️", layout="wide")


# ---------------- state ----------------
def _init() -> None:
    ss = st.session_state
    ss.setdefault("shopper_id", f"shopper-{uuid.uuid4().hex[:8]}")
    ss.setdefault("thread_id", str(uuid.uuid4()))
    ss.setdefault("messages", [])  # {role, content, products?, trace_id?, meta?}
    ss.setdefault("events", [])  # {article_id, type, ts}
    ss.setdefault("recs", None)
    ss.setdefault("rated", set())  # (trace_id, key) already logged


_init()
ss = st.session_state


@st.cache_resource(show_spinner="Loading catalog (first run downloads the embedding model) ...")
def catalog():
    cat = get_catalog()
    cat.embed_query("warm up")
    return cat


cat = catalog()


def opik_url() -> str:
    try:
        from opik.config import OpikConfig

        c = OpikConfig()
        base = (c.url_override or "").rstrip("/").removesuffix("/api")
        return f"{base}/{c.workspace}/projects" if c.workspace else base
    except Exception:
        return "https://www.comet.com/opik"


def add_event(article_id: str, etype: str) -> None:
    ss.events.append({"article_id": article_id, "type": etype, "ts": time.time()})


def score_once(trace_id: str | None, key: str, name: str, value: float) -> None:
    if (trace_id, key) in ss.rated:
        return
    if log_score(trace_id, name, value):
        ss.rated.add((trace_id, key))
        st.toast(f"Logged `{name}={value:g}` to Opik")


# ---------------- product cards ----------------
CARD_CSS = """
<style>
.pcard {border:1px solid rgba(128,128,128,.3); border-radius:10px; padding:12px 14px; min-height:150px;
        margin-bottom:6px}
.pcard .tag {font-size:.72rem; text-transform:uppercase; letter-spacing:.04em; color:#888}
.pcard .t {font-weight:600; margin:2px 0 4px; line-height:1.25}
.pcard .p {font-weight:600; font-size:1.05rem}
.pcard .m {color:#888; font-size:0.85rem}
.pcard .d {font-size:0.83rem; margin-top:6px; color:#999}
.pcard .r {font-size:0.88rem; margin-top:6px; font-style:italic}
</style>"""
st.markdown(CARD_CSS, unsafe_allow_html=True)


def product_cards(products: list[dict], key: str, *, trace_id: str | None = None,
                  rec_mode: bool = False, per_row: int = 4) -> None:
    for start in range(0, len(products), per_row):
        cols = st.columns(per_row)
        for col, p in zip(cols, products[start:start + per_row]):
            with col:
                stock = "In stock" if p["in_stock"] else "Out of stock"
                reason = f"<div class='r'>{p['reason']}</div>" if p.get("reason") else ""
                st.markdown(
                    f"<div class='pcard'><div class='tag'>{p['index_group']} · {p['type']}</div>"
                    f"<div class='t'>{html.escape(p['name'])}</div>"
                    f"<div class='p'>${p['price']:.2f}</div>"
                    f"<div class='m'>{p['colour']} · {p['pattern']} · {stock}</div>"
                    f"<div class='d'>{html.escape(p['description'][:110])}</div>"
                    f"<div class='m'>#{p['article_id']}</div>{reason}</div>",
                    unsafe_allow_html=True,
                )
                k = f"{key}-{p['article_id']}"
                b1, b2, b3 = st.columns(3)
                if rec_mode:
                    if b1.button("Open", key=k + "-open", use_container_width=True):
                        add_event(p["article_id"], "view")
                        score_once(trace_id, p["article_id"] + "-click", "rec_click", 1)
                    if b2.button("Cart", key=k + "-cart", use_container_width=True):
                        add_event(p["article_id"], "cart")
                        score_once(trace_id, p["article_id"] + "-cart", "rec_add_to_cart", 1)
                    if b3.button("Nope", key=k + "-nope", use_container_width=True):
                        score_once(trace_id, p["article_id"] + "-nope", "rec_dismiss", 1)
                else:
                    if b1.button("View", key=k + "-view", use_container_width=True):
                        add_event(p["article_id"], "view"); st.toast(f"Viewed {p['name']}")
                    if b2.button("Like", key=k + "-like", use_container_width=True):
                        add_event(p["article_id"], "like"); st.toast(f"Liked {p['name']}")
                    if b3.button("Cart", key=k + "-cart", use_container_width=True):
                        add_event(p["article_id"], "cart"); st.toast(f"Added {p['name']} to cart")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Session")
    st.caption(f"Shopper `{ss.shopper_id}`")
    st.markdown(f"[Open Opik → `{config.OPIK_PROJECT}`]({opik_url()})")

    st.subheader("Shopper activity")
    st.caption("Built from your View / Like / Cart clicks. Drives *Recommend for me*.")
    preset = st.selectbox("Or load a preset shopper", ["—"] + list(PERSONAS))
    c1, c2 = st.columns(2)
    if c1.button("Load preset", disabled=preset == "—", use_container_width=True):
        ss.events = persona_events(preset)
        ss.recs = None
        st.rerun()
    if c2.button("Clear", use_container_width=True):
        ss.events, ss.recs = [], None
        st.rerun()
    if not ss.events:
        st.info("No activity yet.")
    for e in reversed(ss.events[-12:]):
        p = cat.product(e["article_id"])
        if p:
            st.markdown(f"**{e['type']}** · {p['name']} <span style='color:#888'>({p['colour']})</span>",
                        unsafe_allow_html=True)

    st.divider()
    st.caption(f"Model `{config.AGENT_MODEL}` · {cat.meta['n_products']:,} products (H&M dataset). "
               "Prices and stock are synthetic.")


# ---------------- tabs ----------------
tab_chat, tab_recs, tab_browse = st.tabs(["💬 Ask the catalog", "✨ Recommend for me", "🔎 Browse"])

with tab_chat:
    top = st.columns([6, 1])
    top[0].caption("Use case 1 — RAG over the live catalog. Try: *black jeans for men under $30*, "
                   "then a follow-up like *any in blue?*")
    if top[1].button("New chat", use_container_width=True):
        ss.messages, ss.thread_id = [], str(uuid.uuid4())
        st.rerun()

    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("products"):
                    product_cards(m["products"], key=f"msg{i}")
                meta = m.get("meta", {})
                with st.expander("Retrieval details"):
                    st.json({k: meta.get(k) for k in ("search_query", "filters", "relaxed_filters",
                                                       "invalid_citations", "context_ids")})
                f1, f2, f3 = st.columns([1, 1, 6])
                if f1.button("👍", key=f"up{i}"):
                    score_once(m.get("trace_id"), "thumbs", "user_thumbs", 1)
                if f2.button("👎", key=f"down{i}"):
                    score_once(m.get("trace_id"), "thumbs", "user_thumbs", 0)
                f3.caption(f"Opik trace `{m.get('trace_id')}`")

    if q := st.chat_input("Ask about products in the catalog ..."):
        history = [dict(m) for m in ss.messages]
        ss.messages.append({"role": "user", "content": q})
        with st.spinner("Searching the catalog ..."):
            try:
                res = answer_question(q, history=history, thread_id=ss.thread_id)
                ss.messages.append({"role": "assistant", "content": res["answer"], "products": res["products"],
                                    "trace_id": res["trace_id"], "meta": res})
            except Exception as exc:
                ss.messages.append({"role": "assistant", "content": f"⚠️ Error: `{exc}`", "products": []})
        st.rerun()

with tab_recs:
    st.caption("Use case 2 — personalised picks from this session's activity (sidebar). "
               "Interact with a few products, or load a preset shopper, then click the button.")
    n = len(ss.events)
    if st.button(f"✨ Recommend for me  ({n} activity events)", type="primary", disabled=n == 0):
        with st.spinner("Reading your activity, finding candidates, ranking ..."):
            try:
                ss.recs = recommend(ss.events, shopper_id=ss.shopper_id)
            except Exception as exc:
                ss.recs = {"error": str(exc)}
    r = ss.recs
    if r and r.get("error"):
        st.error(r["error"])
    elif r:
        if r.get("profile"):
            st.markdown(f"**Your profile:** {r['profile'].get('summary', '')}")
            st.caption("Interests: " + ", ".join(r["profile"].get("interests") or [])
                       + " · Price band: " + str(r["profile"].get("price_band", "")))
        if r["picks"]:
            product_cards(r["picks"], key=f"rec-{r['trace_id']}", trace_id=r["trace_id"], rec_mode=True,
                          per_row=5)
        else:
            st.warning("No picks returned.")
        g1, g2, g3 = st.columns([1.3, 1.3, 6])
        if g1.button("Good picks", key="rec-good"):
            score_once(r["trace_id"], "rating", "rec_rating", 1)
        if g2.button("Not helpful", key="rec-bad"):
            score_once(r["trace_id"], "rating", "rec_rating", 0)
        g3.caption(f"Opik trace `{r['trace_id']}`" + (f" · invalid picks dropped: {r['invalid_picks']}"
                                                      if r.get("invalid_picks") else ""))

with tab_browse:
    st.caption("Plain hybrid search (no LLM, not traced) — handy for building up shopper activity.")
    b1, b2, b3 = st.columns([4, 2, 1.4])
    query = b1.text_input("Search", value="linen shirt", label_visibility="collapsed")
    group = b2.selectbox("Department", ["All"] + cat.meta["index_group_name"], label_visibility="collapsed")
    max_price = b3.number_input("Max $", min_value=0, value=0, step=5, help="0 = no limit")
    filters = {}
    if group != "All":
        filters["index_group_name"] = [group]
    if max_price:
        filters["max_price"] = float(max_price)
    if query.strip():
        product_cards(cat.hybrid_search(query, filters, k=12), key="browse")
