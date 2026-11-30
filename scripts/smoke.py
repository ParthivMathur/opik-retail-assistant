"""End-to-end smoke test: one Q&A turn, one follow-up, one recommendation. Sends 3 traces to Opik.

    make smoke
"""
import json
import uuid

import opik

from retail.personas import persona_events
from retail.qa import answer_question
from retail.recs import recommend


def main() -> None:
    thread = f"smoke-{uuid.uuid4().hex[:6]}"
    q1 = "black slim jeans for men under $30"
    r1 = answer_question(q1, thread_id=thread)
    print(f"\nQ: {q1}\nA: {r1['answer']}\n   filters={r1['filters']} trace={r1['trace_id']}")

    history = [{"role": "user", "content": q1},
               {"role": "assistant", "content": r1["answer"], "products": r1["products"]}]
    q2 = "do any of those come in blue?"
    r2 = answer_question(q2, history=history, thread_id=thread)
    print(f"\nQ: {q2}\nA: {r2['answer']}\n   filters={r2['filters']} trace={r2['trace_id']}")

    rec = recommend(persona_events("Weekend runner"), shopper_id="smoke-runner")
    print(f"\nProfile: {json.dumps(rec['profile'])}")
    for p in rec["picks"]:
        print(f"  - {p['name']} ({p['type']}, ${p['price']}): {p['reason']}")
    print(f"  trace={rec['trace_id']} invalid={rec.get('invalid_picks')}")

    opik.flush_tracker()


if __name__ == "__main__":
    main()
