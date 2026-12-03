"""Run against a live PolicyLens API and UI with a dense index."""

import json
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest


def main():
    httpx.get(
        "http://127.0.0.1:8514/_stcore/health", trust_env=False
    ).raise_for_status()
    app = AppTest.from_file("app.py", default_timeout=90).run()
    cases = json.loads(Path("benchmark/queries.json").read_text())
    for i in (0, 2, 4, 6):
        case = cases[i]
        app.text_area[0].set_value(case["question"])
        app.button[0].click().run()
        assert not app.exception and not app.error
        text = app.text[0].value
        assert all(g["fact"] in text and g["date"] in text for g in case["gold"])
        if not case["gold"]:
            assert "insufficient supporting evidence" in text
        print(case["id"], text)
    app.text_area[0].set_value(cases[3]["question"])
    app.button[1].click().run()
    assert not app.exception and not app.error
    assert len(app.text) >= 2
    print("Side-by-side passages rendered:", len(app.text))


if __name__ == "__main__":
    main()
