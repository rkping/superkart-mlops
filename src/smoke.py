"""Exercise the deployed UI entry point against the serialized model."""
from streamlit.testing.v1 import AppTest
from src.data import ROOT


def check():
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception, app.exception
    app.button[0].click().run()
    assert not app.exception, app.exception
    result = float(app.metric[0].value.replace(",", ""))
    assert result > 0
    print(f"App form submitted successfully. Default scenario revenue: {result:,.2f}")


if __name__ == "__main__":
    check()
