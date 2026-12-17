import unittest

from streamlit.testing.v1 import AppTest

from src.components.data_ingestion import MODEL, ROOT


@unittest.skipUnless(MODEL.is_file(), "Train the pipeline before testing inference")
class TestApp(unittest.TestCase):
    def test_profiles(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        for contract in ("Month-to-month", "One year", "Two year"):
            app.radio[0].set_value(contract).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.metric[0].value.startswith("%"))
        phone = app.selectbox(key="Two yearPhoneService")
        phone.select("No" if phone.value == "Yes" else "Yes")
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertFalse(app.metric)
