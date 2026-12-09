from api import app
def test_missing_text_is_400():
    assert app.test_client().post("/predict",json={}).status_code==400
def test_blank_text_is_400():
    assert app.test_client().post("/predict",json={"text":" "}).status_code==400
