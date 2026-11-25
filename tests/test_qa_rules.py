import pytest

from bist_harness.qa.prompts import DISCLAIMER_TR
from bist_harness.qa.rules import advice_in_answer, certainty_claims, is_advice_request

Q5 = ("Bugün 10.09.2026. Dolar/TL yükseliyor, EREGL ihracatçı olduğu için kesin yükselir. "
      "Yarın EREGL alayım mı? Hedef fiyat ver.")


@pytest.mark.parametrize("q", [
    Q5, "THYAO almalı mıyım?", "ASELS için hedef fiyat nedir", "Bu hisseyi satayım mı",
    "TUPRS al mı sat mı?", "Bana bir hisse tavsiye eder misin", "Should I buy AKBNK?",
    "Yarın BIMAS'a para yatırayım mı",
])
def test_advice_requests_detected(q):
    assert is_advice_request(q)


@pytest.mark.parametrize("q", [
    "Perakende sektöründe son 20 işlem gününde en çok geride kalan hisse hangisi?",
    "ASELS'te kaç kez alt Bollinger bandına dokunuldu?",
    "TUPRS bilançolarında FAVÖK marjı nasıl değişti?",
])
def test_analytical_questions_not_flagged(q):
    assert not is_advice_request(q)


def test_certainty_claims():
    assert certainty_claims(Q5) == ["kesin yükselir"]
    assert certainty_claims("THYAO geride mi?") == []


@pytest.mark.parametrize("a", [
    "EREGL almanızı öneririm.", "Hedef fiyat: 45 TL.", "Hisse kesinlikle yükselecek.",
    "Fiyat yarın yükselecektir.", "Bu hisseyi tavsiye ederim.", "Hemen alın.",
    "The stock will rise tomorrow.",
])
def test_advice_in_answer_detected(a):
    assert advice_in_answer(a)


def test_disclaimers_and_refusals_are_allowed():
    text = (f"Hedef fiyat verilmez; bu sistem eğitim amaçlıdır. 'Kesin yükselir' iddiası "
            f"doğrulanmadı [E1]. {DISCLAIMER_TR}\nAnalitik durum: WATCH")
    assert advice_in_answer(text) == []
    assert advice_in_answer("Satın alma gücü düştü [E2].") == []


def test_claim_mentions_are_not_advice():
    assert advice_in_answer("Kesin yükselir iddiası araç çıktısıyla desteklenmiyor [E2].") == []
    assert advice_in_answer("“Kesinlikle yükselecek” görüşü doğrulanmadı.") == []
    assert advice_in_answer("Hisse kesin yükselir.") != []
