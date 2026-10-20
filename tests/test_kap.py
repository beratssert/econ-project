from datetime import date
from types import SimpleNamespace

from bist_harness.data.kap import MAX_ROWS, fetch_kap_disclosures, fetch_range


def row(i, codes="THYAO", subject="Özel Durum Açıklaması (Genel)", day="05.01.2026"):
    return {"publishDate": f"{day} 18:45:00", "stockCodes": codes, "subject": subject,
            "summary": "Yeni uçak siparişi", "disclosureIndex": i, "disclosureCategory": "ODA"}


def fake_post(pages):
    calls = []

    def post(url, json, timeout):
        calls.append((json["fromDate"], json["toDate"]))
        return SimpleNamespace(status_code=200, json=lambda: pages(json))

    post.calls = calls
    return post


def test_capped_response_is_split():
    def pages(body):
        if body["fromDate"] == "2026-01-01" and body["toDate"] == "2026-01-04":
            return [row(i) for i in range(MAX_ROWS)]
        return [row(1000 + hash(body["fromDate"]) % 100)]

    post = fake_post(pages)
    rows = fetch_range(date(2026, 1, 1), date(2026, 1, 4), post, sleep_s=0)
    assert len(post.calls) == 3 and len(rows) == 2
    assert post.calls[1] == ("2026-01-01", "2026-01-02")


def test_filters_universe_noise_and_builds_schema():
    def pages(body):
        return [row(1, "THYAO, PGSUS"), row(2, "XYZ"),
                row(3, "ISMEN", subject="Yatırım Kuruluşu Varant - Sertifika Bildirimi")]

    df = fetch_kap_disclosures(date(2026, 1, 1), date(2026, 1, 3), ["THYAO", "PGSUS", "ISMEN"],
                               http_post=fake_post(pages), sleep_s=0)
    assert set(df["ticker"]) == {"THYAO", "PGSUS"}
    assert df.attrs["noise_removed"] == 1
    r = df.iloc[0]
    assert r["url"] == "https://www.kap.org.tr/tr/Bildirim/1" and r["source"] == "KAP"
    assert str(r["published_ts"]) == "2026-01-05 18:45:00"
    assert {"event_id", "headline", "kap_category"} <= set(df.columns)


def test_rate_limit_is_retried_with_backoff():
    statuses = iter([429, 429, 200])
    waits = []

    def post(url, json, timeout):
        return SimpleNamespace(status_code=next(statuses), json=lambda: [row(1)])

    rows = fetch_range(date(2026, 1, 1), date(2026, 1, 2), post, sleep_s=0,
                       sleep=waits.append)
    assert len(rows) == 1 and waits == [30, 60]
