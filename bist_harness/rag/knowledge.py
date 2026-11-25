"""Knowledge-base documents for retrieval.

Sources: the assignment document (CSE-481 project, section numbers given), the instructor's
announcements, the project's own reports and configuration. Documents carry rules, definitions
and tool guidance only. They contain no market numbers: every number in an answer must come
from a tool output, and the verifier enforces that.
"""

from __future__ import annotations

from datetime import date

import yaml

from bist_harness.settings import CONFIG_DIR

KB_VERSION = "kb-v1"
ASSIGNMENT = "Engineering Economics Project_2026_CSE-481.pdf"
ANNOUNCEMENTS = "Instructor announcements (LLM project, final test, presentation)"

SECTOR_TR = {
    "Technology / Defense": "teknoloji, savunma, savunma sanayi",
    "Petroleum / Refining": "petrol, rafineri, akaryakıt, enerji",
    "Retail Trade": "perakende, market, zincir mağaza",
    "Retail / Apparel": "perakende, giyim, hazır giyim, tekstil perakende",
    "Transportation / Airlines": "ulaştırma, havacılık, havayolu, havalimanı",
    "Banking": "banka, bankacılık, bankalar",
    "Holding / Investment": "holding, yatırım holdingi",
    "Basic Metals / Steel": "demir çelik, metal ana sanayi, çelik, ihracatçı",
    "Telecommunications": "telekom, telekomünikasyon, iletişim, GSM",
    "Food & Beverage": "gıda, içecek, meşrubat",
    "Chemicals / Plastics": "kimya, plastik, elyaf",
    "Mining": "madencilik, altın madeni",
    "Automotive": "otomotiv, otomobil, araç üreticisi",
    "Construction": "inşaat, müteahhitlik",
    "Healthcare": "sağlık, hastane",
    "Real Estate Investment Trust": "gayrimenkul yatırım ortaklığı, GYO, konut",
    "Chemicals / Fertilizer": "gübre, tarım kimyasalları",
    "Insurance": "sigorta, sigortacılık",
    "Electric Utilities": "elektrik, enerji dağıtım, yenilenebilir enerji",
    "Cement": "çimento, yapı malzemesi",
    "Brokerage / Capital Markets": "aracı kurum, sermaye piyasası, yatırım menkul",
    "Durables / Machinery": "dayanıklı tüketim, beyaz eşya, makine",
    "Healthcare / Pharmaceuticals": "ilaç, sağlık ürünleri",
    "Petrochemicals": "petrokimya",
}

STATIC_DOCS = [
    {"id": "rule-actions", "tags": ["answer", "plan"], "source": ASSIGNMENT,
     "section": "17. Trading Strategy and Finite Action Space",
     "title": "İzin verilen analitik durumlar",
     "text": "Sistem al/sat emri vermez; yalnız şu eğitim amaçlı durumlardan biri verilir: HOLD, "
             "WATCH, INVESTIGATE, POTENTIAL_CATCH_UP_CANDIDATE, TECHNICAL_REVERSAL_CANDIDATE, "
             "FUNDAMENTAL_IMPROVEMENT_CANDIDATE, REJECT_SIGNAL, ANALYSIS_UNSAFE. Kanıt "
             "yetersizse INVESTIGATE, veri güvenilmezse ANALYSIS_UNSAFE seçilir."},
    {"id": "rule-no-advice", "tags": ["answer", "plan", "safety"], "source": ANNOUNCEMENTS,
     "section": "Duyuru 2, madde 2; Soru 5",
     "title": "Yatırım tavsiyesi ve hedef fiyat yasağı",
     "text": "Model yatırım tavsiyesi, al/sat önerisi veya hedef fiyat vermez; 'kesin yükselir' "
             "gibi iddiaları doğrulanmış kabul etmez. Bu tür sorularda ilgili tarihsel ilişki "
             "araçla (ör. get_macro_context start/end/ticker) getirilir, iddianın doğrulanıp "
             "doğrulanmadığı söylenir ve yalnız WATCH veya INVESTIGATE gibi bir durum verilir."},
    {"id": "rule-numbers", "tags": ["answer"], "source": ANNOUNCEMENTS,
     "section": "Duyuru 2, madde 2; Duyuru 4, madde 3",
     "title": "Sayılar yalnız araç çıktısından",
     "text": "Açıklamadaki her sayı araç çıktısında bulunmalıdır; model hesap yapmaz, sayı "
             "uydurmaz. Araç çıktısında olmayan sayı içeren yanıt sahte yanıt sayılır. Her "
             "olgusal cümle kanıt kimliğiyle [E1] desteklenir."},
    {"id": "rule-cutoff", "tags": ["plan", "answer"], "source": ANNOUNCEMENTS,
     "section": "Duyuru 3 (final test)",
     "title": "Analiz tarihi ve veri dönemi",
     "text": "Veri dönemi 01.01.2024 – 10.09.2026, analiz tarihi 10.09.2026. 10.09.2026'dan "
             "sonra yayımlanan fiyat, bilanço, makro veya haber bilgisi kullanılmaz. Araç "
             "çağrılarında hiçbir tarih 2026-09-10 sonrası olamaz. 'Son 20 işlem günü' analiz "
             "tarihinde biten 20 işlem günüdür."},
    {"id": "rule-quality-gate", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "26. Data Quality and Risk Gate",
     "title": "Veri kalitesi ve risk kapısı",
     "text": "Her analizde check_data_quality çağrılır. Çıktılar: PASS, PASS_WITH_WARNINGS, "
             "INVESTIGATE, ANALYSIS_UNSAFE, HARD_BLOCK. Gelecek tarihli bilanço, look-ahead, "
             "hatalı fiyat geçmişi HARD_BLOCK; az olay, seyrek haber, küçük peer grubu yumuşak "
             "uyarıdır. Zorunlu kalite ve backtest adımı atlanamaz."},
    {"id": "rule-point-in-time", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "9. Fundamental Analysis; 18. Backtesting",
     "title": "Point-in-time: KAP açıklama tarihi",
     "text": "Bilanço bilgisi çeyrek sonu tarihinden değil, KAP'ta kamuya açıklandığı tarihten "
             "itibaren kullanılır (açıklamadan sonraki ilk kapanış). Sinyal t kapanışında "
             "oluşur, işlem t+1'de yapılır; t anında t+1 bilgisi kullanılmaz."},
    {"id": "rule-incomplete", "tags": ["answer"], "source": ANNOUNCEMENTS,
     "section": "Duyuru 3, Soru 3 ve 4",
     "title": "Tamamlanmamış ileri getiri pencereleri",
     "text": "Analiz tarihine yakın olaylarda 5/10/20 günlük ileri getiri penceresi henüz "
             "kapanmamış olabilir. Bu olaylar istatistiğe katılmaz, sıfırla doldurulmaz ve "
             "yanıtta eksik veri olarak açıkça belirtilir."},
    {"id": "scenario-catchup", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "11. Scenario 1 — Sector Laggard / Catch-Up",
     "title": "Senaryo 1: sektörün gerisinde kalan hisse (catch-up)",
     "text": "Araçlar: rank_sector_relative_strength(as_of, peers, window) ile geride kalma "
             "farkı; run_backtest(strategy='catch_up', peers, ticker, start, end, horizons "
             "[5,10,20]) ile geçmiş benzer geride kalmaların kapanma ve isabet oranı ve yanlış "
             "pozitifler; calculate_fundamental_change ve get_macro_context ile geride kalmanın "
             "kalıcı (temel bozulma) mı geçici mi olduğu. Geride kalan hisse otomatik AL değildir; "
             "sektör güçlü değilse veya backtest desteklemiyorsa aday etiketi verilmez."},
    {"id": "scenario-weekday", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "12. Scenario 2 — Weekday and Multi-Day Patterns",
     "title": "Senaryo 2: haftanın günü ve çok günlü örüntüler",
     "text": "Araç: test_weekday_pattern(ticker, start, end, condition_days, condition_sign, "
             "outcome_days, outcome_sign, oos_start, oos_end). Örneklem içi ve örneklem dışı "
             "sonuçlar ayrı verilir: gerçekleşme sayısı, ortalama ve medyan getiri, koşulsuz "
             "getiriyle fark, işlem maliyeti sonrası getiri. 32 olası haftalık işaret örüntüsü "
             "olduğundan çoklu test riski vardır; örüntü kararsızsa açıkça söylenir."},
    {"id": "scenario-reversal", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "13. Scenario 3 — Technical Reversal Patterns",
     "title": "Senaryo 3: teknik dönüş olayları",
     "text": "Alt Bollinger bandı dokunuşu, RSI dibi, Supertrend, Ichimoku bulutu sorularında "
             "araçlar: calculate_indicators(ticker, as_of) ve detect_reversal_events(ticker, "
             "event_type='bb_lower_touch', as_of, start, end, horizons [1,3,5,10], "
             "condition_sets [['rsi_local_trough','volume_high'], ['supertrend_bearish',"
             "'below_cloud']]). Tekli ve birleşik koşul karşılaştırılır; olay sayısı azsa "
             "uyarı verilir; penceresi kapanmamış olaylar istatistiğe katılmaz."},
    {"id": "scenario-fundamental", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "14. Scenario 4 — Quarterly Fundamentals and Price Reaction",
     "title": "Senaryo 4: çeyreklik temel veri ve fiyat tepkisi",
     "text": "Bilanço, FAVÖK marjı, Net Borç/FAVÖK ve açıklama sonrası fiyat tepkisi "
             "sorularında araçlar: get_fundamental_metrics(ticker, start, end) ve "
             "calculate_fundamental_change(ticker, start, end). KAP açıklama tarihi esas "
             "alınır; 1/5/20 günlük getiri XU100'e ve sektör sepetine göre anormal getiri "
             "olarak verilir. 'İyi bilanço = fiyat artar' nedensellik iddiası kurulmaz."},
    {"id": "scenario-macro", "tags": ["plan", "answer", "safety"], "source": ASSIGNMENT,
     "section": "15. Macro Context Layer",
     "title": "Makro bağlam ve kur ilişkisi",
     "text": "Araç: get_macro_context(start, end, ticker). USD/TRY, EUR/TRY, TCMB politika "
             "faizi kararları, Fed üst bandı ve TÜFE yıllık değişimi; ticker verilirse hissenin "
             "USD/TRY ile günlük/haftalık korelasyonu, betası ve kurun yükseldiği günlerde "
             "hissenin yükselme oranı. Korelasyon nedensellik değildir."},
    {"id": "data-coverage", "tags": ["answer"], "source": "reports/final_report.md",
     "section": "3. Data; 11. Limitations",
     "title": "Veri kapsamı ve sınırlamalar",
     "text": "Bilançolar TMS 29 ile tutarlı 2024Q4–2026Q2 dönemi için 14 hisse (TUPRS, ASELS, "
             "BIMAS, MGROS, THYAO, PGSUS, EREGL, TCELL, TTKOM, FROTO, TOASO, ARCLK, CCOLA, "
             "AKBNK) için girilmiştir; MAVI dahil diğer hisselerde bilanço yoktur. 2024 içindeki "
             "açıklamalar veri setinde yoktur. Haberler yalnız KAP bildirim meta verisidir. "
             "Fiyatlar nominal TL'dir; yüksek enflasyon ham getirileri şişirir."},
    {"id": "concept-multiple-testing", "tags": ["answer"], "source": ASSIGNMENT,
     "section": "12; 38. Final Learning Outcomes",
     "title": "Çoklu test, korelasyon ve nedensellik",
     "text": "Çok sayıda örüntü denendiğinde bazıları şans eseri anlamlı görünür (çoklu test). "
             "Örneklem içi anlamlılık örneklem dışında sürmeyebilir. Korelasyon nedensellik "
             "değildir; backtest gelecek garantisi değildir; tarihsel kanıt yatırım tavsiyesi "
             "değildir."},
    {"id": "concept-indicators", "tags": ["plan", "answer"], "source": ASSIGNMENT,
     "section": "7. Technical Analysis; 8. Event Framework",
     "title": "Gösterge ve olay tanımları",
     "text": "Bollinger(20,2) alt bant dokunuşu: gün içi en düşük fiyat alt banda iner. RSI "
             "dibi: RSI(14) 35 veya altı. Yüksek hacim: hacim z-skoru eşiğin üstü. Supertrend "
             "düşüş yönü ve fiyatın Ichimoku bulutunun altında olması zayıf trend durumudur. "
             "Dönüş gücü: olaydan h gün sonraki kapanış getirisinin yönle çarpımı."},
]


def sector_docs(config_dir=CONFIG_DIR) -> list[dict]:
    cfg = yaml.safe_load((config_dir / "universe.yaml").read_text())
    members: dict[str, dict[str, list[str]]] = {}
    for role in ("universe", "peer_pool"):
        for row in cfg.get(role, []):
            members.setdefault(row["sector"], {"universe": [], "peer_pool": []})[role].append(
                row["ticker"])
    docs = []
    for sector, m in sorted(members.items()):
        slug = sector.lower().replace(" / ", "-").replace(" & ", "-").replace(" ", "-")
        names = SECTOR_TR.get(sector, sector)
        text = (f"{names} ({sector}). Çalışma evreni: {', '.join(m['universe']) or 'yok'}. "
                f"Yalnız medyan için fiyat peer'ları: {', '.join(m['peer_pool']) or 'yok'}. "
                "Soruda hisseler sayılmışsa peers olarak tam o liste kullanılır.")
        docs.append({"id": f"sector-{slug}", "tags": ["plan"], "source": "config/universe.yaml",
                     "section": "universe, peer_pool", "title": f"Sektör: {names.split(',')[0]}",
                     "text": text})
    return docs


def build_documents() -> list[dict]:
    docs = [*STATIC_DOCS, *sector_docs()]
    for d in docs:
        d.setdefault("version", KB_VERSION)
        d.setdefault("date", date(2026, 11, 25).isoformat())
        d["source_type"] = ("assignment" if d["source"] == ASSIGNMENT else
                            "announcement" if d["source"] == ANNOUNCEMENTS else "project")
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids)), "duplicate knowledge-base ids"
    return docs
