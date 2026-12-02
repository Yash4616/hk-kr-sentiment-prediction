import random
import re
from pathlib import Path

import pytest

from senti.config import load_settings
from senti.nlp.clean import clean
from senti.nlp.lang import detect_lang
from senti.nlp.lexicon import LEXICON_DIR, lexicon_score, load_lexicons
from senti.nlp.textprices import extract_price_mentions
from senti.nlp.tickers import match_tickers

SETTINGS = load_settings()
HK = SETTINGS.exchanges["HK"]
KR = SETTINGS.exchanges["KR"]


# --- ticker matching ---------------------------------------------------------------------------

def test_numeric_alias_needs_context():
    assert match_tickers("I paid 700 dollars", HK) == []
    assert match_tickers("0700 升", HK) == ["0700"]
    assert match_tickers("#700 今日", HK) == ["0700"]


def test_short_code_with_suffix_or_cashtag():
    assert match_tickers("700.HK 好強", HK) == ["0700"]
    assert match_tickers("買咗 700 HK", HK) == ["0700"]
    assert match_tickers("$700 破頂", HK) == ["0700"]


@pytest.mark.parametrize("text", [
    "升咗 3.0700 倍", "1810.5 蚊", "9988% 增長", "9988元一股", "2026年 1810年", "A9988B", "價錢 12,0700",
])
def test_numeric_alias_adjacent_or_unit_is_ignored(text):
    assert match_tickers(text, HK) == []


def test_tencent_slang_alias():
    assert match_tickers("鵝廠今日勁升", HK) == ["0700"]


def test_latin_alias_case_and_boundary():
    assert match_tickers("tencent earnings", HK) == ["0700"]
    assert match_tickers("BYD升", HK) == ["1211"]
    assert match_tickers("mybydcar", HK) == []


def test_samsung_short_alias():
    assert match_tickers("삼전 가즈아", KR) == ["005930"]
    assert match_tickers("005930 상승", KR) == ["005930"]


def test_ambiguous_alias_needs_finance_word():
    assert match_tickers("今晚食小米粥", HK) == []
    assert match_tickers("小米股價升", HK) == ["1810"]
    assert match_tickers("小米 業績好", HK) == ["1810"]
    assert match_tickers("小米集團", HK) == ["1810"]


def test_multiple_tickers_sorted_unique():
    assert match_tickers("騰訊 同 美團 同 Tencent 都升", HK) == ["0700", "3690"]
    assert match_tickers("", HK) == []


# --- lexicon -----------------------------------------------------------------------------------

def test_lexicon_negation_flips():
    assert lexicon_score("唔會升", "zh")[0] < 0 < lexicon_score("會升", "zh")[0]


def test_zh_negator_lookalikes_do_not_flip():
    assert lexicon_score("不斷上升", "zh")[0] > 0
    assert lexicon_score("特別大升", "zh")[0] > 0
    assert lexicon_score("未來會升", "zh")[0] > 0


def test_zh_longest_match_counts_once():
    score, hits = lexicon_score("大跌", "zh")
    assert hits == 1 and score < 0
    assert lexicon_score("止跌", "zh")[0] > 0
    assert lexicon_score("割韭菜", "zh")[1] == 1


def test_korean_slang_polarity():
    assert lexicon_score("떡상 가즈아", "ko")[0] > 0.5
    assert lexicon_score("떡락 손절", "ko")[0] < -0.5


def test_korean_negation():
    assert lexicon_score("안 오른다", "ko")[0] < 0
    assert lexicon_score("상승하지 않는다", "ko")[0] < 0
    assert lexicon_score("안전 상승", "ko")[0] > 0


def test_english_negation_and_forms():
    assert lexicon_score("shares surged after earnings beat", "en")[0] > 0
    assert lexicon_score("not a surge", "en")[0] < 0
    assert lexicon_score("they didn't plunge", "en")[0] > 0
    assert lexicon_score("record high", "en")[1] == 1
    assert lexicon_score("bandwidth", "en") == (0.0, 0)


def test_emoji_count():
    assert lexicon_score("🚀🚀", "zh")[0] > 0
    assert lexicon_score("📉💀", "ko")[0] < 0
    assert lexicon_score("🔥", "en")[1] == 1


def test_no_hits_gives_zero():
    assert lexicon_score("今日天氣好", "zh") == (0.0, 0)
    assert lexicon_score("", "ko") == (0.0, 0)
    assert lexicon_score("hello world", "other") == (0.0, 0)


def test_score_bounds_on_random_strings():
    lex = load_lexicons()
    pool = [t for lang in lex.values() for side in lang.values() for t in side] + list("abc 不唔안못 🚀📉。.") + ["not", "no"]
    rng = random.Random(7)
    for _ in range(300):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
        for lang in ("zh", "ko", "en", "other"):
            s, n = lexicon_score(text, lang, lex)
            assert -1.0 <= s <= 1.0 and n >= 0
            assert (n == 0) <= (s == 0.0)


def test_lexicon_files_are_rich_and_consistent():
    lex = load_lexicons()
    assert sum(len(v) for v in lex["zh"].values()) >= 60
    assert sum(len(v) for v in lex["ko"].values()) >= 60
    assert sum(len(v) for v in lex["en"].values()) >= 40
    for lang, sides in lex.items():
        assert not set(sides["positive"]) & set(sides["negative"]), lang
        assert all(0.5 <= abs(w) <= 2.0 for side in sides.values() for w in side.values()), lang
        raw = (Path(LEXICON_DIR) / f"{lang}.yaml").read_text(encoding="utf-8")
        keys = re.findall(r'^\s+"([^"]+)":', raw, flags=re.M)
        assert len(keys) == len(set(keys)), f"duplicate key in {lang}.yaml"


# --- price mentions ----------------------------------------------------------------------------

def test_price_mentions_required_examples():
    assert extract_price_mentions("7만원 지지", "ko") == [70000]
    assert extract_price_mentions("420蚊", "zh") == [420]
    assert extract_price_mentions("Q3 2026 results", "en") == []
    assert extract_price_mentions("目標價450", "zh") == [450]


@pytest.mark.parametrize("text,expected", [
    ("7만원", [70000]),
    ("7.5만", [75000]),
    ("15만 원", [150000]),
    ("70,000원", [70000]),
    ("1만2천원", [12000]),
    ("삼성전자 목표가 85000 지지 70000", [85000, 70000]),
    ("시총 400억", []),
    ("3만 명 참여", []),
])
def test_price_mentions_korean(text, expected):
    assert extract_price_mentions(text, "ko") == expected


@pytest.mark.parametrize("text,expected", [
    ("目標價 450", [450]),
    ("400撐", [400]),
    ("阻力450", [450]),
    ("見500", [500]),
    ("守 400", [400]),
    ("跌穿 380", [380]),
    ("升穿420", [420]),
    ("企穩400", [400]),
    ("420.5蚊", [420.5]),
    ("騰訊 400-420蚊 好買", [400, 420]),
    ("HKD 380 支持", [380]),
    ("2026年見頂", []),
    ("升咗15%", []),
    ("0700 升", []),
    ("見0700", []),
    ("突破450點", []),
    ("20日線 支持", []),
])
def test_price_mentions_chinese(text, expected):
    assert extract_price_mentions(text, "zh") == expected


@pytest.mark.parametrize("text,expected", [
    ("target 420", [420]),
    ("TP 420", [420]),
    ("$420", [420]),
    ("HK$420.5", [420.5]),
    ("support at 420", [420]),
    ("resistance 450", [450]),
    ("price target of $1,250", [1250]),
    ("target 2026", []),
    ("$2026", [2026]),
    ("target 15%", []),
    ("Q3 2026 results", []),
    ("buy 0700.HK", []),
])
def test_price_mentions_english(text, expected):
    assert extract_price_mentions(text, "en") == expected


def test_price_mentions_repeats_and_order():
    assert extract_price_mentions("支持400蚊 阻力450蚊 再見400蚊", "zh") == [400, 450, 400]
    assert extract_price_mentions("", "zh") == []


# --- language ----------------------------------------------------------------------------------

def test_detect_lang():
    assert detect_lang("今日大市升咗好多") == "zh"
    assert detect_lang("삼성전자 가즈아") == "ko"
    assert detect_lang("shares rally after earnings") == "en"
    assert detect_lang("") == "other"
    assert detect_lang("1234 !!! 🚀") == "other"


def test_detect_lang_mixed_posts():
    assert detect_lang("Tencent 升咗好多") == "zh"
    assert detect_lang("삼성전자 Samsung 상승 가즈아") == "ko"
    assert detect_lang("Tencent beats estimates, 騰訊") == "en"


# --- cleaning ----------------------------------------------------------------------------------

def test_clean_strips_url_and_fullwidth_digits():
    out = clean("騰訊 ０７００ 升 https://example.com/a?b=1  好")
    assert "http" not in out and "example" not in out
    assert "0700" in out and "０" not in out
    assert out == "騰訊 0700 升 好"


def test_clean_html_and_zero_width_and_space():
    assert clean("<p>a&amp;b</p><br>c​d\n\n  e　f") == "a&b cd e f"
    assert clean("www.foo.com 好 t.me/chan/12") == "好"
    assert clean("") == ""


def test_clean_keeps_comparisons():
    assert clean("a < b and c > d") == "a < b and c > d"
