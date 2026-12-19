"""Parse UtaiSynthesizer's generated G2P tables (read-only) into Python dicts."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTAI_INF = os.path.join(ROOT, "data", "utai", "inference")

_ENTRY_STR = re.compile(r'\("((?:[^"\\]|\\.)*)",\s*"((?:[^"\\]|\\.)*)"\)')
_ENTRY_SEQ = re.compile(r'\("((?:[^"\\]|\\.)*)",\s*&\[([^\]]*)\]\)')
_ENTRY_INT = re.compile(r'\("((?:[^"\\]|\\.)*)",\s*(-?\d+)\)')


def _section(text, name):
    m = re.search(r'pub const %s\s*:[^=]*=\s*&\[(.*?)\];' % re.escape(name), text, re.S)
    if not m:
        raise KeyError(name)
    return m.group(1)


def _unescape(s):
    return s.replace('\\"', '"').replace('\\\\', '\\')


def load_tables():
    with open(os.path.join(UTAI_INF, "score2cv_tables.rs"), encoding="utf-8") as f:
        t1 = f.read()
    with open(os.path.join(UTAI_INF, "g2p_tables.rs"), encoding="utf-8") as f:
        t2 = f.read()

    phone_to_id = {}
    for k, v in _ENTRY_INT.findall(_section(t1, "PHONE_TO_ID")):
        phone_to_id[_unescape(k)] = int(v)

    kana = {}
    for k, v in _ENTRY_STR.findall(_section(t1, "KANA")):
        kana[_unescape(k)] = _unescape(v)
    for k, v in _ENTRY_STR.findall(_section(t2, "KANA_EXTRA")):
        kana.setdefault(_unescape(k), _unescape(v))

    r2ipa = {}
    for k, seq in _ENTRY_SEQ.findall(_section(t1, "R2IPA")):
        r2ipa[_unescape(k)] = re.findall(r'"((?:[^"\\]|\\.)*)"', seq)
    for k, seq in _ENTRY_SEQ.findall(_section(t2, "R2IPA_EXTRA")):
        r2ipa.setdefault(_unescape(k), re.findall(r'"((?:[^"\\]|\\.)*)"', seq))
    # S86 training-alignment override + OpenUtau romanize output for ん ("N")
    r2ipa["ni"] = ["n", "i"]
    r2ipa["n"] = ["ɴ"]
    return phone_to_id, kana, r2ipa


def _load_g2p_text():
    with open(os.path.join(UTAI_INF, "g2p_tables.rs"), encoding="utf-8") as f:
        return f.read()


def load_stage2_tables():
    """Parse UtaiSynthesizer's traditional->IPA maps and dict fixes (read-only)."""
    text = _load_g2p_text()
    def str_map(name):
        return {_unescape(k): _unescape(v) for k, v in _ENTRY_STR.findall(_section(text, name))}
    def str_list(name):
        body = _section(text, name)
        return [_unescape(s) for s in re.findall(r'"((?:[^"\\]|\\.)*)"', body)]
    return dict(
        initials=str_map("OPENCPOP_INITIALS_IPA"),
        finals=str_map("OPENCPOP_FINALS_IPA"),
        arpabet=str_map("ARPABET_IPA"),
        mfa_normalize=str_map("MFA_NORMALIZE"),
        fix_a1_dental=set(str_list("FIX_A1_DENTAL")),
        fix_a1_retro=set(str_list("FIX_A1_RETRO")),
        fix_c2=str_map("FIX_C2"),
        fix_c3=str_map("FIX_C3_GLOBAL"),
    )


def _apply_stage2_fixes(ipa, lang, st):
    out = []
    for i, ph in enumerate(ipa):
        if lang == "zh" and ph == "i":
            prev = ipa[i - 1] if i > 0 else None
            if prev in st["fix_a1_dental"]:
                out.append("ɹ̩")
                continue
            if prev in st["fix_a1_retro"]:
                out.append("ɻ̩")
                continue
        if lang != "ja" and ph in st["fix_c2"]:
            out.append(st["fix_c2"][ph])
            continue
        if ph in st["fix_c3"]:
            out.append(st["fix_c3"][ph])
            continue
        out.append(ph)
    return out


def zh_tokens_to_ipa(tokens, st):
    """openCpop traditional phones -> IPA (UtaiSynthesizer stage2 zh)."""
    conv = []
    for p in tokens:
        if p in ("SP", "AP"):
            conv.append(p)
        elif p in st["initials"]:
            conv.append(st["initials"][p])
        elif p in st["finals"]:
            conv.append(st["finals"][p])
        else:
            conv.append(p)
    return _apply_stage2_fixes(conv, "zh", st)


def arpabet_tokens_to_ipa(tokens, st):
    """ARPABET (with optional stress digit) -> IPA (UtaiSynthesizer stage2 en)."""
    conv = []
    for p in tokens:
        low = p.lower()
        if low in ("sil", "sp", "spn"):
            conv.append("SP")
            continue
        up = p.upper()
        if up == "AH" or up in ("AH0", "AH1", "AH2"):
            conv.append("ə" if up in ("AH", "AH0") else "ʌ")
            continue
        base = up[:-1] if up and up[-1] in "012" else up
        conv.append(st["arpabet"].get(base, p))
    return _apply_stage2_fixes(conv, "en", st)


def mfa_tokens_to_ipa(tokens, st):
    """MFA traditional phones (de/fr/es/it) -> our 210-phone IPA inventory.

    Mirrors UtaiSynthesizer g2p::convert_mfa + apply_fixes for non-zh/non-ja:
    empty/spn -> SP, MFA_NORMALIZE, FIX_C2 (palatal de-narrow), FIX_C3 (dead tokens).
    """
    conv = []
    for p in tokens:
        if p == "" or p == "spn":
            conv.append("SP")
            continue
        ph = st["mfa_normalize"].get(p, p)
        conv.append(ph)
    return _apply_stage2_fixes(conv, "fr", st)


RESTS = {"R", "r", "", "rest", "sil", "pau"}
SUSTAINS = {"-", "ー", "+"}


def lyric_to_phones(lyr, kana, r2ipa):
    """Return ('rest', None) | ('breath', ['AP']) | ('sustain', None) | ('phones', [ipa...]) | ('unknown', None)."""
    s0 = lyr.strip()
    if s0 in RESTS:
        return ("rest", None)
    if s0 in ("AP", "ap"):
        return ("breath", ["AP"])
    if s0 in SUSTAINS:
        return ("sustain", None)
    if s0 in ("っ", "cl", "q"):
        return ("phones", ["ʔ"])
    # kana chain: whole, first 2 chars, first char
    romaji = None
    if s0 in kana:
        romaji = kana[s0]
    else:
        for n in (2, 1):
            if len(s0) >= n and s0[:n] in kana:
                romaji = kana[s0[:n]]
                break
    s = (romaji if romaji is not None else s0).lower()
    if s in r2ipa:
        return ("phones", list(r2ipa[s]))
    if len(s) >= 3 and s[0] == s[1]:
        rest = s[1:]
        if rest in r2ipa:
            return ("phones", ["ʔ"] + list(r2ipa[rest]))
    if s.startswith("tch"):
        rest = "ch" + s[3:]
        if rest in r2ipa:
            return ("phones", ["ʔ"] + list(r2ipa[rest]))
    return ("unknown", None)