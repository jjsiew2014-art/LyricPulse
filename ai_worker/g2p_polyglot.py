from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Sequence

from pypinyin import Style, pinyin

# Characteristic colloquial Cantonese characters that strongly signal Yue (粤语) lyrics
CANTONESE_MARKERS = set(
    "唔嘅喺咁咗咩啲畀睇諗冇佢係嘢嚟啱靚晒咪㗎啦囉喎揾搵噃"
)

# Common Cantonese Jyutping dictionary covering classic & modern HK pop / KTV vocabulary.
# Stored compactly as "char:jyutping" pairs and expanded once at import time.
_JYUTPING_PAIRS = """
今:gam1 天:tin1 我:ngo5 寒:hon4 夜:je6 裡:leoi5 里:leoi5 看:hon3 雪:syut3 飄:piu1 飘:piu1 過:gwo3 过:gwo3
懷:waai4 怀:waai4 著:zoek6 着:zoek6 冷:laang5 卻:koek3 却:koek3 了:liu5 的:dik1 心:sam1 窩:wo1 窝:wo1 遠:jyun5 远:jyun5 方:fong1
海:hoi2 闊:fut3 阔:fut3 空:hung1 原:jyun4 諒:loeng6 谅:loeng6 這:ze2 这:ze2 一:jat1 生:sang1 不:bat1 羈:gei1 羁:gei1
放:fong3 縱:zung3 纵:zung3 愛:oi3 爱:oi3 自:zi6 由:jau4 也:jaa5 會:wui5 会:wui5 怕:paa3 有:jau5 日:jat6
跌:dit3 倒:dou2 唔:m4 嘅:ge3 喺:hai2 咁:gam3 咗:zo2 咩:me1 啲:di1 畀:bei2 睇:tai2
諗:nam2 冇:mou5 佢:keoi5 係:hai6 嘢:je5 嚟:lei4 啱:ngaam1 靚:leng3 晒:saai3 咪:mai5
㗎:gaa3 啦:laa1 囉:lo1 喎:wo3 揾:wan2 搵:wan2 喜:hei2 歡:fun1 你:nei5 那:naa5 雙:soeng1 双:soeng1
眼:ngaan5 動:dung6 动:dung6 人:jan4 笑:siu3 聲:seng1 声:seng1 更:gang3 迷:mai4 願:jyun6 愿:jyun6 再:zoi3 可:ho2
輕:hing1 轻:hing1 撫:fu2 抚:fu2 面:min6 孔:hung2 挽:waan5 手:sau2 說:syut3 说:syut3 夢:mung6 梦:mung6 話:waa6 话:waa6 像:zoeng6
昨:zok3 向:hoeng3 前:cin4 走:zau2 千:cin1 闕:kyut3 歌:go1 明:ming4 月:jyut6 光:gwong1
照:ziu3 地:dei6 上:soeng6 風:fung1 风:fung1 雨:jyu5 中:zung1 追:zeoi1 趕:gon2 赶:gon2 多:do1 少:siu2
次:ci3 迎:jing4 與:jyu5 与:jyu5 嘲:zaau1 從:cung4 从:cung4 沒:mut6 没:mut6 棄:hei3 弃:hei3 理:lei5 想:soeng2 真:zan1
情:cing4 好:hou2 知:zi1 道:dou6 點:dim2 解:gaai2 邊:bin1 个:go3 個:go3 都:dou1 要:jiu3 等:dang2
待:doi6 黑:hak1 結:git3 结:git3 束:cuk1 依:ji1 然:jin4 守:sau2 候:hau6 星:sing1 閃:sim2 闪:sim2 爍:soek3
二:ji6 三:saam1 四:sei3 五:ng5 六:luk6 七:cat1 八:baat3 九:gau2 十:sap6 百:baak3 萬:maan6 万:maan6
年:nin4 時:si4 时:si4 間:gaan1 间:gaan1 分:fan1 秒:miu5 鐘:zung1 钟:zung1 刻:hak1 早:zou2 晚:maan5 朝:ziu1 夕:zik6
春:ceon1 夏:haa6 秋:cau1 冬:dung1 花:faa1 落:lok6 開:hoi1 开:hoi1 葉:jip6 叶:jip6 樹:syu6 树:syu6 草:cou2 山:saan1
水:seoi2 河:ho4 湖:wu4 雲:wan4 云:wan4 霧:mou6 雾:mou6 雷:leoi4 電:din6 电:din6 霜:soeng1 晴:cing4 陰:jam1 阴:jam1
紅:hung4 红:hung4 藍:laam4 蓝:laam4 白:baak6 黃:wong4 黄:wong4 綠:luk6 绿:luk6 紫:zi2 灰:fui1 亮:loeng6 暗:am3
來:loi4 来:loi4 去:heoi3 出:ceot1 入:jap6 返:faan1 回:wui4 到:dou3 留:lau4 離:lei4 离:lei4 別:bit6 别:bit6
忘:mong4 記:gei3 记:gei3 念:nim6 掛:gwaa3 挂:gwaa3 牽:hin1 牵:hin1 戀:lyun2 恋:lyun2 癡:ci1 醉:zeoi3 醒:sing2
痛:tung3 苦:fu2 悲:bei1 傷:soeng1 伤:soeng1 哭:huk1 泣:jap1 淚:leoi6 泪:leoi6 甜:tim4 蜜:mat6
溫:wan1 温:wan1 暖:nyun5 柔:jau4 貼:tip3 贴:tip3 擁:jung2 拥:jung2 抱:pou5 吻:man5 拖:to1 陪:pui4 伴:bun6
永:wing5 恆:hang4 恒:hang4 久:gau2 暫:zaam6 暂:zaam6 錯:co3 错:co3 對:deoi3 对:deoi3 誰:seoi4 谁:seoi4 問:man6 问:man6 答:daap3 聽:teng1 听:teng1
講:gong2 讲:gong2 唱:coeng3 寫:se2 写:se2 讀:duk6 读:duk6 畫:waa2 画:waa2 變:bin3 变:bin3 化:faa3 成:sing4 為:wai4 为:wai4 作:zok3
飛:fei1 飞:fei1 翔:coeng4 跳:tiu3 跑:paau2 停:ting4 企:kei5 坐:co6 睡:seoi6 飲:jam2 饮:jam2 食:sik6
得:dak1 失:sat1 給:kap1 给:kap1 送:sung3 帶:daai3 带:daai3 買:maai5 买:maai5 賣:maai6 卖:maai6 找:zaau2 尋:cam4 寻:cam4 遇:jyu6
見:gin3 见:gin3 望:mong6 偷:tau1 藏:cong4 露:lou6 感:gam2 覺:gok3 觉:gok3 思:si1 憶:jik1 忆:jik1 傻:so4 笨:ban6
痴:ci1 瘋:fung1 疯:fung1 狂:kwong4 靜:zing6 静:zing6 鬧:naau6 闹:naau6 快:faai3 慢:maan6 樂:lok6 乐:lok6 欣:jan1
孤:gu1 單:daan1 单:daan1 獨:duk6 独:duk6 寂:zik6 寞:mok6 虛:heoi1 虚:heoi1 世:sai3 界:gaai3 城:sing4 市:si5
街:gaai1 道:dou6 路:lou6 途:tou4 橋:kiu4 桥:kiu4 窗:coeng1 門:mun4 门:mun4 房:fong2 家:gaa1 屋:uk1
燈:dang1 灯:dang1 火:fo2 影:jing2 鏡:geng3 镜:geng3 戲:hei3 戏:hei3 劇:kek6 剧:kek6 詩:si1 词:ci4 詞:ci4 曲:kuk1 韻:wan5
無:mou4 无:mou4 非:fei1 未:mei6 已:ji5 曾:cang4 正:zing3 最:zeoi3 太:taai3 很:han2 極:gik6 极:gik6
還:waan4 还:waan4 又:jau6 只:zi2 僅:gan2 仅:gan2 才:coi4 就:zau6 便:bin6 即:zik1 若:joek6
如:jyu4 似:ci5 同:tung4 和:wo4 跟:gan1 被:bei6 把:baa2 將:zoeng1 将:zoeng1 讓:joeng6 让:joeng6 令:ling6
使:si2 叫:giu3 請:cing2 请:cing2 許:heoi2 许:heoi2 能:nang4 夠:gau3 够:gau3 敢:gam2 肯:hang2 須:seoi1 须:seoi1 該:goi1 该:goi1
當:dong1 当:dong1 初:co1 始:ci2 終:zung1 终:zung1 盡:zeon6 尽:zeon6 頭:tau4 头:tau4 尾:mei5 外:ngoi6
高:gou1 低:dai1 深:sam1 淺:cin2 浅:cin2 長:coeng4 长:coeng4 短:dyun2 大:daai6 小:siu2 新:san1 舊:gau6 旧:gau6
美:mei5 醜:cau2 丑:cau2 善:sin6 惡:ok3 恶:ok3 假:gaa2 實:sat6 实:sat6 強:koeng4 强:koeng4 弱:joek6
難:naan4 难:naan4 易:ji6 重:cung5 輕:hing1 热:jit6 熱:jit6 凍:dung3 冻:dung3 乾:gon1 干:gon1 濕:sap1 湿:sap1 酸:syun1
緣:jyun4 缘:jyun4 命:ming6 運:wan6 运:wan6 堂:tong4 獄:juk6 狱:juk6 神:san4 仙:sin1 魔:mo1 鬼:gwai2
希:hei1 絕:zyut6 绝:zyut6 決:kyut3 决:kyut3 定:ding6 相:soeng1 信:seon3 疑:ji4
承:sing4 諾:nok6 诺:nok6 誓:sai6 言:jin4 背:bui6 叛:bun6 因:jan1 藉:zik6 口:hau2
安:on1 慰:wai3 祝:zuk1 福:fuk1 謝:ze6 谢:ze6 珍:zan1 惜:sik1 捨:se2 舍:se2
男:naam4 女:neoi5 老:lou5 朋:pang4 友:jau5 侶:leoi5 侣:leoi5 夫:fu1 妻:cai1
爸:baa1 媽:maa1 妈:maa1 母:mou5 父:fu6 兄:hing1 弟:dai6 姊:zi2 妹:mui6 孩:haai4 子:zi2
身:san1 體:tai2 体:tai2 臉:lim5 脸:lim5 眉:mei4 唇:seon4 髮:faat3 发:faat3 胸:hung1 肩:gin1 腳:goek3 脚:goek3
血:hyut3 汗:hon6 氣:hei3 气:hei3 息:sik1 音:jam1 節:zit3 节:zit3 拍:paak3 旋:syun4 律:leot6
全:cyun4 部:bou6 半:bun3 些:se1 每:mui5 各:gok3 他:taa1 她:taa1 它:taa1
您:nei5 咱:zaa1 何:ho4 哪:naa5 幾:gei2 几:gei2 怎:zam2 為:wai6 为:wai6 甚:sam6 麼:mo1 么:mo1
阿:aa3 啊:aa3 呀:aa3 哦:o4 唉:aai1 喂:wai3 嗯:ng6 呢:ne1 吧:baa6 嗎:maa3 吗:maa3 嘛:maa3
簡:gaan2 简:gaan2 複:fuk1 复:fuk1 雜:zaap6 杂:zaap6 清:cing1 楚:co2 明:ming4 白:baak6 糊:wu4 塗:tou4 涂:tou4
緊:gan2 紧:gan2 張:zoeng1 张:zoeng1 鬆:sung1 松:sung1 努:nou5 力:lik6 堅:gin1 坚:gin1 持:ci4
漂:piu3 蹤:zung1 踪:zung1 剎:saat3 刹:saat3 恍:fong2 惚:fat1 所:so2 在:zoi6 仍:jing4
遍:pin3 共:gung6 淡:daam6 己:gei2 亦:jik6 總:zung2 总:zung2 算:syun3 曾:cang4 經:ging1 经:ging1
誰:seoi4 猜:caai1 測:cak1 测:cak1 透:tau3 穿:cyun1 破:po3 碎:seoi3 裂:lit6
擁:jung2 擠:zai1 挤:zai1 碰:pung3 撞:zong6 跌:dit3 落:lok6 起:hei2 身:san1 轉:zyun2 转:zyun2
眼:ngaan5 眸:mau4 眉:mei4 梢:saau1 嘴:zeoi2 角:gok3 指:zi2 尖:zim1 掌:zoeng2 心:sam1
呼:fu1 吸:kap1 跳:tiu3 動:dung6 顫:zin3 颤:zin3 抖:dau2 搖:jiu4 摇:jiu4 擺:baai2 摆:baai2
漂:piu1 泊:bok6 浮:fau4 沉:cam4 浸:zam3 沒:mut6 湧:jung2 涌:jung2 浪:long6 潮:ciu4
晚:maan5 宵:siu1 晨:san4 曦:hei1 曙:cyu5 暮:mou6 黃:wong4 昏:fan1 午:ng5 夜:je6
陪:pui4 伴:bun6 守:sau2 護:wu6 护:wu6 照:ziu3 顧:gu3 顾:gu3 依:ji1 靠:kaau3 賴:laai6 赖:laai6
捨:se2 得:dak1 放:fong3 下:haa6 忘:mong4 懷:waai4 釋:sik1 释:sik1 懷:waai4 怨:jyun3 恨:han6
驕:giu1 骄:giu1 傲:ngou6 卑:bei1 微:mei4 勇:jung5 敢:gam2 膽:daam2 胆:daam2 怯:hip3
平:ping4 凡:faan4 偉:wai5 伟:wai5 奇:kei4 蹟:zik1 迹:zik1 奇:kei4 妙:miu6
"""

JYUTPING_DICT = dict(
    item.split(":", 1)
    for item in _JYUTPING_PAIRS.split()
    if ":" in item
)

# Common Malay words & morphological clues for code-switched EN/MS disambiguation
MALAY_COMMON_WORDS = {
    "aku", "kau", "kamu", "dia", "kita", "kami", "mereka", "ini", "itu",
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "tanpa",
    "cinta", "sayang", "rindu", "hati", "jiwa", "kasih", "lagu", "malam",
    "pagi", "siang", "senyum", "tangis", "mimpi", "selamanya", "setia",
    "bahagia", "luka", "janji", "bintang", "bulan", "hujan", "angin",
    "tiada", "tidak", "tak", "bukan", "jangan", "sudah", "belum", "akan",
    "selalu", "pernah", "hanya", "juga", "saja", "sahaja", "lagi", "masih",
    "ku", "mu", "nya", "terima", "kasihku", "hatiku", "cintaku", "bersama",
    "menanti", "merindu", "berjalan", "terbang", "jatuh", "hidup", "mati",
}

MALAY_PREFIXES = ("ber", "men", "mem", "meng", "meny", "ter", "per", "ke")
MALAY_SUFFIXES = ("kan", "lah", "kah", "nya", "ku", "mu")


@dataclass
class G2PToken:
    text: str            # Exact original slice (with trailing whitespace/punct preserved)
    clean_text: str      # Stripped text for pronunciation & syllable estimation
    lang: str            # zh | yue | ms | en
    ruby: Optional[str]  # Pinyin / Jyutping / phonetic hint for display
    syllables: int
    phoneme_weight: float
    align_text: str = "" # Unaccented ASCII romanization matching MMS-FA / SOFA vocab.json


def normalize_roman_for_ctc(raw: Optional[str], lang: str = "zh") -> str:
    """
    Converts tonal pinyin / jyutping / Latin words into lowercase ASCII characters
    present in the 31-class Wav2Vec2 CTC `vocab.json` (`a`..`z` and `'`).
    """
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if lang == "zh":
        # Replace pypinyin's ASCII representation of ü ('v' in e.g. 'lv'/'nv') with 'u'
        # to match uroman / MMS-FA phonetic letter distribution
        s = s.replace("ü", "u").replace("ǖ", "u").replace("ǘ", "u").replace("ǚ", "u").replace("ǜ", "u")
        s = re.sub(r"([lnjqxy])v", r"\1u", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("’", "'")
    return "".join(ch for ch in s if ("a" <= ch <= "z") or ch == "'")


def is_han_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
    )


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        is_han_char(ch)
        or 0x3040 <= cp <= 0x309F  # Hiragana
        or 0x30A0 <= cp <= 0x30FF  # Katakana
        or 0xAC00 <= cp <= 0xD7AF  # Hangul syllables
    )


def detect_cjk_dialect(line_text: str, language_hint: Optional[str] = None) -> str:
    if language_hint in ("zh", "yue"):
        return language_hint
    if any(ch in CANTONESE_MARKERS for ch in line_text):
        return "yue"
    return "zh"


def detect_latin_language(word: str, line_words: List[str], language_hint: Optional[str] = None) -> str:
    if language_hint in ("ms", "en"):
        return language_hint
    low = word.lower()
    if low in MALAY_COMMON_WORDS:
        return "ms"
    # Check surrounding words in the line for Malay context
    malay_hits = sum(1 for w in line_words if w.lower() in MALAY_COMMON_WORDS)
    if malay_hits >= 1:
        return "ms"
    if len(low) >= 5 and (low.endswith(MALAY_SUFFIXES) or low.startswith(MALAY_PREFIXES)):
        if low not in {"letter", "better", "member", "market", "person", "before", "behind"}:
            return "ms"
    return "en"


def estimate_latin_syllables(word: str, lang: str) -> int:
    clean = re.sub(r"[^a-zA-Z]", "", word.lower())
    if not clean:
        return 1
    if lang == "ms":
        # Malay orthography maps vowel groups 1-to-1 to syllables cleanly
        groups = re.findall(r"[aeiou]+", clean)
        return max(1, len(groups))
    # English heuristic syllable count
    clean_no_silent_e = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", clean)
    clean_no_silent_e = re.sub(r"^y", "", clean_no_silent_e)
    groups = re.findall(r"[aeiouy]{1,2}", clean_no_silent_e)
    return max(1, len(groups))


def char_to_ruby(ch: str, lang: str) -> Optional[str]:
    if not is_han_char(ch):
        return None
    if lang == "yue":
        if ch in JYUTPING_DICT:
            return JYUTPING_DICT[ch]
        # Clean fallback using pypinyin initial/tone structure if rare char is absent from dict
        py = pinyin(ch, style=Style.TONE3, errors="default")[0][0]
        return py
    py = pinyin(ch, style=Style.TONE, errors="default")[0][0]
    return py


# Regex splits a line into:
# 1) single CJK char + optional trailing non-word punct/space before next CJK/word
# 2) Latin word (incl. apostrophe/hyphen) + trailing spaces/punct
# 3) standalone punctuation/whitespace fallback
_CJK_CLS = r"\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
TOKEN_PATTERN = re.compile(
    rf"[{_CJK_CLS}][^{_CJK_CLS}A-Za-z0-9]*"
    rf"|[A-Za-z0-9][A-Za-z0-9'’-]*[^A-Za-z0-9{_CJK_CLS}]*"
    rf"|[^{_CJK_CLS}A-Za-z0-9]+"
)


def tokenize_and_g2p(line_text: str, language_hint: Optional[str] = None) -> List[G2PToken]:
    """
    Tokenizes a lyric line into per-character (CJK) and per-word (EN/MS) tokens while
    guaranteeing `''.join(t.text for t in tokens) == line_text` (100% lossless text preservation).
    """
    if not line_text:
        return []

    raw_chunks = TOKEN_PATTERN.findall(line_text)
    if not raw_chunks:
        raw_chunks = [line_text]

    # Attach leading non-alnum/non-CJK chunk onto the first real token if possible
    merged_chunks: List[str] = []
    pending_prefix = ""
    for ch in raw_chunks:
        has_core = any(is_cjk_char(c) or c.isalnum() for c in ch)
        if not has_core:
            if merged_chunks:
                merged_chunks[-1] += ch
            else:
                pending_prefix += ch
        else:
            merged_chunks.append(pending_prefix + ch)
            pending_prefix = ""
    if pending_prefix:
        merged_chunks.append(pending_prefix)

    cjk_lang = detect_cjk_dialect(line_text, language_hint)
    latin_words = [
        re.sub(r"[^A-Za-z]", "", c) for c in merged_chunks if re.search(r"[A-Za-z]", c)
    ]

    out: List[G2PToken] = []
    for chunk in merged_chunks:
        cjk_chars = [c for c in chunk if is_cjk_char(c)]
        if cjk_chars:
            lead_char = cjk_chars[0]
            ruby = char_to_ruby(lead_char, cjk_lang)
            raw_roman = (
                pinyin(lead_char, style=Style.NORMAL, errors="default")[0][0]
                if cjk_lang == "zh"
                else ruby
            )
            align_text = normalize_roman_for_ctc(raw_roman, cjk_lang)
            has_punct_pause = any(p in chunk for p in (",", "，", "。", ".", "!", "！", "?", "？"))
            weight = 1.18 if has_punct_pause else 1.0
            out.append(
                G2PToken(
                    text=chunk,
                    clean_text=lead_char,
                    lang=cjk_lang,
                    ruby=ruby,
                    syllables=1,
                    phoneme_weight=weight,
                    align_text=align_text,
                )
            )
        else:
            word_clean = re.sub(r"[^A-Za-z0-9'’-]", "", chunk)
            if word_clean:
                lang = detect_latin_language(word_clean, latin_words, language_hint)
                syllables = estimate_latin_syllables(word_clean, lang)
                has_punct_pause = any(p in chunk for p in (",", ".", "!", "?"))
                weight = float(syllables) * (1.15 if has_punct_pause else 1.0)
                out.append(
                    G2PToken(
                        text=chunk,
                        clean_text=word_clean,
                        lang=lang,
                        ruby=None,
                        syllables=syllables,
                        phoneme_weight=weight,
                        align_text=normalize_roman_for_ctc(word_clean, lang),
                    )
                )
            else:
                out.append(
                    G2PToken(
                        text=chunk,
                        clean_text=chunk.strip(),
                        lang=cjk_lang,
                        ruby=None,
                        syllables=1,
                        phoneme_weight=0.5,
                    )
                )

    return out


def tokens_to_plain_text(tokens: Sequence) -> str:
    """Reconstructs clean natural plain text from karaoke tokens without `/` delimiters."""
    out: List[str] = []
    for tok in tokens or ():
        if isinstance(tok, str):
            raw = tok
        elif isinstance(tok, dict):
            raw = str(tok.get("text") or "")
        else:
            raw = str(getattr(tok, "text", "") or "")
        clean = raw.replace("/", "")
        if not clean:
            continue
        if not out:
            out.append(clean.lstrip())
            continue
        prev = out[-1]
        if prev[-1:].isspace() or clean[:1].isspace():
            if prev[-1:].isspace() and clean[:1].isspace():
                out.append(clean.lstrip())
            else:
                out.append(clean)
        elif prev[-1:].isalnum() and prev[-1:].isascii() and clean[:1].isalnum() and clean[:1].isascii():
            out.append(" " + clean)
        else:
            out.append(clean)
    return "".join(out).strip()


def auto_tokenize_lyrics(plain_text: str, language_hint: Optional[str] = None) -> List[G2PToken]:
    """Automatically tokenizes plain lyric text into CJK characters and Latin/numeric words."""
    cleaned = str(plain_text or "").strip()
    if not cleaned:
        return []
    if "/" in cleaned:
        toks_out: List[G2PToken] = []
        for seg_raw in cleaned.split("/"):
            seg = seg_raw.strip()
            if not seg:
                continue
            sub = tokenize_and_g2p(seg, language_hint=language_hint)
            if sub:
                clean_txt = "".join(t.clean_text for t in sub) or seg
                ruby_parts = [t.ruby for t in sub if t.ruby]
                toks_out.append(
                    G2PToken(
                        text=seg,
                        clean_text=clean_txt,
                        lang=sub[0].lang,
                        ruby=" ".join(ruby_parts) if ruby_parts else None,
                        syllables=sum(int(t.syllables) for t in sub),
                        phoneme_weight=sum(float(t.phoneme_weight) for t in sub),
                    )
                )
            else:
                toks_out.append(
                    G2PToken(
                        text=seg,
                        clean_text=seg,
                        lang=language_hint or "zh",
                        ruby=None,
                        syllables=1,
                        phoneme_weight=1.0,
                    )
                )
        if toks_out:
            return toks_out
    return tokenize_and_g2p(cleaned, language_hint=language_hint)
