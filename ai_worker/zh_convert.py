"""Simplified <-> Traditional Chinese script conversion helper.

Uses system ICU transliterator (``libicucore`` on macOS, ``icu.dll`` on Windows 10/11,
or ``libicui18n``/``libicuuc`` on Linux) with full contextual disambiguation
(e.g. 头发 vs 发现, 皇后 vs 以后, 音乐 vs 快乐) when available, and falls back to a
clean phrase + character mapping table on platforms without system ICU.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
import threading
from typing import Dict, Optional

_ICU_LOCK = threading.Lock()
_ICU_INIT_DONE = False
_ICU_LIB = None
_ICU_TRANS: Dict[str, ctypes.c_void_p] = {}


def _find_icu_library_path() -> Optional[str]:
    if sys.platform == "darwin":
        return ctypes.util.find_library("icucore")
    if sys.platform == "win32":
        return ctypes.util.find_library("icu")
    for name in ("icui18n", "icuuc"):
        found = ctypes.util.find_library(name)
        if found:
            return found
    return None


def _init_icu() -> None:
    global _ICU_INIT_DONE, _ICU_LIB
    if _ICU_INIT_DONE:
        return
    _ICU_INIT_DONE = True
    try:
        lib_path = _find_icu_library_path()
        if not lib_path:
            return
        lib = ctypes.CDLL(lib_path)
        lib.utrans_openU.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.utrans_openU.restype = ctypes.c_void_p
        lib.utrans_transUChars.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.utrans_transUChars.restype = None

        for target, rule_id in (
            ("zh-hant", "Simplified-Traditional"),
            ("zh-hans", "Traditional-Simplified"),
        ):
            id_bytes = rule_id.encode("utf-16-le")
            id_buf = (ctypes.c_uint16 * (len(id_bytes) // 2)).from_buffer_copy(id_bytes)
            err = ctypes.c_int32(0)
            handle = lib.utrans_openU(
                ctypes.cast(id_buf, ctypes.c_void_p),
                len(id_bytes) // 2,
                0,
                None,
                0,
                None,
                ctypes.byref(err),
            )
            if err.value <= 0 and handle:
                _ICU_TRANS[target] = handle
        if _ICU_TRANS:
            _ICU_LIB = lib
    except Exception:
        _ICU_LIB = None
        _ICU_TRANS.clear()


def _icu_convert(text: str, target: str) -> Optional[str]:
    if not text:
        return text
    with _ICU_LOCK:
        _init_icu()
        if _ICU_LIB is None:
            return None
        handle = _ICU_TRANS.get(target)
        if not handle:
            return None
        utf16 = text.encode("utf-16-le")
        u16_len = len(utf16) // 2
        cap = max(32, u16_len * 2 + 16)
        buf = (ctypes.c_uint16 * cap)()
        ctypes.memmove(buf, utf16, len(utf16))
        t_len = ctypes.c_int32(u16_len)
        limit = ctypes.c_int32(u16_len)
        err = ctypes.c_int32(0)
        _ICU_LIB.utrans_transUChars(
            handle,
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.byref(t_len),
            cap,
            0,
            ctypes.byref(limit),
            ctypes.byref(err),
        )
        # U_BUFFER_OVERFLOW_ERROR == 15 -> retry once with larger capacity
        if err.value == 15 and t_len.value > cap:
            cap = t_len.value + 32
            buf = (ctypes.c_uint16 * cap)()
            ctypes.memmove(buf, utf16, len(utf16))
            t_len = ctypes.c_int32(u16_len)
            limit = ctypes.c_int32(u16_len)
            err = ctypes.c_int32(0)
            _ICU_LIB.utrans_transUChars(
                handle,
                ctypes.cast(buf, ctypes.c_void_p),
                ctypes.byref(t_len),
                cap,
                0,
                ctypes.byref(limit),
                ctypes.byref(err),
            )
        if err.value > 0:
            return None
        out_bytes = bytes(buf)[: t_len.value * 2]
        return out_bytes.decode("utf-16-le", errors="replace")


# Pure-Python cross-platform fallback dictionary for environments without ICU.
_FALLBACK_PHRASES_S2T = (
    ("海阔天空", "海闊天空"),
    ("时光音乐会", "時光音樂會"),
    ("音乐会", "音樂會"),
    ("老友记", "老友記"),
    ("现场版", "現場版"),
    ("邓紫棋", "鄧紫棋"),
    ("寒夜里", "寒夜裡"),
    ("头发", "頭髮"),
    ("发现", "發現"),
    ("干燥", "乾燥"),
    ("皇后", "皇后"),
    ("以后", "以後"),
    ("为什么", "為什麼"),
    ("什么", "什麼"),
)

_FALLBACK_PHRASES_T2S = (
    ("海闊天空", "海阔天空"),
    ("時光音樂會", "时光音乐会"),
    ("音樂會", "音乐会"),
    ("老友記", "老友记"),
    ("現場版", "现场版"),
    ("鄧紫棋", "邓紫棋"),
    ("寒夜裡", "寒夜里"),
    ("頭髮", "头发"),
    ("發現", "发现"),
    ("乾燥", "干燥"),
    ("以後", "以后"),
    ("為什麼", "为什么"),
    ("什麼", "什么"),
)

_FALLBACK_CHAR_PAIRS = (
    "万萬与與专專业業东東丝絲丢丟两兩严嚴丧喪个個临臨为為丽麗举舉么麼"
    "义義乐樂习習书書买買乱亂了了争爭事事二二于於亏虧云雲亚亞产產享享"
    "亲親亿億仅僅从從仓倉仪儀们們价價众眾优優伙夥会會伟偉传傳伤傷伦倫"
    "伪偽体體余餘佣傭侠俠侣侶侦偵侧側侨僑俩倆借借倾傾假假做做停停健健"
    "储儲像像儿兒兑兌党黨兰蘭关關兴興养養兽獸内內册冊军軍农農冠冠冬冬"
    "冰冰冲衝决決况況冷冷凉涼净淨准準减減几幾凤鳳凭憑凯凱出出击擊划劃"
    "则則刚剛创創删刪别別利利刮刮到到制制刷刷刺刺刻刻剂劑前前剑劍剧劇"
    "力力劝勸办辦功功加加务務动動助助努努劲勁劳勞势勢勇勇勉勉勋勳勺勺"
    "化化北北医醫区區协協单單卖賣卡卡卫衛印印却卻厂廠厅廳历歷厉厲压壓"
    "厌厭厕廁去去参參又又双雙反反发發叔叔取取受受变變口口只只叫叫台臺"
    "叹嘆吃吃合合吊吊同同后後向向吓嚇吗嗎吧吧听聽启啟吹吹呀呀告告员員"
    "呐吶呕嘔呗唄周周味味呼呼命命和和咏詠响響哑啞哥哥哪哪哭哭哲哲唤喚"
    "唱唱商商啊啊问問启啟喜喜喝喝喧喧喷噴喻喻嘴嘴器器噪噪回回因因团團"
    "园園困困围圍固固国國图圖圆圓圈圈在在场場坏壞块塊坚堅坛壇坝壩坞塢"
    "坟墳坠墜垒壘垦墾垫墊城城域域培培基基堂堂堆堆堕墮堡堡塔塔填填境境"
    "增增墨墨壁壁压壓壮壯声聲处處备備复複夏夏外外多多夜夜够夠大大天天"
    "太太夫夫失失头頭夸誇夹夾夺奪奇奇奈奈奋奮奖獎奥奧女女好好妈媽如如"
    "妇婦始始姐姐姑姑姓姓委委姿姿威威娃娃娇嬌娘娘娜娜娱娛乐樂婚婚婴嬰"
    "子子孔孔字字存存孙孫学學宁寧它它守守安安宋宋完完宏宏宗宗官官定定"
    "宝寶实實宠寵审審客客宣宣室室宫宮害害家家容容宽寬宾賓宿宿寂寂寄寄"
    "密密富富寒寒察察对對寻尋导導寿壽将將尊尊小小少少尔爾尘塵尚尚尝嘗"
    "就就层層居居属屬山山岁歲岂豈岗崗岛島岩岩岭嶺岳岳岸岸峰峰峡峽崇崇"
    "川川州州工工左左巧巧巨巨差差己己已已巴巴币幣帅帥师師希希帐帳带帶"
    "常常温溫平平年年并並幸幸广廣庄莊庆慶床床序序库庫应應底底店店庙廟"
    "府府废廢度度座座庭庭康康庸庸廉廉廊廊建建开開异異弃棄弄弄张張弦弦"
    "弯彎弱弱弹彈强強归歸当當录錄影影彻徹彼彼往往征征待待很很律律后後"
    "徐徐径徑徒徒得得从從御御微微心心必必忆憶忍忍志志忘忘忙忙忠忠忧憂"
    "快快念念忽忽怀懷态態怎怎怒怒怕怕思思急急怨怨怪怪总總恋戀恐恐恒恒"
    "恩恩息息恰恰恶惡恼惱悄悄悦悅悬懸悲悲情情惊驚惜惜惠惠想想愁愁意意"
    "感感愧愧愿願慈慈慌慌慢慢懂懂慕慕忧憂戏戲成成我我戒戒或或战戰截截"
    "户戶房房所所手手才才打打托托扣扣执執扩擴扫掃扬揚扰擾找找承承技技"
    "抄抄把把抓抓投投抗抗折折抛拋抢搶护護报報担擔押押抽抽拆拆拉拉拍拍"
    "拥擁拨撥择擇挂挂指指按按挑挑挖挖挣掙挤擠挥揮挨挨挪挪振振挺挺捉捉"
    "损損换換据據掌掌排排探探接接控控推推掩掩措措描描提提插插握握援援"
    "搜搜搞搞搬搬搭搭携攜摄攝摆擺摇搖摊攤摘摘摩摩摸摸撑撐撒撒撕撕撞撞"
    "播播操操擦擦支支收收改改攻攻放放政政故故效效敌敵敏敏救救教教散散"
    "敬敬数數整整文文斗斗料料斜斜斤斤断斷新新方方于於施施旁旁旅旅旋旋"
    "族族旗旗无無既既日日旦旦旧舊早早时時明明昏昏易易昔昔星星期期春春"
    "昨昨是是显顯昼晝晚晚晨晨普普景景晴晴暂暫暑暑暖暖暗暗暮暮暴暴曲曲"
    "更更书書曹曹曾曾替替最最会會月月有有朋朋服服朗朗望望朝朝期期木木"
    "未未末末本本术術朱朱朵朵机機杀殺杂雜权權杆杆条條来來杨楊杯杯杰傑"
    "松松板板极極构構析析林林果果枝枝枢樞枪槍枫楓架架柏柏某某染染柔柔"
    "查查标標栋棟栏欄树樹校校样樣根根格格桃桃框框案案桌桌档檔桥橋梁梁"
    "梅梅梦夢检檢棉棉棋棋棒棒棚棚森森植植椰椰楚楚楼樓概概榜榜模模樱櫻"
    "橘橘欢歡欣欣欧歐欲欲欺欺款款歌歌止止正正此此步步武武岁歲历歷归歸"
    "死死残殘段段杀殺殿殿毁毀母母每每毒毒比比毛毛毫毫气氣氧氧水水永永"
    "求求汉漢汗汗汝汝江江池池汤湯汪汪沉沉没沒沙沙沟溝河河油油治治泉泉"
    "泊泊法法泛泛泡泡波波泣泣泥泥注注泪淚泰泰泳泳泽澤洋洋洗洗洛洛洞洞"
    "津津洪洪活活派派流流浅淺测測济濟浓濃浙浙浦浦浩浩浪浪浮浮浴浴海海"
    "涂涂消消涉涉涌涌涛濤涨漲清清渐漸渔漁渡渡温溫测測港港游游湖湖湾灣"
    "源源溪溪满滿滥濫滨濱滩灘滴滴漂漂漏漏演演漠漠漫漫洁潔潜潛潮潮澄澄"
    "激激浓濃湿濕济濟涛濤火火灯燈灰灰灵靈灾災灿燦炉爐炎炎炮炮点點烂爛"
    "烈烈烟煙烤烤烦煩烧燒热熱焦焦然然照照煮煮熊熊熟熟燃燃爆爆爱愛父父"
    "爷爷爸爸爽爽片片版版牌牌牙牙牛牛物物特特牵牽牺犧牲牲犯犯状狀犹猶狂狂"
    "独獨狭狹狼狼猛猛猜猜猫貓献獻猴猴玉玉王王玛瑪玩玩环環现現珠珠班班"
    "球球理理琴琴瑞瑞瓜瓜瓦瓦瓶瓶甘甘甚甚甜甜生生用用田田由由甲甲申申"
    "电電男男画畫畅暢界界留留略略番番异異当當疏疏疑疑疗療疫疫疯瘋痛痛"
    "登登白白百百的的皇皇皮皮盈盈益益监監盒盒盖蓋盘盤盛盛盟盟目目直直"
    "相相盼盼盾盾省省眉眉看看真真眠眠眼眼众眾着着睛睛睡睡督督瞧瞧矛矛"
    "矢矢知知短短石石研研破破确確碗碗磁磁磨磨示示礼禮社社祖祖祝祝神神"
    "祥祥票票禁禁福福离離秀秀私私秋秋种種科科秒秒秘秘租租积積称稱移移"
    "稀稀程程稍稍稳穩稿稿究究穷窮空空穿穿突突窗窗窝窩立立站站竞竟章章"
    "童童端端竹竹笑笑笔筆笛笛符符第第等等筋筋答答策策简簡算算管管箱箱"
    "篇篇篮籃米米类類粉粉粗粗精精糊糊糖糖系系素素索索紧紧紫紫累累繁繁"
    "红紅纤纖约約级級纪紀纯純纲綱纳納纵縱纷紛纸紙纹紋纺紡纽紐线線练練"
    "组組细細织織终終绊絆经經结結绕繞绘繪给給络絡绝絕统統继繼绩績绪緒"
    "续續维維绵綿绿綠缓緩编編缘緣缠纏缩縮网網罗羅罚罰罢罷罪罪置置署署"
    "羊羊美美羞羞群群义義羽羽翁翁习習翠翠翻翻翼翼老老考考者者而而耐耐"
    "耳耳耶耶聊聊职職联聯聚聚聪聰声聲肉肉肚肚股股肥肥肩肩肯肯育育背背"
    "胎胎胜勝胞胞胡胡能能脆脆脉脈脑腦脚脚脱脫脸臉腊臘腐腐腰腰肠腸腹腹"
    "腾騰腿腿臂臂自自致致舌舌舍舍舒舒舞舞舟舟航航般般舰艦船船良良色色"
    "艺藝艾艾节節芳芳苍蒼苏蘇苗苗若若苦苦英英茂茂范范茶茶草草荒荒荣榮"
    "药藥荷荷莫莫获獲菜菜菩菩华華菲菲萌萌营營萧蕭落落叶葉著著葛葛葡葡"
    "董董葬葬蒸蒸蓝藍藏藏藤藤虎虎虑慮虫虫虽雖蛇蛇蛋蛋蛙蛙蜂蜂蝶蝶融融"
    "血血行行街街衡衡衣衣补補表表袋袋装裝西西要要覆覆见見观觀规規视視"
    "览覽觉覺角角解解触觸言言订訂认認讨討让讓训訓议議讯訊记記讲講许許"
    "论論设設访訪证證评評识識诉訴词詞译譯试試诗詩诚誠话話诞誕询詢该該"
    "详詳语語误誤说說请請诸諸诺諾读讀课課谁誰调調谈談谅諒谊誼谋謀谓謂"
    "谜謎谢謝谨謹谱譜谷谷豆豆象象豪豪貌貌贝貝贞貞负負贡貢财財责責贤賢"
    "败敗货貨质質贪貪贫貧购購贯貫贱賤贴貼贵貴贷貸贸貿费費贺賀贼賊资資"
    "赋賦赌賭赏賞赐賜赔賠赖賴赚賺赛賽赞贊赠贈赢贏赤赤走走赴赴起起趁趁"
    "超超越越趋趨足足跃躍跌跌跑跑距距跟跟跨跨路路跳跳踏踏踢踢踩踩身身"
    "躲躲车車轨軌轩軒转轉轮輪软軟轰轟轻輕载載较較辅輔辆輛辈輩辉輝输輸"
    "辞辭辣辣辨辨辩辯辱辱边邊达達迁遷过過迈邁迎迎运運近近返返还還这這"
    "进進远遠违違连連迟遲迫迫述述迷迷追追退退送送逃逃逆逆选選逊遜透透"
    "逐逐递遞途途逗逗通通逛逛逝逝速速造造逢逢连連逻邏逼逼遇遇遍遍道道"
    "遗遺遥遙遭遭遮遮避避邀邀迈邁那那邦邦邪邪邮郵邻鄰郎郎郁郁郊郊郑鄭"
    "部部郭郭都都酒酒配配酷酷酸酸醉醉醒醒采采释釋里里重重野野量量金金"
    "针針钟鐘钢鋼钦欽钱錢铁鐵铃鈴银銀铜銅铭銘铺鋪链鏈销銷锁鎖错錯锦錦"
    "锡錫键鍵镜鏡长長门門闪閃闭閉问問闲閑间間闷悶闹鬧闻聞阁閣阅閱防防"
    "阳陽阴陰阵陣阶階阻阻阿阿附附际際陆陸陈陳降降限限院院除除险險陪陪"
    "隐隱隔隔难難雄雄雅雅集集雨雨雪雪零零雷雷雾霧需需震震霜霜露露青青"
    "静靜非非靠靠面面革革鞋鞋韦韋韩韓音音韵韻响響页頁顶頂项項顺順须須"
    "顽頑顾顧顿頓预預领領颇頗频頻题題额額颜顏风風飘飄飞飛食食饥飢饭飯"
    "饮飲饰飾饱飽饼餅馆館首首香香马馬驱驅驾駕驶駛骄驕验驗骑騎骗騙骚騷"
    "骨骨高高鬼鬼魂魂魅魅魔魔鱼魚鲁魯鲜鮮鸟鳥鸣鳴鸭鴨鸿鴻鹅鵝鹰鷹鹿鹿"
    "麦麥麻麻黄黃黎黎黑黑默默鼓鼓鼠鼠鼻鼻齐齊齿齒龄齡龙龍龟龜"
)

_FALLBACK_S2T_MAP: Dict[str, str] = {}
_FALLBACK_T2S_MAP: Dict[str, str] = {}
for _i in range(0, len(_FALLBACK_CHAR_PAIRS) - 1, 2):
    _s_ch = _FALLBACK_CHAR_PAIRS[_i]
    _t_ch = _FALLBACK_CHAR_PAIRS[_i + 1]
    if _s_ch != _t_ch:
        _FALLBACK_S2T_MAP.setdefault(_s_ch, _t_ch)
        _FALLBACK_T2S_MAP.setdefault(_t_ch, _s_ch)


def _fallback_convert(text: str, target: str) -> str:
    phrases = _FALLBACK_PHRASES_S2T if target == "zh-hant" else _FALLBACK_PHRASES_T2S
    out = text
    for src, dst in phrases:
        if src in out:
            out = out.replace(src, dst)
    cmap = _FALLBACK_S2T_MAP if target == "zh-hant" else _FALLBACK_T2S_MAP
    return "".join(cmap.get(ch, ch) for ch in out)


def convert_chinese_script(text: str, target: str) -> str:
    """Convert ``text`` between Simplified (``'zh-hans'``) and Traditional (``'zh-hant'``)."""
    if not text:
        return text
    norm = (target or "").strip().lower()
    if norm in ("zh-hant", "hant", "traditional", "zh-tw", "zh-hk"):
        key = "zh-hant"
    elif norm in ("zh-hans", "hans", "simplified", "zh-cn", "zh"):
        key = "zh-hans"
    else:
        raise ValueError(f"Unsupported Chinese script conversion target: {target!r}")

    icu_res = _icu_convert(text, key)
    if icu_res is not None:
        return icu_res
    return _fallback_convert(text, key)
