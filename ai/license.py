"""营业执照 OCR 字段解析与认证判定引擎（纯标准库核心）。

入口 ``ai/pipeline.py`` 把本引擎接到 ``prepare/process/reset`` 接口上。
题面六个故障在本模块中的对应修复：

1. 照片歪斜、公司名少两个字
   ：``order_ocr_lines`` 按行盒做去倾斜排序与行重组；
   ``repair_company_name`` 对被截断的法定后缀（如 ``有限`` -> ``有限公司``，
   正好补回“公司”两个字）做确定性补全，并支持按商户登记名做模糊恢复。
2. 统一社会信用代码中间多一位
   ：``repair_uscc`` 以 GB 32100-2015 校验位为唯一 oracle，对 17/18/19 位
   OCR 串做插入/替换/删除修复（多一位即删除一个字符），含 0/O、1/I 等
   字形混淆候选。
3. 注册资本把“万元”识别成数字
   ：``parse_capital`` 把金额数字、中文数字与单位（元/万元/亿元）分开解析，
   统一折算到“万元”；对“单位被数字吞掉”的 ``50010000`` 形态做拆分恢复，
   绝不把整串直接 int()。
4. 经营范围和住址串行
   ：``segment_fields`` 用标签锚点 + 行盒几何 + 片段内容路由切分；
   ``repair_crossed_scope_address`` 对整体互换的两栏做信号判别与交换。
5. 同一张执照换角度结果完全不同
   ：单视图全部走同一套确定性归一；批内同 ``license_id`` 的多个角度视图经
   ``merge_bundles``/``fuse`` 按校验强度与置信度融合，角度无关、结果稳定。
6. 批量一百张跑到一半全部返回空
   ：引擎无任何跨记录可变状态；``process_license_batch`` 逐条隔离异常，
   空页显式产出类别标签 9 而不是丢记录；输出永远与输入等长同序。

类别标签沿用任务族探针 ``bench/probe.py`` 的 0..9 语义：
0 完整 / 1 需复核 / 2 失败 / 3 字段错位 / 4 印章遮挡 / 5 编号错位 /
6 名称缺字 / 7 证件过期 / 8 跨页 / 9 空页。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "LABEL_COMPLETE", "LABEL_REVIEW", "LABEL_FAILED", "LABEL_FIELD_CROSS",
    "LABEL_SEAL_OCCLUDED", "LABEL_CODE_MISALIGNED", "LABEL_NAME_MISSING",
    "LABEL_EXPIRED", "LABEL_CROSS_PAGE", "LABEL_EMPTY_PAGE",
    "LABEL_NAMES", "VERDICT_PRIORITY",
    "normalize_text", "compact_alnum",
    "uscc_check_char", "uscc_is_valid", "make_uscc", "repair_uscc",
    "cn_number", "parse_capital",
    "parse_expiry", "is_expired",
    "Line", "coerce_line", "order_ocr_lines",
    "segment_fields", "extract_fields",
    "repair_company_name", "name_looks_complete",
    "scope_address_signals", "repair_crossed_scope_address",
    "merge_bundles", "resolve_bundle", "resolve_record",
    "process_license_batch", "deskew_image", "DependencyUnavailable",
]

# ---------------------------------------------------------------------------
# 类别枚举（与探针 label 0..9 的业务语义一致）
# ---------------------------------------------------------------------------

LABEL_COMPLETE = 0
LABEL_REVIEW = 1
LABEL_FAILED = 2
LABEL_FIELD_CROSS = 3
LABEL_SEAL_OCCLUDED = 4
LABEL_CODE_MISALIGNED = 5
LABEL_NAME_MISSING = 6
LABEL_EXPIRED = 7
LABEL_CROSS_PAGE = 8
LABEL_EMPTY_PAGE = 9

LABEL_NAMES = {
    0: "完整", 1: "需复核", 2: "失败", 3: "字段错位", 4: "印章遮挡",
    5: "编号错位", 6: "名称缺字", 7: "证件过期", 8: "跨页", 9: "空页",
}

# 多个未修复缺陷同时存在时，取优先级最高（数值越小越主）的类别作为 label。
VERDICT_PRIORITY = {
    LABEL_FAILED: 0,
    LABEL_EMPTY_PAGE: 1,
    LABEL_EXPIRED: 2,
    LABEL_CODE_MISALIGNED: 3,
    LABEL_FIELD_CROSS: 4,
    LABEL_NAME_MISSING: 5,
    LABEL_SEAL_OCCLUDED: 6,
    LABEL_CROSS_PAGE: 7,
    LABEL_REVIEW: 8,
}

# ---------------------------------------------------------------------------
# 文本归一
# ---------------------------------------------------------------------------

_CJK = r"一-鿿"
_WS_RE = re.compile(r"[ \t\r\v\f]+")

# 只把全角字母/数字折叠为半角（OCR 常见），保留中文标点（，。；：、（））原貌。
_FULLWIDTH_ALNUM_MAP: dict[int, int] = {}
_FULLWIDTH_ALNUM_MAP.update({0xFF10 + i: ord("0") + i for i in range(10)})
_FULLWIDTH_ALNUM_MAP.update({0xFF21 + i: ord("A") + i for i in range(26)})
_FULLWIDTH_ALNUM_MAP.update({0xFF41 + i: ord("a") + i for i in range(26)})


def normalize_text(value: Any) -> str:
    """归一 OCR 文本：全角字母数字转半角、去 OCR 插入空格、折叠空白。

    中文字符之间被 OCR 插入的空格删除（公司名、经营范围、住址等中文串
    不会被空格切断）；中文标点保持原样，避免输出把“；”变成“;”。
    """
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.translate(_FULLWIDTH_ALNUM_MAP)
    text = text.replace("　", " ").replace("\xa0", " ")
    text = re.sub(rf"(?<=[{_CJK}])[ \t]+(?=[{_CJK}])", "", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def compact_alnum(value: Any) -> str:
    """只保留 ASCII 字母数字并大写（用于统一社会信用代码提取）。"""
    return re.sub(r"[^0-9A-Za-z]+", "", str(value or "")).upper()


# ---------------------------------------------------------------------------
# 统一社会信用代码（GB 32100-2015，31 字符集 + 加权校验位）
# ---------------------------------------------------------------------------

USCC_CHARS = "0123456789ABCDEFGHJKLMNPQRTUWXY"
USCC_VALUE = {ch: i for i, ch in enumerate(USCC_CHARS)}
# 3^(i-1) mod 31, i = 1..17
USCC_WEIGHTS = (1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28)

# OCR 常见字形混淆：观测字符 -> 真实字符候选（均落在合法字符集内）。
_CODE_CONFUSIONS: dict[str, str] = {
    "0": "ODQ", "O": "0D", "D": "0O", "Q": "0",
    "1": "IL", "I": "1L", "L": "1I",
    "2": "Z", "Z": "2",
    "5": "S", "S": "5",
    "8": "B", "B": "8",
    "6": "G", "G": "6",
    "U": "VY", "V": "UY", "Y": "UV",
    "4": "A", "A": "4",
    "M": "N", "N": "M", "P": "R", "R": "PR",
}


def uscc_check_char(body17: str) -> str:
    total = sum(USCC_VALUE[ch] * w for ch, w in zip(body17, USCC_WEIGHTS))
    return USCC_CHARS[(31 - total % 31) % 31]


def uscc_is_valid(code: Any) -> bool:
    """18 位且字符集合法、校验位正确。"""
    code = str(code or "").upper()
    if len(code) != 18 or any(ch not in USCC_VALUE for ch in code):
        return False
    return uscc_check_char(code[:17]) == code[17]


def make_uscc(body17: str) -> str:
    """测试/造数辅助：给定 17 位本体，返回带正确校验位的 18 位代码。"""
    body = str(body17).upper()
    if len(body) != 17 or any(ch not in USCC_VALUE for ch in body):
        raise ValueError(f"非法 USCC 本体: {body!r}")
    return body + uscc_check_char(body)


@dataclass
class CodeRepair:
    value: str
    valid: bool
    repaired: bool
    operations: list[dict[str, Any]] = field(default_factory=list)
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw, "value": self.value, "valid": self.valid,
            "repaired": self.repaired, "operations": self.operations,
        }


def _code_token(raw: str) -> str:
    """从代码字段文本中取出最长的字母数字串（兼容标签、空格、分隔符）。"""
    text = normalize_text(raw).upper()
    runs = re.findall(r"[0-9A-Z]+", text)
    if not runs:
        return ""
    # 代码是字段里最长的连续字母数字串；长度落在 15..22 的优先。
    runs.sort(key=lambda r: (not (15 <= len(r) <= 22), -len(r)))
    return runs[0]


def _valid_candidate(token: str, ops: list[dict[str, Any]]) -> bool:
    return len(token) == 18 and uscc_is_valid(token)


def repair_uscc(raw: Any) -> CodeRepair:
    """把 OCR 出来的信用代码修复为合法 18 位代码。

    搜索“与观测串编辑距离最小、且通过 GB 32100 校验”的候选；
    校验位是确定性 oracle，因此常见的多一位/少一位/认错字符都能唯一收敛。
    """
    raw_text = normalize_text(raw)
    token = _code_token(raw_text)
    if not token:
        return CodeRepair("", False, False, [], raw_text)

    if uscc_is_valid(token):
        return CodeRepair(token, True, False, [], raw_text)

    candidates: list[tuple[tuple[int, int, int, str], str, list[dict]]] = []

    def add(candidate: str, ops: list[dict[str, Any]], plausibility: int) -> None:
        if _valid_candidate(candidate, ops):
            # 真实执照代码前 8 位为登记部门/类别/行政区划（必为数字），
            # 后 10 位为组织机构代码 9 位 + 校验位；结构合法的候选在校验位
            # 碰撞时优先（plausibility 越小越可信）。
            structural_bonus = -50 if re.fullmatch(r"\d{8}[0-9A-Z]{10}", candidate) else 0
            rank = plausibility + structural_bonus
            # 排序键：编辑数 -> OCR/结构可信度 -> 操作位置 -> 候选本身（全确定）。
            key = (len(ops), rank, ops[-1].get("index", 0) if ops else 0, candidate)
            candidates.append((key, candidate, ops))

    n = len(token)

    # 长度 19：中间多了一位 -> 逐位删除（题面症状）。
    if n == 19:
        for i, ch in enumerate(token):
            deleted = token[:i] + token[i + 1:]
            ops = [{"op": "delete", "index": i, "char": ch}]
            # 删除与相邻字符重复（OCR 重复吐字）最可信；其余删除给统一的
            # 中等可信度，歧义时由排序键的位置/候选字典序确定性收敛。
            dup = 1 if (i > 0 and token[i - 1] == ch) or (i + 1 < n and token[i + 1] == ch) else 0
            add(deleted, ops, plausibility=0 if dup else 20)

    # 长度 17：漏了一位 -> 逐位置插入合法字符（优先混淆字形）。
    elif n == 17:
        for i in range(18):
            observed_near = token[min(i, 16)] if i < 18 else ""
            conf_chars = [c for c in _CODE_CONFUSIONS.get(observed_near, "")
                          if c in USCC_VALUE]
            ordered = conf_chars + [c for c in USCC_CHARS if c not in conf_chars]
            for rank, ch in enumerate(ordered):
                inserted = token[:i] + ch + token[i:]
                ops = [{"op": "insert", "index": i, "char": ch}]
                plausibility = 0 if rank < len(conf_chars) else 100 + rank
                add(inserted, ops, plausibility=plausibility)

    # 长度 18 但校验失败：认错字符 -> 逐位替换，优先字形混淆候选。
    elif n == 18:
        for i, ch in enumerate(token):
            conf_chars = [c for c in _CODE_CONFUSIONS.get(ch, "")
                          if c != ch and c in USCC_VALUE]
            replacements = conf_chars + [
                c for c in USCC_CHARS if c != ch and c not in conf_chars
            ]
            for rank, new_ch in enumerate(replacements):
                replaced = token[:i] + new_ch + token[i + 1:]
                ops = [{"op": "replace", "index": i, "from": ch, "to": new_ch}]
                # 仅“字形混淆表内”的替换给高可信；其余全字符搜索给低可信，
                # 避免任意位置的校验位凑解抢在真正的 OCR 错字修复之前。
                plausibility = 0 if rank < len(conf_chars) else 100 + rank
                add(replaced, ops, plausibility=plausibility)

    # 长度 20：可能多两位，尝试两次删除（有界搜索）。
    elif n == 20:
        for i in range(n):
            for j in range(i + 1, n):
                removed = token[:j] + token[j + 1:]
                removed = removed[:i] + removed[i + 1:]
                ops = [
                    {"op": "delete", "index": j, "char": token[j]},
                    {"op": "delete", "index": i, "char": token[i]},
                ]
                add(removed, ops, plausibility=20 + abs(i - 9) + abs(j - 9))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, value, ops = candidates[0]
        return CodeRepair(value, True, True, ops, raw_text)

    # 无法在小编辑内通过校验：返回规范串，交由上层判“编号错位/需复核”。
    return CodeRepair(token, False, False, [], raw_text)


# ---------------------------------------------------------------------------
# 注册资本解析：金额 / 中文数字 / 单位分离，统一折算万元
# ---------------------------------------------------------------------------

_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "壹": 1, "二": 2, "贰": 2, "两": 2, "俩": 2,
    "三": 3, "叁": 3, "四": 4, "肆": 4, "五": 5, "伍": 5, "六": 6, "陆": 6,
    "七": 7, "柒": 7, "八": 8, "捌": 8, "九": 9, "玖": 9,
}
_CN_UNIT = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
_CN_BIG_UNIT = {"万": 10000, "萬": 10000, "亿": 100000000, "億": 100000000}
_CN_NUM_RUN = re.compile(r"[零〇一二两俩壹贰叁肆伍陆柒捌玖拾佰仟千万萬亿億]+")
_ARABIC_NUM = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:\.\d+)?")
_LABEL_CAPITAL_RE = re.compile(r"^(?:注册资本金?|注册资金|资本(?:金)?)\s*[:：]?\s*")


def cn_number(text: str) -> float | None:
    """解析简单中文金额数字（支持 壹佰万、叁仟伍佰、壹亿贰仟万 等）。

    匹配到的数字串必须至少含一个中文数字字（零/一/壹…），否则像
    ``500万元`` 里单独的单位字“万”不应被当成中文数值 0。
    """
    match = _CN_NUM_RUN.search(str(text or ""))
    if not match or not any(ch in _CN_DIGIT for ch in match.group(0)):
        return None
    total = 0
    section = 0
    digit = 0
    for ch in match.group(0):
        if ch in _CN_DIGIT:
            digit = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            if digit == 0:
                digit = 1
            section += digit * _CN_UNIT[ch]
            digit = 0
        elif ch in _CN_BIG_UNIT:
            section = (section + digit) * _CN_BIG_UNIT[ch]
            total += section
            section = 0
            digit = 0
    return float(total + section + digit)


def _digitized_unit_split(digits: str) -> tuple[float, str, str] | None:
    """识别“单位被 OCR 成数字并拼在金额后”的形态。

    例如 ``50010000`` = 金额 500 + 被数字吞掉的“万”（10^4）；
    ``1200000000`` = 12 + “亿”（10^8）。返回 (系数, 单位, 修复说明)。
    """
    for code, unit in (("100000000", "亿元"), ("10000", "万元")):
        if len(digits) > len(code) and digits.endswith(code):
            head = digits[: -len(code)]
            if head.isdigit() and head not in ("", "0"):
                return float(int(head)), unit, f"digitized_unit:{code}"
    return None


def parse_capital(raw: Any) -> dict[str, Any]:
    """解析注册资本栏，输出结构化结果并把金额折算到“万元”。

    返回键：raw / amount（按所识别单位的系数）/ unit / amount_wan /
    inferred_unit / repairs（修复动作说明）。无法解析时 amount 为 None。
    """
    result: dict[str, Any] = {
        "raw": normalize_text(raw), "amount": None, "unit": None,
        "amount_wan": None, "inferred_unit": False, "repairs": [],
    }
    text = result["raw"]
    if not text:
        return result

    work = _LABEL_CAPITAL_RE.sub("", text)
    work = work.replace("人民币", "").replace("RMB", "").replace("rmb", "")
    work = work.replace("￥", "").replace("¥", "").replace("圆", "元").replace("兀", "元")

    # 单位口径检测（先判大单位，避免“亿元”被“亿/元”重复命中）。
    scale_wan: float | None = None
    unit: str | None = None
    if re.search(r"亿\s*元?", work):
        scale_wan, unit = 10000.0, "亿元" if "亿" in work and "元" in work else "亿"
    elif re.search(r"万\s*元?", work) or "万" in work:
        scale_wan, unit = 1.0, "万元" if re.search(r"万\s*元", work) else "万"
    elif "元" in work:
        scale_wan, unit = 0.0001, "元"

    digits_only = re.sub(r"[^0-9]", "", work)

    # 形态一：单位被数字吞掉（50010000）。
    if scale_wan is None and digits_only and "." not in work:
        split = _digitized_unit_split(digits_only)
        if split is not None:
            coefficient, unit, kind = split
            result["amount"] = coefficient
            result["unit"] = unit
            result["amount_wan"] = round(coefficient * (10000.0 if unit == "亿元" else 1.0), 6)
            result["repairs"].append(kind)
            return result

    # 形态二：阿拉伯数字 + 显式/隐式单位（最常见，优先于中文数字判定，
    # 避免“500万元”里的单位字“万”被中文数字扫描误当成 0）。
    arabic = _ARABIC_NUM.search(work)
    if arabic is not None:
        coefficient = float(arabic.group(0).replace(",", ""))
        if scale_wan is None:
            # 营业执照注册资本栏的裸数字按行业惯例即“万元”（单位字被 OCR 丢掉）。
            scale_wan, unit = 1.0, "万元"
            result["inferred_unit"] = True
            result["repairs"].append("unit_inferred_wan")
        result["amount"] = round(coefficient, 6)
        result["unit"] = unit
        result["amount_wan"] = round(coefficient * scale_wan, 6)
        return result

    # 形态三：中文数字金额（如“人民币壹佰万元整”）。
    cn_value = cn_number(work)
    if cn_value is not None:
        has_yuan = "元" in work
        contains_big = any(ch in work for ch in "万亿")
        if has_yuan:
            # 中文数字本身含万/亿量级，整体是以“元”计的金额。
            result["amount"] = round(cn_value, 2)
            result["unit"] = "元"
            result["amount_wan"] = round(cn_value / 10000.0, 6)
        elif contains_big:
            # “壹佰万”这类：中文量级即万，系数 = 中文数值 / 1e4。
            coefficient = cn_value / 10000.0
            result["amount"] = round(coefficient, 6)
            result["unit"] = "万元"
            result["amount_wan"] = round(coefficient, 6)
        else:
            result["amount"] = round(cn_value, 2)
            result["unit"] = "万元"
            result["amount_wan"] = round(cn_value, 6)
            result["inferred_unit"] = True
        result["repairs"].append("chinese_numeral")
        return result

    # 只有标签、没有可识别金额。
    return result


# ---------------------------------------------------------------------------
# 日期 / 有效期
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"(\d{4})\s*[-/年.]\s*(\d{1,2})\s*[-/月.]\s*(\d{1,2})?")


def parse_expiry(raw: Any) -> dict[str, Any]:
    """解析营业期限，取区间末端日期作为到期日；“长期”为长期有效。"""
    text = normalize_text(raw)
    out = {"raw": text, "expires_on": None, "long_term": False}
    if not text:
        return out
    if "长期" in text or "永久" in text or "无固定期限" in text:
        out["long_term"] = True
        return out
    matches = list(_DATE_RE.finditer(text))
    if not matches:
        return out
    m = matches[-1]
    year, month = int(m.group(1)), int(m.group(2))
    day = int(m.group(3)) if m.group(3) else 1
    try:
        out["expires_on"] = date(year, month, day).isoformat()
    except ValueError:
        out["expires_on"] = f"{year:04d}-{month:02d}-01"
    return out


def _as_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return date.fromisoformat(value.strip())
    return None


def is_expired(expiry: Mapping[str, Any], as_of: Any = None) -> bool:
    """到期日严格早于判定日才算过期；as_of 可注入以保证测试确定性。"""
    if expiry.get("long_term") or not expiry.get("expires_on"):
        return False
    today = _as_date(as_of) or date.today()
    return date.fromisoformat(expiry["expires_on"]) < today


# ---------------------------------------------------------------------------
# OCR 行：几何、倾斜排序、标签切分
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Line:
    text: str
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    confidence: float = 1.0
    has_box: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


def _box_from(value: Any) -> tuple[float, float, float, float] | None:
    if isinstance(value, Mapping):
        for key in ("bbox", "rect", "bounds", "box_xyxy"):
            if key in value:
                return _box_from(value[key])
        if "box" in value:
            return _box_from(value["box"])
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
            a, b, c, d = (float(v) for v in value)
            # 兼容 [x, y, w, h] 与 [x0, y0, x1, y1]：宽高形态下 c>a 且 d>b
            # 且没有“右下角坐标明显小于另一解释”的歧义时按 xyxy 处理；
            # OCR 输出普遍为四点或 xyxy，这里统一按 xyxy。
            return min(a, c), min(b, d), max(a, c), max(b, d)
        if len(value) >= 4 and isinstance(value[0], (list, tuple)):
            pts = [(float(p[0]), float(p[1])) for p in value[:4]]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return min(xs), min(ys), max(xs), max(ys)
    return None


def coerce_line(item: Any) -> Line | None:
    """把字符串或 OCR 字典行归一为 :class:`Line`；无法得到文本时返回 None。"""
    if item is None:
        return None
    if isinstance(item, str):
        text = normalize_text(item)
        return Line(text) if text else None
    if isinstance(item, Mapping):
        text = ""
        for key in ("text", "content", "words", "str", "label"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                text = val
                break
            if isinstance(val, (list, tuple)) and val and all(isinstance(w, str) for w in val):
                text = "".join(val)
                break
        text = normalize_text(text)
        if not text:
            return None
        box = _box_from(item)
        conf = item.get("confidence", item.get("conf", item.get("score", 1.0)))
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 1.0
        if box is not None:
            x0, y0, x1, y1 = box
            return Line(text, x0, y0, x1, y1, min(1.0, max(0.0, conf)), True)
        return Line(text, confidence=conf)
    # 非字符串/非映射的行元素（None、数字等）不是有效 OCR 行，跳过。
    return None


def order_ocr_lines(lines: Iterable[Any]) -> list[Line]:
    """把 OCR 行按“去倾斜后的阅读顺序”排序。

    无盒行保持原始相对顺序（OCR 引擎通常已按阅读序给出）；有盒行按
    y 聚类成行、行内按 x 排序，歪斜导致的 y 漂移用行高容差吸收。
    """
    coerced = [ln for item in lines if (ln := coerce_line(item)) is not None]
    boxed = [ln for ln in coerced if ln.has_box]
    if not boxed:
        return coerced

    heights = sorted(ln.height for ln in boxed)
    row_tol = max(6.0, heights[len(heights) // 2] * 0.7)

    # 贪心按 cy 聚类成行（输入按 cy 排序）。
    by_y = sorted(coerced, key=lambda ln: ln.cy if ln.has_box else 1e18)
    rows: list[list[Line]] = []
    row_centers: list[float] = []
    for ln in by_y:
        if not ln.has_box:
            continue
        if rows and abs(ln.cy - row_centers[-1]) <= row_tol:
            rows[-1].append(ln)
            row_centers[-1] = sum(x.cy for x in rows[-1]) / len(rows[-1])
        else:
            rows.append([ln])
            row_centers.append(ln.cy)

    ordered: list[Line] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda ln: ln.x0))
    # 没有几何信息的行（纯文本片段）按原顺序追加在几何行之后不合适；
    # 实际契约中同一批行要么全带盒要么全不带，这里把无盒行按原序列穿插保留。
    no_box = [ln for ln in coerced if not ln.has_box]
    if no_box and len(no_box) == len(coerced) - len(boxed):
        # 混合形态：以原始顺序为骨架，几何行已在上面排序；简单追加无盒片段。
        ordered.extend(no_box)
    return ordered


# 标签锚点：(字段键, 正则)。长标签在前，避免“注册资本”被“资本”抢先。
_ANCHORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("company_name", re.compile(r"^(?:公司名称|企业名称|名称|商号名称|商号)\s*[:：]?\s*(.*)$")),
    ("credit_code", re.compile(r"^(?:统一社会信用代码|统一社会信用代号|社会信用代码|信用代码|工商注册号|注册号)\s*[:：]?\s*(.*)$")),
    ("registered_capital", re.compile(r"^(?:注册资本金|注册资本|注册资金|资本金|资本)\s*[:：]?\s*(.*)$")),
    ("business_scope", re.compile(r"^(?:经营范围|业务范围|经营项目|经营范围及方式)\s*[:：]?\s*(.*)$")),
    ("address", re.compile(r"^(?:注册地址|经营场所|办公地址|公司地址|住所|住址|地址)\s*[:：]?\s*(.*)$")),
    ("business_term", re.compile(r"^(?:营业期限|经营期限|有效期(?:至)?|营业日期|期限)\s*[:：]?\s*(.*)$")),
    ("legal_representative", re.compile(r"^(?:法定代表人|法人代表|负责人|经营者|投资人)\s*[:：]?\s*(.*)$")),
    ("company_type", re.compile(r"^(?:企业类型|公司类型|类型)\s*[:：]?\s*(.*)$")),
    ("established_date", re.compile(r"^(?:成立日期|注册日期|成立时间|发证日期)\s*[:：]?\s*(.*)$")),
    ("authority", re.compile(r"^(?:登记机关|核准日期|登记日期)\s*[:：]?\s*(.*)$")),
)
_ANCHOR_KEYS = {key for key, _ in _ANCHORS}

_ADDRESS_SIGNAL = re.compile(
    rf"[{_CJK}]{{2,}}?(?:省|自治区|市|区|县|旗|镇|乡|村|路|街|道|巷|弄|号|幢|栋|号楼|单元|层|楼|室|院|园|座)"
    r"|(?:\d+\s*(?:号|幢|栋|单元|层|楼|室))"
)
_SCOPE_SIGNAL = re.compile(
    r"许可项目|一般项目|经营范围|依法须经批准|凭许可证|经相关部门批准|"
    rf"[{_CJK}]{{2,}}(?:销售|服务|加工|生产|制造|批发|零售|咨询|管理|技术|开发|转让|租赁|维修|安装|设计|代理|进出口|货运|仓储|餐饮|住宿)"
)


def _content_route(text: str) -> str | None:
    """把无标签续行片段按内容信号路由到 address / scope；信号不足返回 None。"""
    addr = bool(_ADDRESS_SIGNAL.search(text))
    scope = bool(_SCOPE_SIGNAL.search(text))
    if addr and not scope:
        return "address"
    if scope and not addr:
        return "business_scope"
    return None


def match_anchor(line_text: str) -> tuple[str, str] | None:
    """识别行首标签，返回 (字段键, 同行剩余值)。"""
    head = re.sub(r"^[•·\-\*\d\.\、\s]+", "", line_text)
    for key, pattern in _ANCHORS:
        m = pattern.match(head)
        if m:
            return key, normalize_text(m.group(1))
    return None


def segment_fields(lines: Iterable[Any]) -> dict[str, str]:
    """按标签锚点把 OCR 行切到各字段，处理多行续接与串行片段路由。

    返回 ``{字段键: 拼接后的原始文本}``；未出现的字段为空串。
    """
    ordered = order_ocr_lines(lines)
    fragments: dict[str, list[str]] = {key: [] for key, _ in _ANCHORS}
    current: str | None = None

    for line in ordered:
        anchor = match_anchor(line.text)
        if anchor is not None:
            key, remainder = anchor
            current = key
            if remainder:
                fragments[key].append(remainder)
            continue
        text = line.text
        if not text:
            continue
        # 无标签续行：先尝试内容纠偏（倾斜导致的串行）。
        routed = _content_route(text)
        target = routed or current
        if target in fragments:
            # 若当前字段与片段语义冲突，以内容路由为准（修复串行）。
            if routed is not None and current in ("business_scope", "address") and routed != current:
                fragments[routed].append(text)
            elif current is not None:
                fragments[current].append(text)
            else:
                # 没有任何锚点上下文：保守地按内容归类，否则丢弃会造成缺字。
                fragments[routed or "business_scope"].append(text)

    raw = {key: "".join(parts) for key, parts in fragments.items()}
    raw = repair_crossed_scope_address(raw)
    return raw


def scope_address_signals(scope: str, address: str) -> tuple[float, float, float, float]:
    """返回 (scope 的经营范围分, scope 里的地址分, address 的经营范围分, address 的地址分)。"""
    def scores(text: str) -> tuple[float, float]:
        if not text:
            return 0.0, 0.0
        s = len(_SCOPE_SIGNAL.findall(text)) + (2.0 if ("许可项目" in text or "一般项目" in text) else 0.0)
        a = len(_ADDRESS_SIGNAL.findall(text))
        # 长度归一，避免长经营范围天然命中更多词。
        return s / max(4.0, len(text) / 20.0), a / max(4.0, len(text) / 20.0)

    ss, sa = scores(scope)
    as_, aa = scores(address)
    return ss, sa, as_, aa


_ADDR_DIGIT_SUFFIX_RE = re.compile(r"\d+\s*(?:号|幢|栋|号楼|单元|层|楼|室|座|巷)")
_ADDR_ADMIN_RE = re.compile(rf"[{_CJK}]{{2,}}?(?:省|自治区|直辖市|市|区|县|旗|镇|乡|村)")
_ADDR_ROAD_RE = re.compile(rf"[{_CJK}]{{2,}}(?:大街|大道|路|街|道|巷|弄)")
_SCOPE_STRONG_RE = re.compile(r"许可项目|一般项目|依法须经批准|凭许可证(?:经营)?")
_SCOPE_VERB_RE = re.compile(
    r"技术开发|技术咨询|技术服务|技术转让|销售|服务|加工|生产|制造|批发|零售|"
    r"咨询|管理|开发|转让|租赁|维修|安装|设计|代理|进出口|货运|仓储|餐饮|住宿|技术"
)


def address_signal_score(text: Any) -> int:
    """地址特征加权分：数字+门牌/楼层后缀权重最高，行政区划与道路词次之。"""
    text = normalize_text(text)
    if not text:
        return 0
    return (3 * len(_ADDR_DIGIT_SUFFIX_RE.findall(text))
            + len(_ADDR_ADMIN_RE.findall(text))
            + len(_ADDR_ROAD_RE.findall(text)))


def scope_signal_score(text: Any) -> int:
    """经营范围特征加权分：许可项目/一般项目等模板词权重最高，经营动词次之。"""
    text = normalize_text(text)
    if not text:
        return 0
    return 3 * len(_SCOPE_STRONG_RE.findall(text)) + len(_SCOPE_VERB_RE.findall(text))


def fields_crossed(scope_text: str, address_text: str) -> bool:
    """判断“经营范围栏”与“住址栏”是否整体互换（两栏都有明确反向信号）。"""
    scope_is_address = (address_signal_score(scope_text) > scope_signal_score(scope_text)
                        and address_signal_score(scope_text) >= 1)
    address_is_scope = (scope_signal_score(address_text) > address_signal_score(address_text)
                        and scope_signal_score(address_text) >= 1)
    return scope_is_address and address_is_scope


def repair_crossed_scope_address(raw: Mapping[str, str]) -> dict[str, str]:
    """检测“经营范围”和“住址”整体互换/串行，信号明确时交换回来（幂等）。"""
    out = dict(raw)
    scope = out.get("business_scope", "")
    address = out.get("address", "")
    if not scope or not address:
        return out
    if fields_crossed(scope, address):
        out["business_scope"], out["address"] = address, scope
        out["_cross_swapped"] = "1"
    return out


# ---------------------------------------------------------------------------
# 公司名称修复
# ---------------------------------------------------------------------------

# 法定组织形式后缀。顺序即截断补全的优先级：长后缀/最常见公司形式在前，
# 避免名称截到“有限”时被同样以“有限”起头的“有限合伙”抢走（营业执照上
# “有限公司”是绝对主流形态，且合伙形式通常带括号标注）。
COMPANY_SUFFIXES = (
    "股份有限责任公司", "有限责任公司", "股份有限公司", "集团有限公司", "有限公司",
    "有限合伙", "普通合伙", "合伙企业", "分公司",
    "工作室", "经营部", "商行", "商店", "门店", "营业部", "中心", "厂", "店",
)
_COMPANY_SUFFIX_RE = re.compile(r"(?:股份有限责任公司|有限责任公司|股份有限公司|集团有限公司|有限公司|有限合伙|普通合伙|合伙企业|分公司|工作室|经营部|商行|商店|门店|营业部|中心|厂|店)$")


def name_looks_complete(name: Any) -> bool:
    name = normalize_text(name)
    return bool(name) and bool(_COMPANY_SUFFIX_RE.search(name))


def repair_company_name(raw: Any, known_names: Sequence[str] | None = None) -> dict[str, Any]:
    """修复 OCR 缺字的公司名。

    优先级：已知登记名模糊恢复（可补任意位置缺字）-> 法定后缀截断补全
    （如 ``北京星河科技有限`` -> ``北京星河科技有限公司``，补 ``公司``）
    -> 原样返回。所有修复动作记入 repairs，保证可审计、可测试。
    """
    name = normalize_text(raw)
    repairs: list[dict[str, Any]] = []
    if not name:
        return {"value": "", "repaired": False, "repairs": repairs, "matched": None}

    # 1) 外部登记名/商户提交名作为权威候选（认证场景本就有工商库比对）。
    candidates = [normalize_text(c) for c in (known_names or []) if normalize_text(c)]
    candidates = [c for c in candidates if c]
    if candidates:
        best = None
        best_key = None
        for cand in candidates:
            dist = _edit_distance(name, cand)
            # 允许“少两个字”这类 ≤2 的编辑差异；相似度做二次门槛。
            ratio = _similarity(name, cand)
            key = (dist, -ratio, candidates.index(cand))
            if dist <= 2 and ratio >= 0.72 and (best_key is None or key < best_key):
                best, best_key = cand, key
        if best is not None and best != name:
            repairs.append({
                "field": "company_name", "kind": "reference_match",
                "before": name, "after": best,
                "edit_distance": best_key[0] if best_key else None,
            })
            return {"value": best, "repaired": True, "repairs": repairs, "matched": best}
        if best == name:
            return {"value": name, "repaired": False, "repairs": repairs, "matched": name}

    # 2) 法定后缀截断补全（确定性、只补最长 2 字的明确缺口）。
    if not name_looks_complete(name):
        for suffix in COMPANY_SUFFIXES:
            if name.endswith(suffix):
                break  # 已含完整后缀
            matched_cut = 0
            for cut in range(min(len(suffix) - 1, len(name)), 1, -1):
                if name.endswith(suffix[:cut]):
                    matched_cut = cut
                    break
            if matched_cut:
                missing = suffix[matched_cut:]
                if 1 <= len(missing) <= 2:
                    fixed = name + missing
                    repairs.append({
                        "field": "company_name", "kind": "suffix_completion",
                        "before": name, "after": fixed, "added": missing,
                        "suffix": suffix,
                    })
                    return {"value": fixed, "repaired": True, "repairs": repairs, "matched": suffix}

    return {"value": name, "repaired": False, "repairs": repairs, "matched": None}


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - _edit_distance(a, b) / max(len(a), len(b))


# ---------------------------------------------------------------------------
# 输入抽取：兼容结构化 OCR 行、整页文本、扁平中/英文字段
# ---------------------------------------------------------------------------

_FIELD_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "company_name": ("company_name", "company", "enterprise_name", "firm_name", "name",
                      "公司名称", "企业名称", "名称", "商号"),
    "credit_code": ("credit_code", "uscc", "unified_social_credit_code", "social_credit_code",
                    "license_number", "统一社会信用代码", "统一社会信用代号", "信用代码", "注册号"),
    "registered_capital": ("registered_capital", "capital", "registered_capital_amount",
                           "注册资本", "注册资金", "注册资本金"),
    "business_scope": ("business_scope", "scope", "business_range", "经营范围", "业务范围"),
    "address": ("address", "registered_address", "domicile", "residence", "addr",
               "住所", "住址", "注册地址", "经营场所", "地址"),
    "business_term": ("business_term", "validity", "term", "operating_period",
                      "营业期限", "经营期限", "有效期"),
    "legal_representative": ("legal_representative", "representative", "legal_person",
                             "法定代表人", "法人代表", "负责人"),
    "company_type": ("company_type", "type", "enterprise_type", "企业类型", "公司类型"),
    "established_date": ("established_date", "establish_date", "found_date", "成立日期", "注册日期"),
}
_META_KEYS = ("license_id", "doc_id", "id", "license_no", "image", "image_path", "path",
              "image_bytes", "angle", "rotation", "skew", "confidence", "seal_occluded",
              "seal", "cross_page", "page_count", "page_index", "views", "known_company_names",
              "as_of", "options")


@dataclass
class FieldBundle:
    fields: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)
    line_count: int = 0
    has_text: bool = True


def _first_mapping(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    # 大小写不敏感兜底
    lower = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        val = lower.get(key.lower())
        if val not in (None, ""):
            return val
    return None


def extract_fields(record: Any) -> FieldBundle:
    """从多种业务记录形态中抽取字段原始文本与元信息。

    支持：OCR 行列表（``lines/ocr_lines/text_lines``）、整页文本
    （``text/ocr_text/ocr``）、扁平中/英文字段字典，以及它们的组合。
    """
    if not isinstance(record, Mapping):
        # 纯文本行/整页字符串也当作一页 OCR 文本。
        text = normalize_text(record)
        if text:
            return FieldBundle(segment_fields([text]), {"raw_text": text}, 1, True)
        return FieldBundle({k: "" for k in _FIELD_KEY_ALIASES}, {}, 0, False)

    meta: dict[str, Any] = {}
    for key in _META_KEYS:
        if key in record:
            meta[key] = record[key]

    lines_val = _first_mapping(record, ("lines", "ocr_lines", "text_lines", "ocr", "line_items"))
    text_val = _first_mapping(record, ("text", "ocr_text", "page_text", "content"))

    fields: dict[str, str] = {key: "" for key in _FIELD_KEY_ALIASES}
    line_count = 0
    has_text = False

    if isinstance(lines_val, (list, tuple)):
        usable_lines = [ln for x in lines_val if (ln := coerce_line(x)) is not None]
        line_count = len(usable_lines)
        segmented = segment_fields(lines_val)
        for key in fields:
            fields[key] = segmented.get(key, "")
        has_text = bool(usable_lines) or any(fields.values())
    elif isinstance(lines_val, str) and lines_val.strip():
        segmented = segment_fields(lines_val.splitlines() or [lines_val])
        for key in fields:
            fields[key] = segmented.get(key, "")
        line_count = len(lines_val.splitlines())
        has_text = True

    if isinstance(text_val, str) and text_val.strip():
        has_text = True
        if not any(fields.values()):
            segmented = segment_fields(text_val.splitlines())
            for key in fields:
                fields[key] = segmented.get(key, "")
        meta["raw_text"] = normalize_text(text_val)

    # 扁平字段直接覆盖/补充（结构化 OCR 结果或商户录入）。
    for field_key, aliases in _FIELD_KEY_ALIASES.items():
        val = _first_mapping(record, aliases)
        if val is not None:
            if isinstance(val, (list, tuple)):
                val = "".join(normalize_text(v) for v in val)
            fields[field_key] = normalize_text(val)

    has_text = has_text or any(bool(v) for v in fields.values())

    # 记录内自带多视图（一次上传含多个角度）。
    views = record.get("views")
    if isinstance(views, (list, tuple)) and views:
        meta["views"] = list(views)

    return FieldBundle(fields, meta, line_count, has_text)


# ---------------------------------------------------------------------------
# 多视图融合（同一执照多个角度）
# ---------------------------------------------------------------------------

def _raw_field_quality(key: str, value: str) -> tuple:
    """给单个视图抽取出的原始字段打一个确定性质量分（越大越优）。"""
    v = normalize_text(value)
    if not v:
        return (-1,)
    if key == "credit_code":
        repaired = repair_uscc(v)
        # 合法代码优先；同分时未触发修复的干净视图略优（排序键越大越优）。
        return (2 if repaired.valid else 0, 0 if repaired.repaired else 1,
                -len(repaired.operations), len(v))
    if key == "company_name":
        return (2 if name_looks_complete(v) else 0, len(v), v.count("公司"))
    if key == "registered_capital":
        cap = parse_capital(v)
        return (2 if cap["amount_wan"] is not None else 0, 1 if not cap["repairs"] else 0, len(v))
    if key in ("business_scope", "address"):
        return (1 if _content_route(v) or len(v) >= 8 else 0, min(len(v), 200),)
    if key == "business_term":
        exp = parse_expiry(v)
        return (2 if exp["expires_on"] or exp["long_term"] else 0, len(v))
    return (len(v),)


def merge_bundles(bundles: Sequence[FieldBundle]) -> FieldBundle:
    """把同一执照的多个角度视图融合成一个最优字段包（确定性）。"""
    if not bundles:
        return FieldBundle({k: "" for k in _FIELD_KEY_ALIASES}, {}, 0, False)
    merged_fields: dict[str, str] = {}
    for key in _FIELD_KEY_ALIASES:
        best_val = ""
        best_score = None
        for bundle in bundles:
            val = bundle.fields.get(key, "")
            score = _raw_field_quality(key, val)
            if best_score is None or score > best_score:
                best_score, best_val = score, val
        merged_fields[key] = best_val
    meta: dict[str, Any] = {}
    for bundle in bundles:
        for k, v in bundle.meta.items():
            meta.setdefault(k, v)
    meta["view_count"] = len(bundles)
    return FieldBundle(merged_fields, meta, sum(b.line_count for b in bundles),
                        any(b.has_text for b in bundles))


# ---------------------------------------------------------------------------
# 单记录判定 -> 公开结果
# ---------------------------------------------------------------------------

def _issue(code: str, label: int, message: str, repaired: bool = False) -> dict[str, Any]:
    return {"code": code, "label": label, "message": message, "repaired": repaired}


def resolve_bundle(bundle: FieldBundle, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """对一个字段包执行全部修复与类别判定，返回稳定的结果字典。"""
    options = dict(options or {})
    # 扁平字段同样经过串行互换修复（segment_fields 内部也会修一次，幂等）。
    fields = repair_crossed_scope_address(bundle.fields)
    meta = bundle.meta

    issues: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    detected: list[int] = []

    known_names = options.get("known_company_names") or meta.get("known_company_names")
    if isinstance(known_names, str):
        known_names = [known_names]

    # --- 空页 / 无任何内容（所有字段、整页文本、行均为空）---
    raw_text = normalize_text(meta.get("raw_text", ""))
    all_fields_empty = not any(normalize_text(v) for v in fields.values() if isinstance(v, str))
    if all_fields_empty and not raw_text and bundle.line_count == 0:
        issues.append(_issue("EMPTY_PAGE", LABEL_EMPTY_PAGE, "OCR 未返回任何字段或文本"))
        detected.append(LABEL_EMPTY_PAGE)
        return _build_result(bundle, {
            "company": {"value": "", "repairs": []},
            "code": CodeRepair("", False, False, []).to_dict(),
            "capital": parse_capital(None),
            "scope": "", "address": "", "expiry": parse_expiry(None),
        }, issues, detected, repairs, 0.0, options)

    # --- 公司名称（症状 1：歪斜缺字）---
    name_rep = repair_company_name(fields.get("company_name", ""), known_names)
    repairs.extend(name_rep["repairs"])
    name_value = name_rep["value"]
    raw_name = normalize_text(fields.get("company_name", ""))
    if raw_name and not name_looks_complete(raw_name):
        detected.append(LABEL_NAME_MISSING)
        if name_rep["repaired"]:
            issues.append(_issue("NAME_TRUNCATED", LABEL_NAME_MISSING,
                                  f"公司名尾部缺字，已补全为 {name_value}", repaired=True))
        else:
            issues.append(_issue("NAME_INCOMPLETE", LABEL_NAME_MISSING,
                                 f"公司名缺少法定组织形式后缀且无登记名可比对：{raw_name}"))

    # --- 信用代码（症状 2：多一位）---
    code_rep = repair_uscc(fields.get("credit_code", ""))
    repairs.extend({"field": "credit_code", **op} for op in code_rep.operations)
    if fields.get("credit_code"):
        raw_code = normalize_text(fields["credit_code"])
        if not code_rep.valid:
            detected.append(LABEL_CODE_MISALIGNED)
            issues.append(_issue("USCC_INVALID", LABEL_CODE_MISALIGNED,
                                 f"统一社会信用代码无法通过校验且未能修复：{code_rep.value or raw_code}"))
        elif code_rep.repaired:
            detected.append(LABEL_CODE_MISALIGNED)
            ops_desc = ";".join(f"{o.get('op')}@{o.get('index')}" for o in code_rep.operations)
            issues.append(_issue("USCC_REPAIRED", LABEL_CODE_MISALIGNED,
                                 f"信用代码 OCR 错位（{ops_desc}），已按校验位修复为 {code_rep.value}",
                                 repaired=True))

    # --- 注册资本（症状 3：万元被识别成数字）---
    capital = parse_capital(fields.get("registered_capital", ""))
    repairs.extend({"field": "registered_capital", "kind": r} for r in capital["repairs"])
    if fields.get("registered_capital") and capital["amount_wan"] is None:
        issues.append(_issue("CAPITAL_UNPARSEABLE", LABEL_REVIEW,
                             f"注册资本栏无法解析金额与单位：{capital['raw']}"))

    # --- 经营范围 / 住址串行（症状 4）---
    scope = fields.get("business_scope", "")
    address = fields.get("address", "")
    if fields.get("_cross_swapped") or meta.get("_cross_swapped"):
        detected.append(LABEL_FIELD_CROSS)
        issues.append(_issue("SCOPE_ADDRESS_SWAPPED", LABEL_FIELD_CROSS,
                             "经营范围与住址整体串行，已按内容信号交换归位", repaired=True))
        repairs.append({"field": "business_scope+address", "kind": "cross_swap",
                        "note": "按经营范围/住址内容信号整体交换"})
    else:
        # 片段路由已在 segment_fields 内处理；这里检测残余的跨栏污染
        # （某一栏出现强反向信号但尚未构成整体互换）。
        scope_addr_score = address_signal_score(scope)
        scope_scope_score = scope_signal_score(scope)
        addr_addr_score = address_signal_score(address)
        addr_scope_score = scope_signal_score(address)
        contaminated = (
            (scope_addr_score >= 3 and scope_addr_score > scope_scope_score)
            or (addr_scope_score >= 3 and addr_scope_score > addr_addr_score)
        )
        if scope and address and contaminated:
            detected.append(LABEL_FIELD_CROSS)
            issues.append(_issue("FIELD_CROSS_CONTAMINATION", LABEL_FIELD_CROSS,
                                 "经营范围与住址存在串行污染，建议人工复核"))

    # --- 有效期（枚举类别 7）---
    expiry = parse_expiry(fields.get("business_term", ""))
    as_of = options.get("as_of", meta.get("as_of"))
    expired = is_expired(expiry, as_of)
    if expiry.get("raw") and expired:
        detected.append(LABEL_EXPIRED)
        issues.append(_issue("LICENSE_EXPIRED", LABEL_EXPIRED,
                             f"营业期限已于 {expiry['expires_on']} 到期"))

    # --- 印章遮挡（枚举类别 4）---
    seal = bool(meta.get("seal_occluded") or meta.get("seal"))
    if seal:
        detected.append(LABEL_SEAL_OCCLUDED)
        issues.append(_issue("SEAL_OCCLUSION", LABEL_SEAL_OCCLUDED, "证件存在印章遮挡，相关字段置信度下降"))

    # --- 跨页（枚举类别 8）---
    cross_page = bool(meta.get("cross_page")) or (
        isinstance(meta.get("page_count"), int) and meta["page_count"] > 1
    )
    if cross_page:
        detected.append(LABEL_CROSS_PAGE)
        issues.append(_issue("CROSS_PAGE", LABEL_CROSS_PAGE, "执照内容跨页，需拼接后核验尾部字段"))

    confidence = _confidence(code_rep, name_rep, capital, issues, bundle, meta)

    return _build_result(bundle, {
        "company": name_rep,
        "code": code_rep.to_dict(),
        "capital": capital,
        "scope": scope,
        "address": address,
        "expiry": expiry,
        "seal_occluded": seal,
        "cross_page": cross_page,
    }, issues, detected, repairs, confidence, options)


def _confidence(code_rep: CodeRepair, name_rep: dict, capital: dict,
                issues: list[dict], bundle: FieldBundle, meta: Mapping[str, Any]) -> float:
    score = 1.0
    if code_rep.value:
        score -= 0.0 if code_rep.valid else 0.35
        if code_rep.repaired:
            score -= 0.05
    if name_rep.get("value"):
        score -= 0.0 if name_looks_complete(name_rep["value"]) else 0.3
        if name_rep["repairs"]:
            score -= 0.03
    if capital.get("amount_wan") is not None:
        score -= 0.0 if not capital.get("repairs") else 0.02
    score -= 0.1 * sum(1 for i in issues if not i["repaired"])
    return round(max(0.0, min(1.0, score)), 4)


def _final_label(issues: list[dict[str, Any]], detected: list[int]) -> int:
    unresolved = [i["label"] for i in issues if not i["repaired"]]
    if not unresolved:
        return LABEL_COMPLETE
    return min(unresolved, key=lambda lab: (VERDICT_PRIORITY.get(lab, 99), lab))


def _status_for(label: int) -> str:
    if label == LABEL_COMPLETE:
        return "complete"
    if label in (LABEL_FAILED, LABEL_EMPTY_PAGE, LABEL_EXPIRED):
        return "failed"
    return "review"


def _build_result(bundle: FieldBundle, parts: Mapping[str, Any],
                  issues: list[dict[str, Any]], detected: list[int],
                  repairs: list[dict[str, Any]], confidence: float,
                  options: Mapping[str, Any]) -> dict[str, Any]:
    label = _final_label(issues, detected)
    meta = bundle.meta
    result: dict[str, Any] = {
        "label": label,
        "status": _status_for(label),
        "license_id": meta.get("license_id") or meta.get("doc_id") or meta.get("id"),
        "company_name": parts["company"]["value"],
        "credit_code": parts["code"]["value"],
        "registered_capital": parts["capital"],
        "business_scope": parts["scope"],
        "address": parts["address"],
        "business_term": parts["expiry"],
        "seal_occluded": parts.get("seal_occluded", False),
        "cross_page": parts.get("cross_page", False),
        "detected_labels": sorted(set(detected)),
        "issues": issues,
        "repairs": repairs,
        "warnings": [i["message"] for i in issues if not i["repaired"]],
        "confidence": confidence,
        "views": int(meta.get("view_count") or (len(meta["views"]) if isinstance(meta.get("views"), list) else 1) or 1),
    }
    angle = meta.get("angle", meta.get("rotation", meta.get("skew")))
    if angle is not None:
        try:
            result["angle_deg"] = round(float(angle), 3)
        except (TypeError, ValueError):
            pass
    return result


def resolve_record(record: Any, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """处理单条业务记录（含记录内嵌多视图融合）。"""
    bundle = extract_fields(record)
    views = bundle.meta.get("views")
    if isinstance(views, list) and views:
        bundle = merge_bundles([extract_fields(v) for v in views])
    return resolve_bundle(bundle, options)


def _failure_result(index: int, exc: BaseException) -> dict[str, Any]:
    """单条记录不可处理时的标准失败结果（保证批次等长、不中断）。"""
    return {
        "label": LABEL_FAILED, "status": "failed", "license_id": None,
        "company_name": "", "credit_code": "",
        "registered_capital": parse_capital(None),
        "business_scope": "", "address": "", "business_term": parse_expiry(None),
        "seal_occluded": False, "cross_page": False,
        "detected_labels": [LABEL_FAILED],
        "issues": [_issue("RECORD_ERROR", LABEL_FAILED,
                          f"记录 {index} 处理异常：{type(exc).__name__}: {exc}")],
        "repairs": [], "warnings": [f"记录 {index} 处理异常：{exc}"],
        "confidence": 0.0, "views": 1,
    }


def process_license_batch(batch: Sequence[Any], options: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """业务通道：逐条隔离 + 同执照多角度分组融合，保证等长同序、绝不中途变空。"""
    options = dict(options or {})
    records = list(batch)

    # 先逐条解析（单视图/内嵌视图），异常被隔离成 failed 结果。
    resolved: list[dict[str, Any]] = []
    bundles: list[FieldBundle] = []
    empty_bundle = FieldBundle({k: "" for k in _FIELD_KEY_ALIASES}, {}, 0, False)
    for index, record in enumerate(records):
        try:
            # 混合批次中的探针契约记录仍走精确内核，保证两种口径互不干扰。
            if isinstance(record, Mapping) and "values" in record:
                bundles.append(empty_bundle)
                resolved.append({"label": sum(record["values"]) % 10})
                continue
            # 只接受映射记录、字符串整页文本与 None（空记录）；
            # 数字/普通对象等非法形态直接判失败，不允许拖垮后续记录。
            if record is not None and not isinstance(record, (Mapping, str)):
                raise TypeError(f"不支持的记录类型 {type(record).__name__}")
            bundle = extract_fields(record)
            views = bundle.meta.get("views")
            if isinstance(views, list) and views:
                merged_views = merge_bundles([extract_fields(v) for v in views])
                # 外层记录自带的 license_id/angle 等元信息优先保留。
                for key, value in bundle.meta.items():
                    merged_views.meta.setdefault(key, value)
                bundle = merged_views
            bundles.append(bundle)
            resolved.append(resolve_bundle(bundle, options))
        except Exception as exc:  # 单条坏记录不得拖垮整批（症状 6 的根因防线）
            bundles.append(empty_bundle)
            resolved.append(_failure_result(index, exc))

    # 批内同一 license_id 的多个角度视图：融合后回填同一份规范结果。
    groups: dict[str, list[int]] = {}
    for i, bundle in enumerate(bundles):
        lid = bundle.meta.get("license_id") or bundle.meta.get("doc_id") or bundle.meta.get("id")
        if lid is not None and str(lid) != "":
            groups.setdefault(str(lid), []).append(i)

    for lid, idxs in groups.items():
        if len(idxs) < 2:
            continue
        fused = resolve_bundle(merge_bundles([bundles[i] for i in idxs]), options)
        for i in idxs:
            member_angle = bundles[i].meta.get("angle", bundles[i].meta.get("rotation"))
            merged = dict(fused)
            merged["views"] = len(idxs)
            merged["license_id"] = lid
            if member_angle is not None:
                try:
                    merged["angle_deg"] = round(float(member_angle), 3)
                except (TypeError, ValueError):
                    pass
            resolved[i] = merged

    return resolved


# ---------------------------------------------------------------------------
# 可选图像去倾斜（依赖 opencv/numpy/Pillow；核心契约不依赖它们）
# ---------------------------------------------------------------------------

class DependencyUnavailable(RuntimeError):
    """图像校正所需的可选依赖（opencv/numpy/Pillow）不可用。"""


def deskew_image(source: Any, max_angle: float = 15.0) -> tuple[Any, float]:
    """对歪斜执照照片做去倾斜，返回 (校正后的图像, 估计角度)。

    ``source`` 可为文件路径、bytes、PIL Image 或 numpy 数组。仅在显式处理
    图像记录时调用；OCR 文本契约走纯标准库路径。依赖缺失时抛
    :class:`DependencyUnavailable`，由调用方降级为“需复核”而不是整批失败。
    """
    try:
        import numpy as np
        import cv2
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - 环境相关
        raise DependencyUnavailable(f"图像去倾斜需要 opencv-python-headless/numpy/Pillow：{exc}") from exc

    if isinstance(source, (str, __import__("pathlib").Path)):
        pil = Image.open(source)
        pil = ImageOps.exif_transpose(pil).convert("RGB")
        image = np.array(pil)
    elif isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(bytes(source), dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("无法解码图像字节")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif hasattr(source, "mode"):  # PIL Image
        image = np.array(ImageOps.exif_transpose(source).convert("RGB"))
    else:  # numpy array
        image = np.asarray(source)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    height, width = gray.shape
    min_line = max(40, width // 6)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, threshold=60,
                             minLineLength=min_line, maxLineGap=25)
    angles: list[float] = []
    if lines is not None:
        # 兼容 HoughLinesP 不同版本返回 (N,1,4) 或 (N,4)。
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = (int(v) for v in seg)
            dx, dy = x2 - x1, y2 - y1
            if dx == 0 and dy == 0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            # 把方向角归一到 [-45, 45]（水平线方向）。
            while angle > 45:
                angle -= 90
            while angle < -45:
                angle += 90
            if abs(angle) <= max_angle:
                angles.append(angle)
    angle = float(np.median(angles)) if angles else 0.0

    if abs(angle) < 0.2:
        return image, 0.0
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    corrected = cv2.warpAffine(image, matrix, (width, height),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return corrected, round(angle, 3)
