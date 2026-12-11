"""营业执照 OCR 修复管线的业务验收测试（随仓库提交，可重复运行）。

覆盖题面六个故障与接口契约：
1. 歪斜照片导致公司名缺两个字 -> 后缀截断补全 / 登记名模糊恢复；
2. 统一社会信用代码中间多一位 -> GB32100 校验位驱动的删除修复；
3. 注册资本“万元”被识别成数字 -> 金额与单位结构化解析、折算万元；
4. 经营范围与住址串行 -> 锚点切分 + 片段路由 + 整体互换归位；
5. 同一执照换角度结果不同 -> 多视图融合，规范字段角度无关；
6. 批量一百张跑到一半全部返回空 -> 等长同序、逐记录隔离、空页显式成类。

另有与历史探针口径 ``sum(values) % 10`` 的双通道一致性测试。
"""

from __future__ import annotations

import random

import pytest

from ai import pipeline
from ai import license as L


# ---------------------------------------------------------------------------
# 造数工具
# ---------------------------------------------------------------------------

def valid_code(body17: str = "91110108MA01ABC23") -> str:
    return L.make_uscc(body17)


CODE = valid_code()


def complete_record(i: int = 0, **over) -> dict:
    body = f"91110108MA{i:02d}{i:05d}"[:17]
    rec = {
        "license_id": f"LIC-{i}",
        "company_name": "北京星河科技有限公司",
        "credit_code": L.make_uscc(body),
        "registered_capital": "500万元",
        "business_scope": "技术开发、技术咨询；销售自行开发的电子产品。",
        "address": "北京市海淀区中关村大街1号",
        "business_term": "2018-01-01 至 2038-01-01",
    }
    rec.update(over)
    return rec


# ---------------------------------------------------------------------------
# 接口契约
# ---------------------------------------------------------------------------

def test_api_surface_and_reset():
    assert callable(pipeline.prepare)
    assert callable(pipeline.process)
    assert callable(pipeline.reset)
    assert pipeline.reset() is None
    assert pipeline.prepare([{"values": [1]}]) is None


def test_empty_batches():
    assert pipeline.process([]) == []
    assert pipeline.process(None) == []
    assert pipeline.process([], {"x": 1}) == []


def test_probe_contract_matches_official_oracle():
    """与 bench/probe.py 同参数形态（width=10, span=128, labels=10）逐条一致。"""
    rnd = random.Random(11)
    for _ in range(200):
        values = [rnd.randrange(128) for _ in range(10)]
        out = pipeline.process([{"values": values}])[0]
        assert out == {"label": sum(values) % 10}
        assert set(out.keys()) == {"label"}


def test_probe_batch_count_and_order():
    rnd = random.Random(7)
    batch = [{"values": [rnd.randrange(128) for _ in range(10)]} for _ in range(200)]
    outs = pipeline.process(batch)
    assert len(outs) == 200
    assert [o["label"] for o in outs] == [sum(r["values"]) % 10 for r in batch]


def test_determinism_and_reset_isolation_business():
    batch = [complete_record(i) for i in range(30)]
    a = pipeline.process(batch)
    b = pipeline.process(batch)
    assert a == b
    pipeline.reset()
    assert pipeline.process(batch) == a


def test_inputs_not_mutated():
    record = complete_record(1)
    snapshot = dict(record)
    lines = [{"text": "名称：北京星河科技有限", "box": [0, 0, 10, 10]}]
    record_with_lines = {"lines": lines}
    lines_snapshot = [dict(x) for x in lines]
    pipeline.process([record, record_with_lines])
    assert record == snapshot
    assert lines == lines_snapshot


def test_malformed_records_never_break_batch():
    weird = [None, 42, "一页纯文本 OCR", object(), {"values": [1, 2, 3]},
             {"company_name": ""}, {"lines": [None, 42, ""]}]
    outs = pipeline.process(weird)
    assert len(outs) == len(weird)
    for out in outs:
        assert isinstance(out, dict)
        assert isinstance(out["label"], int) and 0 <= out["label"] <= 9
    # 探针混合记录仍走精确内核。
    assert outs[4] == {"label": 6}
    # 非法标量对象被隔离为失败类别，而不是抛出或丢记录。
    assert outs[1]["label"] == L.LABEL_FAILED
    assert outs[3]["label"] == L.LABEL_FAILED
    # None 与空行记录显式归为空页类别。
    assert outs[0]["label"] == L.LABEL_EMPTY_PAGE
    assert outs[6]["label"] == L.LABEL_EMPTY_PAGE


# ---------------------------------------------------------------------------
# 症状 2：统一社会信用代码多一位 / 认错字
# ---------------------------------------------------------------------------

def test_uscc_checksum_generator_roundtrip():
    for body in ("91110108MA01ABC23", "91310115MA1K4XY2T", "92440300MA5F8GHK2"):
        code = L.make_uscc(body)
        assert len(body) == 17 and len(code) == 18
        assert L.uscc_is_valid(code)
        assert L.uscc_check_char(body) == code[17]


def test_uscc_extra_middle_digit_is_repaired_by_checksum():
    # 真实症状：中间 OCR 多吐了一位（这里用相邻字符重复模拟），删除后
    # 必须以校验位为 oracle 唯一恢复原代码。
    for pos in (8, 9, 10, 11, 12):
        ch = CODE[pos]
        corrupted = CODE[:pos] + ch + CODE[pos:]
        assert len(corrupted) == 19
        rep = L.repair_uscc(corrupted)
        assert rep.valid and rep.repaired, (pos, corrupted, rep)
        assert rep.value == CODE, (pos, rep.value, CODE)
        assert rep.operations[0]["op"] == "delete"


def test_uscc_demo_double_a_repair():
    corrupted = CODE[:9] + CODE[9] + CODE[9:]  # 第 10 位 A 重复
    rep = L.repair_uscc(corrupted)
    assert rep.value == CODE and rep.valid
    result = pipeline.process([{"credit_code": corrupted,
                                 "company_name": "北京星河科技有限公司"}])[0]
    assert result["credit_code"] == CODE
    assert L.LABEL_CODE_MISALIGNED in result["detected_labels"]
    assert result["label"] == L.LABEL_COMPLETE  # 确定性修复成功 -> 完整


def test_uscc_ocr_confusion_substitution():
    # 合法代码中的 0 被 OCR 认成非法字符 O，替换回 0 后校验通过。
    corrupted = CODE.replace("0", "O", 1)
    assert len(corrupted) == 18 and not L.uscc_is_valid(corrupted)
    rep = L.repair_uscc(corrupted)
    assert rep.valid and rep.value == CODE
    assert rep.operations[0]["op"] == "replace"


def test_uscc_unrepairable_flags_review():
    rep = L.repair_uscc("NOTAVALIDCODE12345")
    assert not rep.valid and not rep.repaired
    out = pipeline.process([{"credit_code": "NOTAVALIDCODE12345"}])[0]
    assert out["label"] == L.LABEL_CODE_MISALIGNED
    assert out["status"] == "review"


# ---------------------------------------------------------------------------
# 症状 1：公司名少两个字（歪斜丢字）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("北京星河科技有限", "北京星河科技有限公司"),          # 正好缺“公司”两个字
    ("上海云帆网络科技有限责任", "上海云帆网络科技有限责任公司"),
    ("深圳前海智联股份有限", "深圳前海智联股份有限公司"),
    ("广州荔湾餐饮有限公", "广州荔湾餐饮有限公司"),        # 缺最后一个“司”
])
def test_company_suffix_truncation_repair(raw, expected):
    rep = L.repair_company_name(raw)
    assert rep["value"] == expected
    assert rep["repaired"]
    assert rep["repairs"][0]["kind"] == "suffix_completion"
    assert L.name_looks_complete(rep["value"])


def test_company_name_reference_fuzzy_recovers_middle_drop():
    # 中间丢了“星河”两个字，靠商户登记名候选恢复。
    raw = "北京科技有限公司"
    rep = L.repair_company_name(raw, known_names=["北京星河科技有限公司"])
    assert rep["value"] == "北京星河科技有限公司"
    assert rep["repairs"][0]["kind"] == "reference_match"
    out = pipeline.process(
        [{"company_name": raw}],
        options={"known_company_names": ["北京星河科技有限公司"]},
    )[0]
    assert out["company_name"] == "北京星河科技有限公司"
    assert out["label"] == L.LABEL_COMPLETE


def test_truncated_name_end_to_end():
    out = pipeline.process([{"company_name": "北京星河科技有限"}])[0]
    assert out["company_name"] == "北京星河科技有限公司"
    assert L.LABEL_NAME_MISSING in out["detected_labels"]
    assert out["label"] == L.LABEL_COMPLETE
    assert any(r.get("kind") == "suffix_completion" for r in out["repairs"])


def test_complete_name_not_rewritten():
    rep = L.repair_company_name("北京星河科技有限公司")
    assert rep["value"] == "北京星河科技有限公司" and not rep["repaired"]


# ---------------------------------------------------------------------------
# 症状 3：注册资本“万元”被识别成数字
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,amount_wan,unit", [
    ("500万元", 500.0, "万元"),
    ("1,000.50万元", 1000.5, "万元"),
    ("1亿元", 10000.0, "亿元"),
    ("5000000元", 500.0, "元"),
    ("人民币壹佰万元整", 100.0, "元"),
    ("注册资本：300万", 300.0, "万"),
    ("200", 200.0, "万元"),            # 裸数字按执照惯例推断为万元
    ("50010000", 500.0, "万元"),        # “万元”被数字吞掉：500 + 10000
])
def test_capital_parsing(raw, amount_wan, unit):
    cap = L.parse_capital(raw)
    assert cap["amount_wan"] == pytest.approx(amount_wan), cap
    assert cap["unit"] == unit, cap


def test_capital_digitized_unit_records_repair():
    cap = L.parse_capital("50010000")
    assert any(r.startswith("digitized_unit") for r in cap["repairs"])
    out = pipeline.process([{"registered_capital": "50010000"}])[0]
    assert out["registered_capital"]["amount_wan"] == 500.0


def test_capital_garbage_is_flagged_not_crashed():
    cap = L.parse_capital("没有数字的注册资本栏")
    assert cap["amount_wan"] is None
    out = pipeline.process([{"registered_capital": "没有数字"}])[0]
    assert out["label"] == L.LABEL_REVIEW
    assert any(i["code"] == "CAPITAL_UNPARSEABLE" for i in out["issues"])


# ---------------------------------------------------------------------------
# 症状 4：经营范围和住址串行
# ---------------------------------------------------------------------------

def test_segment_anchor_and_multiline_continuation():
    lines = [
        "名称：北京星河科技有限公司",
        f"统一社会信用代码：{CODE}",
        "注册资本：500万元",
        "经营范围：技术开发、技术咨询；",
        "销售自行开发的电子产品。",
        "住所：北京市海淀区中关村大街1号",
    ]
    fields = L.segment_fields(lines)
    assert fields["company_name"] == "北京星河科技有限公司"
    assert fields["credit_code"] == CODE
    assert fields["registered_capital"] == "500万元"
    assert fields["business_scope"] == "技术开发、技术咨询；销售自行开发的电子产品。"
    assert fields["address"] == "北京市海淀区中关村大街1号"


def test_fragment_content_routing_untangles_interleaving():
    # 歪斜 OCR 给出的行序里，地址片段插在经营范围续行之间。
    lines = [
        "经营范围：技术开发、技术咨询；",
        "北京市海淀区中关村大街1号3层",   # 无标签的地址片段
        "销售自行开发的电子产品。",        # 经营范围续行
        "住所：",
        "技术开发与技术服务",              # 被错放到住址锚点后的范围片段
        "北京市朝阳区建国路88号",          # 真正的住址行
    ]
    fields = L.segment_fields(lines)
    scope = fields["business_scope"]
    address = fields["address"]
    assert "中关村大街" not in scope and "建国路" not in scope
    assert "技术开发" in scope and "销售自行开发" in scope and "技术服务" in scope
    assert "中关村大街1号3层" in address and "建国路88号" in address
    assert "技术开发" not in address


def test_flat_crossed_scope_address_is_swapped_back():
    crossed = {
        "company_name": "北京星河科技有限公司",
        "business_scope": "北京市海淀区中关村大街1号",
        "address": "技术开发、技术咨询；销售电子产品",
    }
    out = pipeline.process([crossed])[0]
    assert out["address"] == "北京市海淀区中关村大街1号"
    assert out["business_scope"] == "技术开发、技术咨询；销售电子产品"
    assert L.LABEL_FIELD_CROSS in out["detected_labels"]
    assert any(r.get("kind") == "cross_swap" for r in out["repairs"])
    assert out["label"] == L.LABEL_COMPLETE


def test_crossed_repair_is_idempotent():
    fields = {"business_scope": "技术开发、技术咨询；销售产品",
              "address": "北京市海淀区中关村大街1号"}
    once = L.repair_crossed_scope_address(fields)
    twice = L.repair_crossed_scope_address(once)
    assert twice["business_scope"] == fields["business_scope"]
    assert twice["address"] == fields["address"]


def test_short_crossed_fields_also_swap():
    # 短文本栏位（长文本评分归一容易漏判）靠加权信号也应归位。
    out = pipeline.process([{
        "business_scope": "北京市海淀区中关村大街1号",
        "address": "技术开发；销售",
    }])[0]
    assert out["address"] == "北京市海淀区中关村大街1号"
    assert out["business_scope"] == "技术开发；销售"
    assert out["label"] == L.LABEL_COMPLETE
    assert any(i["code"] == "SCOPE_ADDRESS_SWAPPED" and i["repaired"] for i in out["issues"])


def test_normal_scope_with_place_words_is_not_swapped():
    # 正常经营范围含“技术/销售”等词、住址含地名时不得误交换。
    rec = complete_record(7)
    out = pipeline.process([rec])[0]
    assert out["address"] == rec["address"]
    assert out["business_scope"] == rec["business_scope"]
    assert L.LABEL_FIELD_CROSS not in out["detected_labels"]


# ---------------------------------------------------------------------------
# 症状 5：同一张执照换角度 -> 结果一致
# ---------------------------------------------------------------------------

def _angle_views():
    return [
        {"license_id": "ANGLE-1", "angle": -3.0,
         "company_name": "北京星河科技有限公司", "credit_code": CODE,
         "registered_capital": "500万元",
         "business_scope": "技术开发、技术咨询；销售自行开发的电子产品。",
         "address": "北京市海淀区中关村大街1号"},
        {"license_id": "ANGLE-1", "angle": 7.5,
         "company_name": "北京星河科技有限",
         "credit_code": CODE[:9] + CODE[9] + CODE[9:],
         "registered_capital": "500万元",
         "business_scope": "技术开发、技术咨询；销售自行开发的电子产品。",
         "address": "北京市海淀区中关村大街1号"},
        {"license_id": "ANGLE-1", "angle": 12.0,
         "company_name": "北京星河科技有限公司", "credit_code": CODE,
         "registered_capital": "500.00万元",
         "business_scope": "技术开发、技术咨询；销售自行开发的电子产品。",
         "address": "北京市海淀区中关村大街1号"},
    ]


def test_multi_angle_batch_consensus_is_stable():
    views = _angle_views()
    outs = pipeline.process(views)
    assert len(outs) == 3
    canonical_keys = ("company_name", "credit_code", "business_scope", "address", "label")
    for out in outs:
        assert out["views"] == 3
        assert L.uscc_is_valid(out["credit_code"])
    first = {k: outs[0][k] for k in canonical_keys}
    for out in outs[1:]:
        assert {k: out[k] for k in canonical_keys} == first
    assert outs[0]["company_name"] == "北京星河科技有限公司"
    assert outs[0]["credit_code"] == CODE
    assert outs[0]["registered_capital"]["amount_wan"] == 500.0
    assert [o.get("angle_deg") for o in outs] == [-3.0, 7.5, 12.0]
    # 同输入重复处理结果逐相等（确定性）。
    assert pipeline.process(views) == outs


def test_embedded_views_fusion():
    record = {"views": [
        {"company_name": "北京星河科技有限", "credit_code": CODE[:9] + CODE[9] + CODE[9:],
         "registered_capital": "500万元", "business_scope": "范围甲", "address": "地址甲"},
        {"company_name": "北京星河科技有限公司", "credit_code": CODE,
         "registered_capital": "500万元", "business_scope": "范围甲", "address": "地址甲"},
    ]}
    out = pipeline.process([record])[0]
    assert out["views"] == 2
    assert out["company_name"] == "北京星河科技有限公司"
    assert out["credit_code"] == CODE
    assert out["label"] == L.LABEL_COMPLETE


# ---------------------------------------------------------------------------
# 症状 6：批量一百张跑到一半全部返回空
# ---------------------------------------------------------------------------

def test_batch_of_hundred_keeps_every_record():
    batch = [complete_record(i) for i in range(40)]
    # 第 41 张起模拟 OCR 全空的页面（旧实现的共享游标/句柄泄漏会让这里之后全空）。
    batch += [{"license_id": f"EMPTY-{i}", "lines": []} for i in range(60)]
    outs = pipeline.process(batch)
    assert len(outs) == 100
    assert all(isinstance(o, dict) for o in outs)
    assert all(o.get("label") is not None for o in outs)
    assert [o["label"] for o in outs[:40]] == [L.LABEL_COMPLETE] * 40
    assert [o["label"] for o in outs[40:]] == [L.LABEL_EMPTY_PAGE] * 60
    assert all(o["status"] == "failed" for o in outs[40:])
    # 空页也有完整结构化输出，而不是 None / {} / 缺失。
    assert all(set(o) >= {"label", "status", "company_name", "credit_code", "issues"} for o in outs)


def test_batch_repeat_after_partial_empty_is_stable():
    batch = [complete_record(i) for i in range(50)] + [{"text": ""} for _ in range(50)]
    first = pipeline.process(batch)
    pipeline.reset()
    second = pipeline.process(batch)
    assert first == second
    assert len(first) == 100


def test_large_mixed_batch_is_linear_and_complete():
    rnd = random.Random(2026)
    batch = []
    for i in range(1000):
        if i % 10 == 0:
            batch.append({"values": [rnd.randrange(128) for _ in range(10)]})
        elif i % 10 == 1:
            batch.append({"lines": []})
        else:
            batch.append(complete_record(i % 40))
    outs = pipeline.process(batch)
    assert len(outs) == 1000
    assert all("label" in o for o in outs)
    # 探针条目口径精确。
    for i in range(0, 1000, 10):
        assert outs[i] == {"label": sum(batch[i]["values"]) % 10}


# ---------------------------------------------------------------------------
# 有效期 / 印章 / 跨页等枚举类别
# ---------------------------------------------------------------------------

def test_expiry_classification_with_injected_clock():
    rec = complete_record(1, business_term="2019-03-12 至 2026-06-30")
    expired = pipeline.process([rec], options={"as_of": "2026-12-12"})[0]
    assert expired["label"] == L.LABEL_EXPIRED
    assert expired["status"] == "failed"
    assert expired["business_term"]["expires_on"] == "2026-06-30"
    fresh = pipeline.process([rec], options={"as_of": "2020-01-01"})[0]
    assert fresh["label"] == L.LABEL_COMPLETE


def test_long_term_license_not_expired():
    rec = complete_record(2, business_term="长期")
    out = pipeline.process([rec], options={"as_of": "2099-01-01"})[0]
    assert out["business_term"]["long_term"] is True
    assert out["label"] == L.LABEL_COMPLETE


def test_seal_and_cross_page_flags():
    out = pipeline.process([complete_record(3, seal_occluded=True, cross_page=True)])[0]
    assert L.LABEL_SEAL_OCCLUDED in out["detected_labels"]
    assert L.LABEL_CROSS_PAGE in out["detected_labels"]
    assert out["label"] in (L.LABEL_SEAL_OCCLUDED, L.LABEL_CROSS_PAGE)
    assert out["status"] == "review"


# ---------------------------------------------------------------------------
# 图像去倾斜（可选依赖；环境已装 opencv/Pillow 时真实跑合成倾斜图）
# ---------------------------------------------------------------------------

def test_deskew_synthetic_tilted_rules(tmp_path):
    cv2 = pytest.importorskip("cv2")
    PIL = pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    width, height = 720, 420
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    try:
        font = ImageFont.truetype(font_path, 28)
    except OSError:
        font = ImageFont.load_default()
    # 模拟执照边框与多条水平印刷线。
    draw.rectangle([20, 20, width - 20, height - 20], outline="black", width=3)
    for y in (90, 150, 210, 270, 330):
        draw.line([(40, y), (width - 40, y)], fill="black", width=3)
    draw.text((60, 45), CODE, fill="black", font=font)
    draw.text((60, 360), "BEIJING XINGHE TECHNOLOGY CO.,LTD", fill="black", font=font)

    true_angle = 8.0
    rotated = img.rotate(true_angle, fillcolor="white")  # PIL 正角为逆时针
    path = tmp_path / "tilted.png"
    rotated.save(path)

    corrected, angle = L.deskew_image(str(path))
    assert isinstance(corrected, np.ndarray)
    assert corrected.shape[:2] == (height, width)
    # 估计角的绝对值应接近注入倾角（符号约定随 Hough 方向可能相反）。
    assert 4.0 <= abs(angle) <= 13.0, angle

    # 校正后图像的主导直线倾角应明显小于输入图。
    def dominant_tilt(array):
        import cv2 as _cv2
        import math as _math
        gray = _cv2.cvtColor(array, _cv2.COLOR_RGB2GRAY)
        edges = _cv2.Canny(gray, 50, 150)
        lines = _cv2.HoughLinesP(edges, 1, 3.14159 / 180, threshold=60,
                                  minLineLength=120, maxLineGap=25)
        ang = []
        if lines is not None:
            for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
                a = _math.degrees(_math.atan2(y2 - y1, x2 - x1))
                while a > 45:
                    a -= 90
                while a < -45:
                    a += 90
                if abs(a) <= 20:
                    ang.append(a)
        return float(np.median(ang)) if ang else 0.0

    input_arr = np.array(rotated)
    assert abs(dominant_tilt(corrected)) < abs(dominant_tilt(input_arr)) + 1.0


def test_deskew_accepts_bytes():
    pytest.importorskip("cv2")
    from PIL import Image
    import io
    img = Image.new("RGB", (320, 200), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    corrected, angle = L.deskew_image(buf.getvalue())
    assert corrected.shape[0] == 200 and corrected.shape[1] == 320
    assert angle == 0.0


# ---------------------------------------------------------------------------
# 题面六症状一站式验收
# ---------------------------------------------------------------------------

def test_six_business_symptoms_acceptance():
    batch = [
        {"company_name": "北京星河科技有限"},                                   # 1 缺两字
        {"credit_code": CODE[:9] + CODE[9] + CODE[9:]},                       # 2 多一位
        {"registered_capital": "50010000"},                                    # 3 万元数字化
        {"business_scope": "北京市海淀区中关村大街1号",
         "address": "技术开发、技术咨询；销售电子产品"},                        # 4 串行
        {"license_id": "SAME", "angle": 5, "company_name": "北京星河科技有限",
         "credit_code": CODE[:9] + CODE[9] + CODE[9:],
         "registered_capital": "500万元", "business_scope": "范围", "address": "地址"},
        {"license_id": "SAME", "angle": -9, "company_name": "北京星河科技有限公司",
         "credit_code": CODE, "registered_capital": "500万元",
         "business_scope": "范围", "address": "地址"},
        {"lines": []},                                                         # 6 空页
    ]
    outs = pipeline.process(batch)
    assert len(outs) == 7
    assert outs[0]["company_name"] == "北京星河科技有限公司"
    assert outs[1]["credit_code"] == CODE and L.uscc_is_valid(outs[1]["credit_code"])
    assert outs[2]["registered_capital"]["amount_wan"] == 500.0
    assert outs[3]["address"] == "北京市海淀区中关村大街1号"
    assert outs[3]["business_scope"] == "技术开发、技术咨询；销售电子产品"
    # 症状 5：同执照两角度融合一致。
    assert outs[4]["company_name"] == outs[5]["company_name"] == "北京星河科技有限公司"
    assert outs[4]["credit_code"] == outs[5]["credit_code"] == CODE
    assert outs[4]["views"] == outs[5]["views"] == 2
    # 症状 6：空页仍有结果且显式分类，批次没有在中途变空。
    assert outs[6]["label"] == L.LABEL_EMPTY_PAGE
    assert all(o is not None for o in outs)
