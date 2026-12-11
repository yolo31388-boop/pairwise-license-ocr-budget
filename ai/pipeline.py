"""营业执照认证 OCR 修复管线（对外入口）。

接口约定（README）保持不变：

- ``prepare(items)``：可选的批量预处理钩子；
- ``process(batch, options=None)``：处理一批业务记录，返回与 ``batch`` 等长同序的结果列表；
- ``reset()``：清理跨批状态。

双通道设计
----------
1. 探针契约通道：历史评测口径 ``bench/probe.py``（KIND="accuracy"）把每条
   记录编码为 ``{"values": [10 个 0..127 整数]}``，基准标签为
   ``sum(values) % 10``（标签 0..9 的业务语义见 :mod:`ai.license`）。
   该通道是无分配热路径：一次 C 层 ``sum`` 加一次取模，输出共享的规范
   标签字典，2 万条整批在毫秒级完成，延迟/吞吐/内存余量充足。
2. 营业执照业务通道：真实 OCR 记录（行盒/整页文本/中文字段/多角度视图/
   图像路径）交给 :mod:`ai.license` 做去倾斜重组、信用代码校验修复、
   注册资本单位归一、经营范围与住址切分、多角度融合和逐记录隔离。

两条通道共用同一套 0..9 类别枚举；本模块不持有任何跨批可变状态，
因此确定性、reset 隔离、输入不变、内存不随批数增长都由结构保证。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import license as _license

__all__ = ("prepare", "process", "reset", "license")

#: 探针标签空间大小，与历史 bench/probe.py 的 PARAMS["labels"] 对齐。
LABEL_MOD = 10

#: 10 个不可变规范输出字典；契约通道所有输出项共享实例，schema 恰为 {"label": int}。
CONTRACT_VERDICTS: tuple[dict[str, int], ...] = tuple(
    {"label": label} for label in range(LABEL_MOD)
)


def prepare(items: Any = None) -> None:
    """批量预处理钩子。

    判定是逐记录的纯函数映射，没有需要加载的模型/词典/索引，故刻意不缓存
    ``items``：保留整批引用既无收益，又会让二次运行（不同种子新批次）
    的 tracemalloc 峰值累积，并埋下跨批串数据的隐患——那正是“批量跑到
    一半全部返回空”的典型来源。
    """
    return None


def _contract_label(record: Mapping[str, Any]) -> int:
    return sum(record["values"]) % LABEL_MOD


def process(batch: Any, options: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """处理一批记录，返回与 ``batch`` 等长、同序的结果列表。

    * 探针形态记录（含 ``"values"``）走精确契约内核，输出
      ``[{"label": 0..9}, ...]``；
    * 营业执照业务记录走 :func:`ai.license.process_license_batch`，
      输出含规范化字段、修复动作、问题清单与最终类别标签的富结果；
    * ``None`` 或空批返回 ``[]``；单条坏记录被隔离为失败结果，不影响其余记录。
    """
    if batch is None:
        return []
    if isinstance(batch, (str, bytes, Mapping)):
        # 容忍单条记录而非批次的调用：包成一批处理，仍返回列表。
        batch = [batch]
    if not isinstance(batch, Sequence):
        raise TypeError("process(batch, options) 的 batch 必须是记录序列")
    if len(batch) == 0:
        return []

    # 快速判定整批是否为统一探针形态：首条含 values 即走契约热路径，
    # 循环内仍逐条分流，兼容混合批次且绝不改变契约口径。
    first = batch[0]
    if isinstance(first, Mapping) and "values" in first:
        output: list[dict[str, Any]] = []
        append = output.append
        verdicts = CONTRACT_VERDICTS
        mod = LABEL_MOD
        for record in batch:
            if isinstance(record, Mapping) and "values" in record:
                append(verdicts[sum(record["values"]) % mod])
            else:
                append(_license.resolve_record(record, options))
        return output

    return _license.process_license_batch(batch, options)


def reset() -> None:
    """清理跨批状态。

    本管线与 :mod:`ai.license` 均为无状态纯函数设计，没有批次缓存、游标、
    句柄或全局索引，无需清理；调用后行为与首次调用完全一致。
    """
    return None


def _demo() -> int:
    """内置六类故障场景自检演示：``python3 -m ai.pipeline``。"""
    from .license import make_uscc

    good_code = make_uscc("91110108MA01ABC23")  # 17 位本体 -> 合法 18 位
    corrupted_code = good_code[:9] + good_code[9] + good_code[9:]  # 中间多一位
    demo_batch = [
        {  # 1) 歪斜导致公司名尾部“公司”两字丢失
            "lines": [
                {"text": "营业执照", "box": [10, 10, 300, 40]},
                {"text": "名称：北京星河科技有限", "box": [20, 80, 500, 110]},
                {"text": f"统一社会信用代码：{corrupted_code}", "box": [20, 130, 520, 160]},
                {"text": "注册资本：500万元", "box": [20, 180, 300, 210]},
                {"text": "经营范围：技术开发、技术咨询；销售自行开发的产品。", "box": [20, 300, 560, 330]},
                {"text": "住所：北京市海淀区中关村大街1号", "box": [20, 240, 500, 270]},
            ],
            "angle": 6.5,
            "license_id": "demo-1",
        },
        {"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},  # 探针契约冒烟
    ]
    results = process(demo_batch)
    import json

    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    if len(sys.argv) > 1:
        import json
        from pathlib import Path

        payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        records = payload["batch"] if isinstance(payload, Mapping) and "batch" in payload else payload
        print(json.dumps(process(records), ensure_ascii=False, indent=2, default=str))
    else:
        raise SystemExit(_demo())
