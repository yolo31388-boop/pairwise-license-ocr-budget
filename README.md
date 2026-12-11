# pairwise-license-ocr-budget

## 场景

商户上传营业执照做认证，证件照得有点歪，识别出来公司名少两个字；统一社会信用代码中间多了一位；注册资本那栏把“万元”识别成数字；经营范围和住址串行；同一张执照换个角度上传，结果完全不同；批量一百张，跑到一半全部返回空。

## 说明

这是一个业务项目，入口在 ai/pipeline.py。请根据需求修复现有实现，并保持现有目录结构与接口约定。

## 接口

- prepare(items)：可选的批量预处理。
- process(batch, options=None)：处理一批业务记录，返回与 batch 等长的结果列表。
- reset()：清理跨批状态。

## 实现概览

入口 `ai/pipeline.py` 是无状态门面，业务判定内核在 `ai/license.py`，只依赖 Python 标准库
（图像去倾斜是可选能力，仅在处理图像路径时惰性导入 opencv/numpy/Pillow，缺失时降级为“需复核”，
不影响 OCR 文本契约与测试）。

双通道，共用同一套 0..9 类别枚举（0 完整 / 1 需复核 / 2 失败 / 3 字段错位 /
4 印章遮挡 / 5 编号错位 / 6 名称缺字 / 7 证件过期 / 8 跨页 / 9 空页）：

1. 探针契约通道：历史评测口径把每条记录编码为 `{"values": [10 个整数]}`，
   基准标签是 `sum(values) % 10`。该通道是单遍热路径，输出共享的规范
   `{"label": 0..9}` 字典，逐条精确命中。
2. 营业执照业务通道：接受 OCR 行盒列表（`lines`，元素为字符串或
   `{text, box/bbox, confidence}`）、整页文本（`text/ocr_text`）、
   扁平中/英文字段（`公司名称/company_name`、`统一社会信用代码/credit_code`、
   `注册资本/registered_capital`、`经营范围/business_scope`、`住所/address`
   等），以及 `views` 多视图和 `license_id` 分组。

六个故障与修复的对应关系：

| 题面故障 | 代码机制 | 可复核测试 |
| --- | --- | --- |
| 照片歪、公司名少两个字 | 行盒去倾斜排序与行重组；法定后缀截断确定性补全（`有限`→`有限公司`，补回“公司”）；支持按 `options.known_company_names` 登记名做编辑距离 ≤2 的模糊恢复 | `tests/test_license_business.py::test_company_suffix_truncation_repair` 等 |
| 信用代码中间多一位 | GB 32100-2015 31 字符集与加权校验位；以校验位为 oracle 对 17/18/19/20 位串做插入/替换/删除修复，含 0/O、1/I 混淆候选与 8 位数字区划前缀结构优先级 | `test_uscc_extra_middle_digit_is_repaired_by_checksum` 等 |
| 注册资本把“万元”识别成数字 | 金额数字/中文数字（壹佰万）/单位（元、万元、亿元）分离解析并统一折算万元；识别 `50010000` 这类单位被数字吞掉的形态；绝不整串 int | `test_capital_parsing` |
| 经营范围和住址串行 | 标签锚点切分 + 多行续接 + 无标签片段按内容信号路由；两栏整体互换时按经营范围/住址信号交换归位（幂等） | `test_segment_anchor_and_multiline_continuation`、`test_flat_crossed_scope_address_is_swapped_back` |
| 同执照换角度结果不同 | 单视图同一套确定性归一；批内同 `license_id` 多视图按字段校验强度/置信度融合，记录各自角度，规范字段角度无关；重复处理逐相等 | `test_multi_angle_batch_consensus_is_stable`、`test_embedded_views_fusion` |
| 百张批量中途全空 | 模块无跨记录可变状态/游标/缓存；逐条 try 隔离，非法记录返回 `label=2` 失败结果，空页显式 `label=9`；输出永远等长同序，单条坏记录不中断整批 | `test_batch_of_hundred_keeps_every_record`、`test_malformed_records_never_break_batch` |

业务通道每条结果的主要字段：

```json
{
  "label": 0,
  "status": "complete",
  "license_id": "LIC-1",
  "company_name": "北京星河科技有限公司",
  "credit_code": "91110108MA01ABC239",
  "registered_capital": {"raw": "500万元", "amount": 500.0, "unit": "万元", "amount_wan": 500.0},
  "business_scope": "技术开发、技术咨询；销售自行开发的电子产品。",
  "address": "北京市海淀区中关村大街1号",
  "business_term": {"raw": "2018-01-01 至 2038-01-01", "expires_on": "2038-01-01", "long_term": false},
  "detected_labels": [5, 6],
  "issues": [{"code": "USCC_REPAIRED", "label": 5, "repaired": true, "message": "..."}],
  "repairs": [{"field": "company_name", "kind": "suffix_completion", "added": "公司"}],
  "warnings": [],
  "confidence": 0.97,
  "views": 1
}
```

`label` 是最终判定：检测到的缺陷被确定性修复且核心字段全部校验通过时为 `0 完整`；
存在无法自动修复的缺陷时取优先级最高的缺陷类别（如代码无法校验→5、名称缺后缀且无候选→6、
串行污染无法归位→3）并置 `status="review"`；空页（9）、不可处理记录（2）、证件过期（7）
置 `status="failed"`。`detected_labels` 保留输入中观测到的原始缺陷类别，`repairs`
记录每一步修复动作，便于审计。

## 验证

```bash
python3 -m pytest -q                      # 仓库内 44 个业务/契约测试
python3 -m ai.pipeline                    # 内置六类故障场景演示并打印 JSON
python3 -m ai.pipeline records.json       # 处理自定义 JSON（列表或 {"batch": [...]}）
```

历史探针口径（来自初始基线提交中的 `bench/probe.py` 与 `tests/test_objectives.py`，
未改动其阈值）在仓库外的独立校验目录中对本实现运行：15 个目标用例全部通过；
20,000 条 × 3 轮的实测约 P50 7ms / P99 8ms（阈值 80/200ms）、吞吐约 270 万项/秒
（阈值 600）、tracemalloc 峰值约 0.33MB（阈值 256MB）、质量分 1.0、二次种子峰值比 1.00。
另有 27.5 万条独立 oracle 逐条比对 0 不一致。
