#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证脚本 - 验证全局状态空间 Schema 修改后的项目功能合格性
Verification Script - Validate Project After Global State Schema Refactoring

验证项目:
1. state_schema.py 模块正确性
2. GLOBAL_STATE_SCHEMA 完整性和一致性
3. QoSAdapter 输出固定字段集
4. generate_training_data.py CSV Schema 固定
5. CSV 所有行结构一致（不依赖第一行）
6. 端到端数据生成流程
7. Decision Transformer 可用性验证

作者: Maritime Communication Research
版本: 1.0.0
日期: 2025-01-12
"""

import sys
import os
import csv
import traceback
from pathlib import Path
from typing import Dict, List, Any

# =============================================================================
# 测试框架
# =============================================================================

class TestResult:
    def __init__(self):
        self.results = []
        self.total = 0
        self.passed = 0
        self.failed = 0
    
    def record(self, name: str, passed: bool, detail: str = ""):
        self.total += 1
        if passed:
            self.passed += 1
            status = "✓ PASS"
        else:
            self.failed += 1
            status = "✗ FAIL"
        self.results.append((name, passed, detail))
        print(f"  {status}: {name}")
        if detail:
            for line in detail.strip().split('\n'):
                print(f"         {line}")
    
    def summary(self):
        print("\n" + "=" * 70)
        print(f"验证结果: {self.passed}/{self.total} 通过, {self.failed} 失败")
        print("=" * 70)
        if self.failed > 0:
            print("\n失败的测试:")
            for name, passed, detail in self.results:
                if not passed:
                    print(f"  ✗ {name}")
                    if detail:
                        print(f"    {detail}")
        return self.failed == 0


results = TestResult()


# =============================================================================
# 测试 1: state_schema.py 模块导入和基础验证
# =============================================================================

print("\n" + "=" * 70)
print("【测试1: state_schema.py 模块导入和基础验证】")
print("-" * 70)

try:
    from state_schema import (
        GLOBAL_STATE_SCHEMA, STATE_DIM, NETWORK_LABELS, QOS_FIELDS,
        ADAPTER_REQUIRED_FIELDS, ADAPTER_DEFAULTS,
        ENV_STATE_FIELDS, DECISION_FIELDS,
        DT_FEATURE_FIELDS, DT_FEATURE_DIM,
        align_row, validate_row, validate_adapter_output,
        get_adapter_defaults, build_global_schema
    )
    results.record("state_schema 模块导入", True)
except Exception as e:
    results.record("state_schema 模块导入", False, str(e))
    print("FATAL: 无法导入 state_schema，终止测试")
    sys.exit(1)


# 1.1 GLOBAL_STATE_SCHEMA 非空且为列表
results.record(
    "GLOBAL_STATE_SCHEMA 是非空列表",
    isinstance(GLOBAL_STATE_SCHEMA, list) and len(GLOBAL_STATE_SCHEMA) > 0,
    f"类型={type(GLOBAL_STATE_SCHEMA).__name__}, 长度={len(GLOBAL_STATE_SCHEMA)}"
)

# 1.2 STATE_DIM 与 Schema 长度一致
results.record(
    "STATE_DIM 与 Schema 长度一致",
    STATE_DIM == len(GLOBAL_STATE_SCHEMA),
    f"STATE_DIM={STATE_DIM}, len(SCHEMA)={len(GLOBAL_STATE_SCHEMA)}"
)

# 1.3 Schema 中无重复字段
has_duplicates = len(GLOBAL_STATE_SCHEMA) != len(set(GLOBAL_STATE_SCHEMA))
if has_duplicates:
    from collections import Counter
    dupes = [k for k, v in Counter(GLOBAL_STATE_SCHEMA).items() if v > 1]
    results.record("Schema 无重复字段", False, f"重复: {dupes}")
else:
    results.record("Schema 无重复字段", True)

# 1.4 所有通信网络都有对应字段
for net in NETWORK_LABELS:
    net_fields = [f for f in GLOBAL_STATE_SCHEMA if f.startswith(f"{net}_")]
    expected_count = len(QOS_FIELDS)
    results.record(
        f"网络 [{net}] 有 {expected_count} 个 QoS 字段",
        len(net_fields) == expected_count,
        f"实际: {len(net_fields)}, 字段: {net_fields}"
    )

# 1.5 ADAPTER_DEFAULTS 包含所有网络
for net in NETWORK_LABELS:
    results.record(
        f"ADAPTER_DEFAULTS 包含 [{net}]",
        net in ADAPTER_DEFAULTS,
        f"可用网络: {list(ADAPTER_DEFAULTS.keys())}"
    )

# 1.6 每个 ADAPTER_DEFAULTS 包含所有必需字段
for net in NETWORK_LABELS:
    defaults = ADAPTER_DEFAULTS.get(net, {})
    missing = set(ADAPTER_REQUIRED_FIELDS.keys()) - set(defaults.keys())
    results.record(
        f"ADAPTER_DEFAULTS[{net}] 字段完整",
        len(missing) == 0,
        f"缺失: {missing}" if missing else ""
    )

# 1.7 build_global_schema() 幂等性
schema_rebuilt = build_global_schema()
results.record(
    "build_global_schema() 幂等性",
    schema_rebuilt == GLOBAL_STATE_SCHEMA,
    f"重建 Schema 长度={len(schema_rebuilt)}"
)


# =============================================================================
# 测试 2: align_row 和 validate_row 工具函数
# =============================================================================

print("\n" + "=" * 70)
print("【测试2: align_row 和 validate_row 工具函数】")
print("-" * 70)

# 2.1 align_row 补全缺失字段
partial_row = {'timestep': 5, 'lat': 30.0, 'action': 2}
aligned = align_row(partial_row)
results.record(
    "align_row 补全缺失字段",
    set(aligned.keys()) == set(GLOBAL_STATE_SCHEMA),
    f"输入 {len(partial_row)} 字段 → 输出 {len(aligned)} 字段"
)

# 2.2 align_row 保留已有值
results.record(
    "align_row 保留已有值",
    aligned['timestep'] == 5 and aligned['lat'] == 30.0 and aligned['action'] == 2
)

# 2.3 align_row 缺失字段填充 0.0
results.record(
    "align_row 缺失字段填充默认值",
    aligned.get('LTE_snr_db') == 0.0 and aligned.get('reward') == 0.0
)

# 2.4 validate_row 对完整行通过
try:
    full_row = {k: 0.0 for k in GLOBAL_STATE_SCHEMA}
    validate_row(full_row, strict=True)
    results.record("validate_row 对完整行通过", True)
except ValueError as e:
    results.record("validate_row 对完整行通过", False, str(e))

# 2.5 validate_row 对不完整行报错
try:
    validate_row({'timestep': 1}, strict=True)
    results.record("validate_row 对不完整行报错", False, "应当抛出 ValueError")
except ValueError:
    results.record("validate_row 对不完整行报错", True)

# 2.6 validate_row 严格模式拒绝多余字段
try:
    extra_row = {k: 0.0 for k in GLOBAL_STATE_SCHEMA}
    extra_row['unknown_field'] = 999
    validate_row(extra_row, strict=True)
    results.record("validate_row 严格模式拒绝多余字段", False, "应当抛出 ValueError")
except ValueError:
    results.record("validate_row 严格模式拒绝多余字段", True)


# =============================================================================
# 测试 3: QoSAdapter 输出固定字段集
# =============================================================================

print("\n" + "=" * 70)
print("【测试3: QoSAdapter 输出固定字段集】")
print("-" * 70)

try:
    from qos_adapter import QoSAdapter
    adapter = QoSAdapter(observation_noise_enabled=False)
    
    test_env = {
        'lat': 30.0, 'lon': 122.0,
        'distance_to_bs_m': 10000,
        'distance_to_shore_m': 10000,
        'sea_douglas': 4, 'sea_hs_m': 1.5,
        'wind_m_s': 10.0, 'speed_kn': 12.0, 'heading_deg': 90.0
    }
    
    qos_all = adapter.get_all_channels_qos(test_env)
    
    # 3.1 返回所有 5 种网络
    results.record(
        "QoSAdapter 返回所有 5 种网络",
        set(qos_all.keys()) == set(NETWORK_LABELS),
        f"返回: {sorted(qos_all.keys())}"
    )
    
    # 3.2 每个网络包含所有必需 QoS 字段
    required = set(ADAPTER_REQUIRED_FIELDS.keys())
    for net in NETWORK_LABELS:
        qos = qos_all.get(net, {})
        actual = set(qos.keys())
        missing = required - actual
        results.record(
            f"QoS[{net}] 包含所有必需字段",
            len(missing) == 0,
            f"缺失: {missing}" if missing else f"字段: {sorted(actual & required)}"
        )
    
    # 3.3 availability 字段统一为数值 (0/1)
    all_numeric_avail = all(
        isinstance(qos_all[net].get('availability'), (int, float))
        for net in NETWORK_LABELS
    )
    results.record(
        "availability 统一为数值 (0/1)",
        all_numeric_avail,
        "; ".join(f"{n}={qos_all[n].get('availability')}" for n in NETWORK_LABELS)
    )
    
    # 3.4 多次调用字段集一致
    qos_all_2 = adapter.get_all_channels_qos(test_env)
    fields_consistent = all(
        set(qos_all[net].keys()) == set(qos_all_2[net].keys())
        for net in NETWORK_LABELS
    )
    results.record("多次调用字段集一致", fields_consistent)
    
    # 3.5 不同环境条件下字段集一致
    far_env = dict(test_env, distance_to_bs_m=200000, distance_to_shore_m=200000)
    qos_far = adapter.get_all_channels_qos(far_env)
    fields_consistent_far = all(
        set(qos_all[net].keys()) == set(qos_far[net].keys())
        for net in NETWORK_LABELS
    )
    results.record(
        "远距离环境下字段集一致",
        fields_consistent_far,
        "近海 vs 远海字段集完全相同"
    )

except Exception as e:
    results.record("QoSAdapter 测试", False, f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# 测试 4: generate_training_data.py 端到端验证
# =============================================================================

print("\n" + "=" * 70)
print("【测试4: generate_training_data.py 端到端验证】")
print("-" * 70)

try:
    from generate_training_data import TrainingDataGenerator
    from reward_function import ServiceType
    from maritime_continuous_simulator import ContinuousSimulator
    
    generator = TrainingDataGenerator(
        service_type=ServiceType.DATA,
        epsilon=0.2,
        observation_noise=False,
        random_seed=42
    )
    
    results.record("TrainingDataGenerator 创建成功", True)
    
    # 4.1 生成小批量数据
    data = generator.generate_multiple_episodes(
        num_episodes=2,
        duration_per_episode_s=60,
        step_s=2.0,
        voyages_per_episode=1
    )
    
    results.record(
        "数据生成成功",
        len(data) > 0,
        f"生成 {len(data)} 条数据"
    )
    
    # 4.2 所有数据点字段集与 GLOBAL_STATE_SCHEMA 一致
    schema_set = set(GLOBAL_STATE_SCHEMA)
    all_match = True
    mismatch_detail = ""
    for i, dp in enumerate(data):
        dp_keys = set(dp.keys())
        if dp_keys != schema_set:
            all_match = False
            extra = dp_keys - schema_set
            missing = schema_set - dp_keys
            mismatch_detail = f"行{i}: 多余={extra}, 缺失={missing}"
            break
    
    results.record(
        "所有数据点字段与 GLOBAL_STATE_SCHEMA 一致",
        all_match,
        mismatch_detail
    )
    
    # 4.3 所有数据点的字段数完全相同
    field_counts = set(len(dp.keys()) for dp in data)
    results.record(
        "所有数据点字段数一致",
        len(field_counts) == 1,
        f"字段数集合: {field_counts}, 期望: {{{STATE_DIM}}}"
    )
    
    # 4.4 保存到CSV并验证
    test_csv = "/tmp/test_schema_validation.csv"
    generator.save_to_csv(data, test_csv)
    
    # 读回 CSV 验证
    with open(test_csv, 'r') as f:
        reader = csv.DictReader(f)
        csv_fieldnames = reader.fieldnames
        csv_rows = list(reader)
    
    results.record(
        "CSV 列名与 GLOBAL_STATE_SCHEMA 一致",
        csv_fieldnames == GLOBAL_STATE_SCHEMA,
        f"CSV列数={len(csv_fieldnames)}, Schema列数={len(GLOBAL_STATE_SCHEMA)}"
    )
    
    # 4.5 CSV 行数与数据一致
    results.record(
        "CSV 行数正确",
        len(csv_rows) == len(data),
        f"CSV行数={len(csv_rows)}, 数据行数={len(data)}"
    )
    
    # 4.6 CSV 每行字段数一致
    csv_field_counts = set(len(row.keys()) for row in csv_rows)
    results.record(
        "CSV 每行字段数一致",
        len(csv_field_counts) == 1,
        f"字段数集合: {csv_field_counts}"
    )
    
    # 4.7 CSV 没有空值（所有字段都有值）
    empty_cells = 0
    for i, row in enumerate(csv_rows):
        for key in GLOBAL_STATE_SCHEMA:
            if row.get(key, '') == '':
                empty_cells += 1
    results.record(
        "CSV 无空白单元格",
        empty_cells == 0,
        f"空白单元格数: {empty_cells}" if empty_cells else ""
    )
    
    # 清理
    os.remove(test_csv)

except Exception as e:
    results.record("generate_training_data 端到端测试", False, 
                   f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# 测试 5: 跨 episode 一致性验证
# =============================================================================

print("\n" + "=" * 70)
print("【测试5: 跨 episode 一致性验证】")
print("-" * 70)

try:
    # 用不同种子生成多个 episode
    gen1 = TrainingDataGenerator(service_type=ServiceType.DATA, epsilon=0.5,
                                 observation_noise=False, random_seed=100)
    gen2 = TrainingDataGenerator(service_type=ServiceType.VIDEO, epsilon=0.1,
                                 observation_noise=True, random_seed=200)
    
    data1 = gen1.generate_multiple_episodes(1, 30, 2.0, 1)
    data2 = gen2.generate_multiple_episodes(1, 30, 2.0, 1)
    
    # 5.1 不同配置生成的数据字段集一致
    if data1 and data2:
        fields1 = set(data1[0].keys())
        fields2 = set(data2[0].keys())
        results.record(
            "不同配置生成的数据字段集一致",
            fields1 == fields2,
            f"配置1字段数={len(fields1)}, 配置2字段数={len(fields2)}"
        )
    else:
        results.record("不同配置生成的数据字段集一致", False, "数据为空")
    
    # 5.2 数据不全是0（实际有物理意义的值）
    if data1:
        non_zero_fields = set()
        for dp in data1:
            for k, v in dp.items():
                if isinstance(v, (int, float)) and v != 0.0:
                    non_zero_fields.add(k)
        # 至少应有 lat, lon, speed_kn 等非零
        results.record(
            "数据包含非零物理值",
            len(non_zero_fields) > 5,
            f"非零字段数: {len(non_zero_fields)}"
        )

except Exception as e:
    results.record("跨 episode 一致性验证", False, f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# 测试 6: Decision Transformer 可用性验证
# =============================================================================

print("\n" + "=" * 70)
print("【测试6: Decision Transformer 可用性验证】")
print("-" * 70)

try:
    # 6.1 DT 特征维度已定义
    results.record(
        "DT 特征维度已定义",
        DT_FEATURE_DIM > 0,
        f"DT_FEATURE_DIM = {DT_FEATURE_DIM}"
    )
    
    # 6.2 DT 特征字段都是数值类通信字段
    all_numeric_fields = all(
        any(net in f for net in NETWORK_LABELS)
        for f in DT_FEATURE_FIELDS
    )
    results.record(
        "DT 特征字段都是通信相关",
        all_numeric_fields,
        f"字段: {DT_FEATURE_FIELDS[:5]}..."
    )
    
    # 6.3 从生成数据中提取DT输入，验证维度一致
    if data1:
        dt_dims = set()
        for dp in data1:
            dt_vec = [float(dp.get(f, 0.0)) for f in DT_FEATURE_FIELDS]
            dt_dims.add(len(dt_vec))
        
        results.record(
            "DT 输入向量维度一致",
            len(dt_dims) == 1 and DT_FEATURE_DIM in dt_dims,
            f"维度集合: {dt_dims}, 期望: {DT_FEATURE_DIM}"
        )
    
    # 6.4 所有DT特征值都是有限数值
    if data1:
        import math
        all_finite = True
        for dp in data1:
            for f in DT_FEATURE_FIELDS:
                v = dp.get(f, 0.0)
                if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
                    all_finite = False
                    break
        results.record("DT 特征值全部有限", all_finite)

except Exception as e:
    results.record("DT 可用性验证", False, f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# 测试 7: maritime_continuous_simulator.py ChannelOrchestrator 兼容性
# =============================================================================

print("\n" + "=" * 70)
print("【测试7: ChannelOrchestrator 兼容性】")
print("-" * 70)

try:
    from maritime_continuous_simulator import (
        ContinuousSimulator, ChannelOrchestrator, build_channel_adapters
    )
    
    adapters = build_channel_adapters()
    orch = ChannelOrchestrator(adapters)
    sim = ContinuousSimulator(step_s=2.0, seed=42, max_voyages=1)
    
    # 运行几步
    rows = []
    for i in range(5):
        obs = sim.step()
        row = orch.step(obs)
        rows.append(row)
    
    # 7.1 所有行字段集一致
    if rows:
        first_keys = set(rows[0].keys())
        all_consistent = all(set(r.keys()) == first_keys for r in rows)
        results.record(
            "Orchestrator 输出字段集一致",
            all_consistent,
            f"字段数: {len(first_keys)}"
        )
    
    # 7.2 行包含各通道前缀字段
    if rows:
        has_lte = any(k.startswith("LTE_") for k in rows[0].keys())
        has_sat = any(k.startswith("SAT_") for k in rows[0].keys())
        results.record(
            "Orchestrator 输出包含通道前缀字段",
            has_lte and has_sat,
            f"LTE={has_lte}, SAT={has_sat}"
        )

except Exception as e:
    results.record("ChannelOrchestrator 兼容性", False, f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# 测试 8: 奖励函数兼容性（与新的 availability 格式）
# =============================================================================

print("\n" + "=" * 70)
print("【测试8: 奖励函数与新 Schema 兼容性】")
print("-" * 70)

try:
    from reward_function import RewardCalculator, ServiceType
    
    calc = RewardCalculator(service_type=ServiceType.DATA)
    
    # 8.1 数值 availability 兼容
    qos_avail_1 = {
        'snr_db': 15.0, 'throughput_mbps': 10.0,
        'latency_ms': 50.0, 'packet_loss_rate': 0.01,
        'availability': 1  # 新格式: 数值 1
    }
    qos_avail_0 = {
        'snr_db': 15.0, 'throughput_mbps': 10.0,
        'latency_ms': 50.0, 'packet_loss_rate': 0.01,
        'availability': 0  # 新格式: 数值 0
    }
    
    reward_1 = calc.calculate_reward(qos_avail_1)
    reward_0 = calc.calculate_reward(qos_avail_0)
    
    results.record(
        "availability=1 产生正奖励",
        reward_1 > 0,
        f"reward = {reward_1:.3f}"
    )
    results.record(
        "availability=0 产生 -1 奖励",
        reward_0 == -1.0,
        f"reward = {reward_0:.3f}"
    )

except Exception as e:
    results.record("奖励函数兼容性", False, f"异常: {e}\n{traceback.format_exc()}")


# =============================================================================
# (总结在文件末尾)


# =============================================================================
# 测试 9: export_training_csv 模块验证
# =============================================================================

print("\n" + "=" * 70)
print("【测试9: export_training_csv 训练数据导出模块】")
print("-" * 70)

try:
    from export_training_csv import (
        TRAINING_SCHEMA, TRAINING_DIM, EXCLUDED_FIELDS, EXCLUDED_PATTERNS,
        clean_value, clamp_field, clean_row, build_training_schema,
        generate_training_csv, CLAMP_DEFAULTS
    )

    results.record("export_training_csv 模块导入", True)

    # 9.1 TRAINING_SCHEMA 不含排除字段
    has_excluded = any(f in TRAINING_SCHEMA for f in EXCLUDED_FIELDS)
    results.record(
        "TRAINING_SCHEMA 不含 phase/selected_network/episode/timestep",
        not has_excluded,
        f"维度: {TRAINING_DIM}"
    )

    # 9.2 TRAINING_SCHEMA 不含 *_raw 或 *_ber 模式
    has_raw = any(any(p in f for p in EXCLUDED_PATTERNS) for f in TRAINING_SCHEMA)
    results.record("TRAINING_SCHEMA 不含 *_raw/*_ber 字段", not has_raw)

    # 9.3 所有 TRAINING_SCHEMA 字段都来自 GLOBAL_STATE_SCHEMA
    all_from_global = all(f in GLOBAL_STATE_SCHEMA for f in TRAINING_SCHEMA)
    results.record("TRAINING_SCHEMA 是 GLOBAL_STATE_SCHEMA 的子集", all_from_global)

    # 9.4 clean_value 类型转换正确
    results.record("clean_value(True) == 1.0", clean_value(True) == 1.0)
    results.record("clean_value(False) == 0.0", clean_value(False) == 0.0)
    results.record("clean_value(None) == 0.0", clean_value(None) == 0.0)
    results.record("clean_value('3.14') == 3.14", clean_value('3.14') == 3.14)
    results.record("clean_value(float('inf')) == 0.0", clean_value(float('inf')) == 0.0)
    results.record("clean_value(float('nan')) == 0.0", clean_value(float('nan')) == 0.0)

    # 9.5 clamp_field 截断极端延迟
    max_lat = CLAMP_DEFAULTS['latency_ms']['max']
    results.record(
        f"clamp_field 截断 latency > {max_lat}",
        clamp_field('LTE_latency_ms', 1e6) == max_lat
    )
    results.record(
        "clamp_field 不截断正常 latency",
        clamp_field('LTE_latency_ms', 50.0) == 50.0
    )

    # 9.6 clean_row 输出纯 float, 字段数正确
    test_raw = {k: 0 for k in GLOBAL_STATE_SCHEMA}
    test_raw['phase'] = 'DEPARTING'
    test_raw['selected_network'] = 'LTE'
    test_raw['LTE_availability'] = True
    test_raw['SAT_GEO_latency_ms'] = 1e6
    cleaned = clean_row(test_raw)
    results.record(
        "clean_row 输出字段数 == TRAINING_DIM",
        len(cleaned) == TRAINING_DIM,
        f"实际: {len(cleaned)}, 期望: {TRAINING_DIM}"
    )
    results.record(
        "clean_row availability 为 float 0.0/1.0",
        cleaned.get('LTE_availability') == 1.0 and isinstance(cleaned.get('LTE_availability'), float)
    )
    results.record(
        f"clean_row latency 截断到 {max_lat}",
        cleaned.get('SAT_GEO_latency_ms') == max_lat
    )
    all_float = all(isinstance(v, (int, float)) for v in cleaned.values())
    results.record("clean_row 所有值为数值类型", all_float)

    # 9.7 端到端: 生成训练 CSV 并验证
    import csv as csv_mod
    import os
    test_csv_path = "/tmp/test_training_export.csv"
    generate_training_csv(
        output_path=test_csv_path,
        num_episodes=1, duration_per_episode_s=20, step_s=2.0,
        observation_noise=False, random_seed=99, verbose=False,
    )
    with open(test_csv_path) as f:
        reader = csv_mod.DictReader(f)
        csv_fields = reader.fieldnames
        csv_rows = list(reader)

    results.record(
        "训练 CSV 字段与 TRAINING_SCHEMA 一致",
        csv_fields == TRAINING_SCHEMA,
        f"CSV 列数={len(csv_fields)}, Schema={TRAINING_DIM}"
    )

    # 所有值可 float()
    all_parseable = True
    for row in csv_rows:
        for k, v in row.items():
            try:
                float(v)
            except:
                all_parseable = False
                break
    results.record("训练 CSV 所有值可解析为 float", all_parseable)

    # 无 _raw/_ber/phase/selected_network 列
    no_bad_cols = not any(
        '_raw' in f or '_ber' in f or f == 'phase' or f == 'selected_network'
        for f in csv_fields
    )
    results.record("训练 CSV 无 *_raw/*_ber/phase/selected_network 列", no_bad_cols)

    os.remove(test_csv_path)

except Exception as e:
    results.record("export_training_csv 模块测试", False, f"异常: {e}\n{traceback.format_exc()}")


# 更新总结
all_passed = results.summary()

if all_passed:
    print("\n✓ 所有验证测试通过！")
    sys.exit(0)
else:
    print(f"\n✗ {results.failed} 个测试失败")
    sys.exit(1)
