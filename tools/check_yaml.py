#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
little 仓库 Clash/mihomo 配置只读一致性检查。

只做静态检查，不修改任何 yaml 文件，也不连接代理核心。
用法：
    pip install pyyaml
    python tools/check_yaml.py [yaml 目录]      # 默认 ./yaml

退出码：
    0 = 没有 ERROR（可能有 WARN）
    1 = 存在 ERROR
    2 = 依赖缺失 / 目录不存在

检查项：
    E1  YAML 解析失败
    E2  同一映射内重复键
    E3  proxy-group 重名
    E4  完全重复的 rule 行
    E5  同一 rule-set 被多次引用但目标组不同（后者永不生效）
    E6  rule 指向不存在的组
    E7  rule 引用未定义的 rule-provider
    E8  proxy-group 的 proxies 引用了不存在的组/节点
    W1  rule-provider 已定义但从未被 rule 使用
    W2  控制面/DNS 暴露风险（secret、external-controller、listen、allow-lan）
    W3  fake-ip-range 落在公网或非常规网段
    W4  dns.ipv6 与顶层 ipv6 互相矛盾
    W5  同一 rule-set 在多份配置间行为不一致（跨文件）
    W6  CRLF 行尾
    W7  顶层 section 与其它配置不一致
"""

import sys
import os
import glob
import collections

try:
    import yaml
except ImportError:
    sys.stderr.write("需要 PyYAML：pip install pyyaml\n")
    sys.exit(2)

BUILTIN_TARGETS = {"DIRECT", "REJECT", "REJECT-DROP", "PASS", "COMPATIBLE", "直连", "拒绝"}
WEAK_SECRETS = {"", "123456", "password", "clash", "admin", "secret"}
RESERVED_FAKEIP_PREFIX = ("198.18.", "198.19.")
EXPOSED_HOSTS = {"0.0.0.0", "::", "*"}


class Issue(object):
    def __init__(self, level, code, path, message):
        self.level = level
        self.code = code
        self.path = path
        self.message = message

    def __str__(self):
        return "[%s] %-4s %-28s %s" % (self.level, self.code, os.path.basename(self.path), self.message)


class DuplicateKeyLoader(yaml.SafeLoader):
    """在标准 SafeLoader 上记录重复键，并保留 << 合并语义。"""

    def __init__(self, stream):
        yaml.SafeLoader.__init__(self, stream)
        self.duplicate_keys = []


def _construct_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            loader.duplicate_keys.append((key, key_node.start_mark.line + 1))
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


DuplicateKeyLoader.construct_mapping = _construct_mapping


def load_config(path):
    with open(path, "rb") as fp:
        raw = fp.read()
    loader = DuplicateKeyLoader(raw)
    try:
        data = loader.get_single_data()
    finally:
        loader.dispose()
    return data, loader.duplicate_keys, raw


def split_rule(rule):
    return [part.strip() for part in str(rule).split(",")]


def check_file(path):
    issues = []
    try:
        data, dup_keys, raw = load_config(path)
    except Exception as exc:
        issues.append(Issue("ERROR", "E1", path, "解析失败：%s" % exc))
        return issues, None

    if not isinstance(data, dict):
        issues.append(Issue("ERROR", "E1", path, "顶层结构不是映射"))
        return issues, None

    if b"\r\n" in raw:
        issues.append(Issue("WARN", "W6", path, "文件使用 CRLF 行尾，Linux 侧工具取值可能带上 \\r"))

    for key, line in dup_keys:
        issues.append(Issue("ERROR", "E2", path, "第 %d 行重复键：%s" % (line, key)))

    groups = data.get("proxy-groups") or []
    providers = data.get("proxy-providers") or {}
    rule_providers = data.get("rule-providers") or {}
    rules = data.get("rules") or []

    # E3 group 重名
    group_names = [g.get("name") for g in groups if isinstance(g, dict)]
    for name, count in collections.Counter(group_names).items():
        if count > 1:
            issues.append(Issue("ERROR", "E3", path, "proxy-group 重名 %s（%d 次）" % (name, count)))
    name_set = set(n for n in group_names if n)
    provider_set = set(providers)

    # E4 完全重复的 rule
    for rule, count in collections.Counter(str(r) for r in rules).items():
        if count > 1:
            issues.append(Issue("ERROR", "E4", path, "rule 重复 %d 次：%s" % (count, rule)))

    # E5 同一 rule-set 多次引用 + 目标不同
    rule_set_targets = collections.defaultdict(set)
    rule_set_lines = collections.defaultdict(list)
    for index, rule in enumerate(rules, 1):
        parts = split_rule(rule)
        if not parts:
            continue
        if parts[0] == "RULE-SET" and len(parts) >= 3:
            rule_set_targets[parts[1]].add(parts[2])
            rule_set_lines[parts[1]].append(index)
        if parts[0] == "MATCH" and len(parts) >= 2:
            rule_set_targets["__MATCH__"].add(parts[1])
    for name, targets in rule_set_targets.items():
        if name != "__MATCH__" and len(targets) > 1:
            issues.append(Issue(
                "ERROR", "E5", path,
                "rule-set %s 被指向多个组 %s（第 %s 条 rule），只有第一条生效" % (
                    name, sorted(targets), rule_set_lines[name])))

    # E6 / E7
    used_rule_sets = set()
    for index, rule in enumerate(rules, 1):
        parts = split_rule(rule)
        if not parts:
            continue
        kind = parts[0]
        if kind == "RULE-SET" and len(parts) >= 3:
            used_rule_sets.add(parts[1])
            if parts[1] not in rule_providers:
                issues.append(Issue("ERROR", "E7", path,
                                    "第 %d 条 rule 引用未定义的 rule-provider：%s" % (index, parts[1])))
            target = parts[2]
        elif kind == "MATCH" and len(parts) >= 2:
            target = parts[1]
        else:
            continue
        if target not in name_set and target not in BUILTIN_TARGETS:
            issues.append(Issue("ERROR", "E6", path,
                                "第 %d 条 rule 指向不存在的组：%s" % (index, target)))

    # E8 group 内部引用
    for group in groups:
        if not isinstance(group, dict):
            continue
        for member in group.get("proxies") or []:
            if member in name_set or member in provider_set or member in BUILTIN_TARGETS:
                continue
            if str(member).lower() in ("direct", "reject"):
                continue
            issues.append(Issue("ERROR", "E8", path,
                                "组 %s 引用了不存在的节点/组：%s" % (group.get("name"), member)))

    # W1 未被使用的 rule-provider
    for name in sorted(set(rule_providers) - used_rule_sets):
        issues.append(Issue("WARN", "W1", path, "rule-provider 已定义但未使用：%s" % name))

    # W2 暴露面
    secret = str(data.get("secret", "") or "")
    controller = str(data.get("external-controller", "") or "")
    if secret.lower() in WEAK_SECRETS:
        issues.append(Issue("WARN", "W2", path, "secret 为空或弱口令：%r" % secret))
    if controller:
        host = controller.rsplit(":", 1)[0]
        if host in EXPOSED_HOSTS:
            issues.append(Issue("WARN", "W2", path,
                                "external-controller 监听 %s，同网段可直达控制面" % controller))
    if data.get("allow-lan") is True:
        issues.append(Issue("WARN", "W2", path, "allow-lan: true，结合控制面暴露风险更高"))
    dns = data.get("dns") or {}
    if isinstance(dns, dict):
        listen = str(dns.get("listen", "") or "")
        if listen and listen.rsplit(":", 1)[0] in EXPOSED_HOSTS:
            issues.append(Issue("WARN", "W2", path, "dns.listen 为 %s，构成开放解析器" % listen))

    # W3 fake-ip-range
    fake_range = str(dns.get("fake-ip-range", "") if isinstance(dns, dict) else "")
    if fake_range and not fake_range.startswith(RESERVED_FAKEIP_PREFIX):
        issues.append(Issue("WARN", "W3", path,
                            "fake-ip-range=%s 不在 198.18.0.0/15 保留段内，可能劫持真实公网 IP" % fake_range))

    # W4 ipv6 矛盾
    if isinstance(dns, dict) and dns.get("ipv6") is True and data.get("ipv6") is False:
        issues.append(Issue("WARN", "W4", path, "dns.ipv6=true 但顶层 ipv6=false，语义矛盾"))

    return issues, data


def main(argv):
    target = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "yaml")
    target = os.path.abspath(target)
    if not os.path.isdir(target):
        sys.stderr.write("目录不存在：%s\n" % target)
        return 2

    files = sorted(glob.glob(os.path.join(target, "*.yaml")))
    if not files:
        sys.stderr.write("未找到 yaml 文件：%s\n" % target)
        return 2

    all_issues = []
    datasets = {}
    for path in files:
        issues, data = check_file(path)
        all_issues.extend(issues)
        if data is not None:
            datasets[path] = data

    # W5 跨文件：同一 rule-set 的目标组不一致
    per_file_targets = {}
    for path, data in datasets.items():
        mapping = collections.defaultdict(set)
        for rule in data.get("rules") or []:
            parts = split_rule(rule)
            if parts and parts[0] == "RULE-SET" and len(parts) >= 3:
                mapping[parts[1]].add(parts[2])
        per_file_targets[path] = mapping
    for name in set().union(*[set(m) for m in per_file_targets.values()]) if per_file_targets else set():
        seen = {}
        for path, mapping in per_file_targets.items():
            for target in mapping.get(name, ()):  # 同一文件多目标已由 E5 覆盖
                seen.setdefault(target, []).append(os.path.basename(path))
        if len(seen) > 1:
            detail = "; ".join("%s <- %s" % (t, ",".join(f)) for t, f in sorted(seen.items()))
            all_issues.append(Issue("WARN", "W5", files[0],
                                    "rule-set %s 在不同配置里指向不同组：%s" % (name, detail)))

    # W7 顶层 section 差异
    key_sets = dict((path, set(d.keys())) for path, d in datasets.items())
    union = set().union(*key_sets.values()) if key_sets else set()
    for path, keys in key_sets.items():
        missing = union - keys
        if missing:
            all_issues.append(Issue("WARN", "W7", path,
                                    "缺少其它配置共有的顶层 section：%s" % ",".join(sorted(missing))))

    order = {"ERROR": 0, "WARN": 1}
    all_issues.sort(key=lambda i: (order.get(i.level, 9), i.path, i.code))
    for issue in all_issues:
        print(issue)

    errors = sum(1 for i in all_issues if i.level == "ERROR")
    warns = sum(1 for i in all_issues if i.level == "WARN")
    print("\n检查 %d 个文件：ERROR %d / WARN %d" % (len(files), errors, warns))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
