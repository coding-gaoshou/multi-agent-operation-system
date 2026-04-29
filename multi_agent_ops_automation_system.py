#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多 Agent 协同运营自动化系统：单文件可运行版本

功能闭环：
1. 接收运营目标
2. Planner Agent 拆解任务
3. 多个专业 Agent 并行/串行协作
4. Tool Registry 执行外部动作（本版默认 dry-run，不真实发送）
5. QA Agent 质检与风险提示
6. Report Agent 输出运营方案、执行记录与复盘报告
7. JSONL 事件日志 + JSON 状态持久化

运行示例：
python multi_agent_ops_automation_system.py --goal "为Python课程设计一次拉新活动，目标是7天内获取200个试听报名" --brand "编程启蒙课" --audience "大学新生" --budget 3000

查看输出：
./runs/<run_id>/report.md
./runs/<run_id>/state.json
./runs/<run_id>/events.jsonl

说明：
- 本代码只使用 Python 标准库。
- 默认所有外部动作都是模拟执行，避免误发邮件、误发布内容。
- 后续可在 ToolRegistry 中接入企业微信、飞书、邮件、CRM、广告平台、数据库、大模型 API 等。
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime as dt
import enum
import hashlib
import json
import os
import random
import re
import textwrap
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


# =========================
# 基础工具
# =========================


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def short_id(prefix: str = "run") -> str:
    return f"{prefix}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def asdict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    return obj


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def clamp_text(text: str, max_len: int = 500) -> str:
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# =========================
# 数据模型
# =========================


class TaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class Priority(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class OperationInput:
    goal: str
    brand: str = "默认品牌"
    audience: str = "泛用户"
    budget: float = 0.0
    channels: List[str] = field(default_factory=lambda: ["公众号", "社群", "邮件"])
    duration_days: int = 7
    dry_run: bool = True


@dataclass
class AgentMessage:
    sender: str
    receiver: str
    content: str
    timestamp: str = field(default_factory=now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    agent: str
    success: bool
    summary: str
    artifacts: Dict[str, Any] = field(default_factory=dict)
    messages: List[AgentMessage] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    error: Optional[str] = None
    started_at: str = field(default_factory=now_iso)
    finished_at: str = field(default_factory=now_iso)


@dataclass
class Task:
    id: str
    title: str
    description: str
    owner_agent: str
    priority: Priority = Priority.MEDIUM
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    result_key: Optional[str] = None
    attempts: int = 0
    max_attempts: int = 2
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    error: Optional[str] = None


@dataclass
class OperationContext:
    run_id: str
    op_input: OperationInput
    run_dir: Path
    tasks: Dict[str, Task] = field(default_factory=dict)
    messages: List[AgentMessage] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    risks: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def to_jsonable(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "op_input": asdict(self.op_input),
            "tasks": {k: asdict(v) for k, v in self.tasks.items()},
            "messages": [asdict(m) for m in self.messages],
            "artifacts": self.artifacts,
            "risks": self.risks,
            "metrics": self.metrics,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# =========================
# 日志与持久化
# =========================


class EventLogger:
    def __init__(self, run_dir: Path) -> None:
        ensure_dir(run_dir)
        self.path = run_dir / "events.jsonl"

    def log(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "timestamp": now_iso(),
            "event_type": event_type,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class StateStore:
    def __init__(self, run_dir: Path) -> None:
        ensure_dir(run_dir)
        self.path = run_dir / "state.json"

    def save(self, context: OperationContext) -> None:
        context.updated_at = now_iso()
        write_json(self.path, context.to_jsonable())


# =========================
# 模拟工具层：后续可替换真实 API
# =========================


@dataclass
class ToolCallResult:
    tool: str
    success: bool
    output: Dict[str, Any]
    error: Optional[str] = None


class ToolRegistry:
    def __init__(self, dry_run: bool = True, seed: int = 42) -> None:
        self.dry_run = dry_run
        self.random = random.Random(seed)
        self._tools: Dict[str, Callable[..., ToolCallResult]] = {}
        self.register("publish_post", self.publish_post)
        self.register("send_email", self.send_email)
        self.register("create_crm_task", self.create_crm_task)
        self.register("fetch_mock_metrics", self.fetch_mock_metrics)
        self.register("create_ad_plan", self.create_ad_plan)

    def register(self, name: str, func: Callable[..., ToolCallResult]) -> None:
        self._tools[name] = func

    def call(self, name: str, **kwargs: Any) -> ToolCallResult:
        if name not in self._tools:
            return ToolCallResult(name, False, {}, error=f"未知工具：{name}")
        return self._tools[name](**kwargs)

    def publish_post(self, channel: str, title: str, body: str, schedule_time: Optional[str] = None) -> ToolCallResult:
        post_id = f"post_{stable_hash(channel + title + body)}"
        return ToolCallResult(
            tool="publish_post",
            success=True,
            output={
                "dry_run": self.dry_run,
                "post_id": post_id,
                "channel": channel,
                "title": title,
                "body_preview": clamp_text(body, 120),
                "schedule_time": schedule_time or "立即发布",
                "status": "simulated" if self.dry_run else "published",
            },
        )

    def send_email(self, segment: str, subject: str, body: str) -> ToolCallResult:
        mail_id = f"mail_{stable_hash(segment + subject + body)}"
        estimated_recipients = self.random.randint(300, 2500)
        return ToolCallResult(
            tool="send_email",
            success=True,
            output={
                "dry_run": self.dry_run,
                "mail_id": mail_id,
                "segment": segment,
                "subject": subject,
                "body_preview": clamp_text(body, 120),
                "estimated_recipients": estimated_recipients,
                "status": "simulated" if self.dry_run else "sent",
            },
        )

    def create_crm_task(self, title: str, owner: str, due_in_days: int, notes: str) -> ToolCallResult:
        task_id = f"crm_{stable_hash(title + owner + notes)}"
        return ToolCallResult(
            tool="create_crm_task",
            success=True,
            output={
                "dry_run": self.dry_run,
                "task_id": task_id,
                "title": title,
                "owner": owner,
                "due_in_days": due_in_days,
                "notes": notes,
                "status": "simulated" if self.dry_run else "created",
            },
        )

    def fetch_mock_metrics(self, channels: List[str]) -> ToolCallResult:
        metrics = {}
        for ch in channels:
            impressions = self.random.randint(3000, 50000)
            click_rate = round(self.random.uniform(0.015, 0.12), 4)
            conversion_rate = round(self.random.uniform(0.02, 0.18), 4)
            clicks = int(impressions * click_rate)
            conversions = int(clicks * conversion_rate)
            metrics[ch] = {
                "impressions": impressions,
                "click_rate": click_rate,
                "clicks": clicks,
                "conversion_rate": conversion_rate,
                "conversions": conversions,
            }
        return ToolCallResult("fetch_mock_metrics", True, {"metrics": metrics})

    def create_ad_plan(self, budget: float, channels: List[str], duration_days: int) -> ToolCallResult:
        if budget <= 0:
            allocation = {ch: 0 for ch in channels}
        else:
            weights = [self.random.uniform(0.8, 1.2) for _ in channels]
            total = sum(weights)
            allocation = {ch: round(budget * w / total, 2) for ch, w in zip(channels, weights)}
        return ToolCallResult(
            "create_ad_plan",
            True,
            {
                "budget": budget,
                "duration_days": duration_days,
                "allocation": allocation,
                "daily_budget": round(budget / max(duration_days, 1), 2),
            },
        )


# =========================
# Agent 基类
# =========================


class BaseAgent:
    name: str = "BaseAgent"
    role: str = "通用 Agent"

    def __init__(self, tools: ToolRegistry, logger: EventLogger) -> None:
        self.tools = tools
        self.logger = logger

    async def run(self, context: OperationContext, task: Task) -> AgentResult:
        started = now_iso()
        self.logger.log("agent_started", {"agent": self.name, "task_id": task.id, "task": task.title})
        try:
            result = await self._run(context, task)
            result.started_at = started
            result.finished_at = now_iso()
            self.logger.log(
                "agent_finished",
                {
                    "agent": self.name,
                    "task_id": task.id,
                    "success": result.success,
                    "summary": result.summary,
                    "risks": result.risks,
                },
            )
            return result
        except Exception as exc:
            err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.logger.log(
                "agent_failed",
                {
                    "agent": self.name,
                    "task_id": task.id,
                    "error": err,
                    "traceback": traceback.format_exc(),
                },
            )
            return AgentResult(
                agent=self.name,
                success=False,
                summary=f"{self.name} 执行失败",
                error=err,
                started_at=started,
                finished_at=now_iso(),
            )

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        raise NotImplementedError

    def message(self, receiver: str, content: str, **metadata: Any) -> AgentMessage:
        return AgentMessage(sender=self.name, receiver=receiver, content=content, metadata=metadata)


# =========================
# 具体 Agent
# =========================


class PlannerAgent(BaseAgent):
    name = "PlannerAgent"
    role = "运营目标拆解与任务编排"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        goal_lower = op.goal.lower()

        if any(k in goal_lower for k in ["拉新", "报名", "增长", "获客", "试听", "lead", "signup"]):
            scenario = "获客/拉新"
        elif any(k in goal_lower for k in ["留存", "复购", "召回", "流失"]):
            scenario = "留存/召回"
        elif any(k in goal_lower for k in ["竞品", "监控", "舆情"]):
            scenario = "监控/洞察"
        else:
            scenario = "通用运营"

        plan = {
            "scenario": scenario,
            "objective": op.goal,
            "brand": op.brand,
            "audience": op.audience,
            "channels": op.channels,
            "duration_days": op.duration_days,
            "budget": op.budget,
            "stages": [
                {"name": "用户与卖点分析", "owner": "MarketAnalystAgent"},
                {"name": "内容资产生产", "owner": "ContentAgent"},
                {"name": "预算与指标估算", "owner": "DataAgent"},
                {"name": "模拟执行与动作落库", "owner": "ExecutionAgent"},
                {"name": "合规与质量检查", "owner": "QAAgent"},
                {"name": "复盘报告生成", "owner": "ReportAgent"},
            ],
        }

        messages = [
            self.message("MarketAnalystAgent", "请基于目标用户输出分层、痛点、核心卖点与渠道建议。"),
            self.message("ContentAgent", "请基于分析结果生成多渠道运营内容。"),
            self.message("DataAgent", "请估算预算、漏斗指标和复盘口径。"),
            self.message("ExecutionAgent", "请根据内容与投放计划执行 dry-run，并记录工具调用结果。"),
            self.message("QAAgent", "请检查内容风险、指标风险和执行风险。"),
            self.message("ReportAgent", "请汇总完整报告。"),
        ]

        return AgentResult(
            agent=self.name,
            success=True,
            summary=f"已完成任务拆解，场景判断为：{scenario}",
            artifacts={"plan": plan},
            messages=messages,
        )


class MarketAnalystAgent(BaseAgent):
    name = "MarketAnalystAgent"
    role = "用户洞察、渠道策略与卖点提炼"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        plan = context.artifacts.get("plan", {})
        scenario = plan.get("scenario", "通用运营")

        audience_segments = [
            {
                "segment": "高意向用户",
                "profile": f"已经了解{op.brand}或主动搜索相关服务的{op.audience}",
                "pain_points": ["决策时间短", "关注价格与可信度", "需要明确收益"],
                "message_angle": "降低试错成本，突出即时价值与真实案例",
            },
            {
                "segment": "观望用户",
                "profile": f"对主题有兴趣但尚未形成强需求的{op.audience}",
                "pain_points": ["需求不紧迫", "信息过载", "缺少行动理由"],
                "message_angle": "用场景化问题唤醒需求，提供低门槛体验",
            },
            {
                "segment": "转介绍用户",
                "profile": f"来自老用户、同学、朋友推荐的{op.audience}",
                "pain_points": ["信任门槛较低", "需要明确报名路径", "受推荐激励影响"],
                "message_angle": "强调推荐权益、社交证明和流程简化",
            },
        ]

        value_props = [
            f"围绕{op.audience}的真实使用场景设计内容",
            "降低首次参与门槛",
            "给出明确行动路径和截止时间",
            "用案例、数据或样例增强可信度",
        ]

        channel_strategy = []
        for ch in op.channels:
            if "邮件" in ch:
                purpose = "触达已有线索，适合承载详细信息和报名链接"
            elif "社群" in ch or "群" in ch:
                purpose = "制造互动与提醒，适合短文案、多轮触达"
            elif "公众号" in ch or "内容" in ch:
                purpose = "承载完整介绍与案例，适合做转发入口"
            elif "广告" in ch:
                purpose = "放大曝光，适合测试不同卖点素材"
            else:
                purpose = "补充触达渠道，需结合用户活跃场景"
            channel_strategy.append({"channel": ch, "purpose": purpose})

        risks = []
        if op.budget <= 0:
            risks.append("预算为 0，系统将只生成自然流量和私域触达方案。")
        if op.duration_days <= 3:
            risks.append("周期较短，需要降低素材复杂度并提高触达频次。")

        artifacts = {
            "market_analysis": {
                "scenario": scenario,
                "audience_segments": audience_segments,
                "value_props": value_props,
                "channel_strategy": channel_strategy,
                "positioning_sentence": f"面向{op.audience}，用低门槛体验帮助用户快速理解{op.brand}的实际价值。",
            }
        }

        return AgentResult(
            agent=self.name,
            success=True,
            summary="已完成用户分层、卖点提炼和渠道策略。",
            artifacts=artifacts,
            risks=risks,
            messages=[self.message("ContentAgent", "用户分层和渠道策略已完成，请据此生成内容资产。")],
        )


class ContentAgent(BaseAgent):
    name = "ContentAgent"
    role = "运营内容生成"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        analysis = context.artifacts.get("market_analysis", {})
        positioning = analysis.get("positioning_sentence", f"面向{op.audience}提供清晰价值")
        value_props = analysis.get("value_props", [])

        core_bullets = "\n".join([f"- {x}" for x in value_props]) or "- 明确价值\n- 降低门槛\n- 简化路径"
        cta = f"点击报名/咨询，参与 {op.duration_days} 天限时活动"

        content_assets = {
            "landing_page": {
                "title": f"{op.brand}｜{op.audience}专属体验活动",
                "hero": positioning,
                "body": f"本次活动目标：{op.goal}\n\n核心价值：\n{core_bullets}\n\n适合人群：{op.audience}\n\n行动方式：{cta}",
                "cta": cta,
            },
            "wechat_post": {
                "title": f"给{op.audience}的一次低门槛体验机会",
                "body": textwrap.dedent(
                    f"""
                    你是否也遇到过：想开始，但不知道从哪里入手；看了很多资料，却缺少可执行路径。

                    {op.brand} 本次面向 {op.audience} 开放体验活动，重点不是堆砌概念，而是帮助你在短时间内看清：
                    1. 这件事是否适合你；
                    2. 你该如何开始；
                    3. 后续如何持续推进。

                    本次活动周期：{op.duration_days} 天。
                    {cta}。
                    """
                ).strip(),
            },
            "community_messages": [
                f"【提醒】{op.brand} 面向 {op.audience} 的体验活动已开启，重点解决“想开始但不知道怎么做”的问题。{cta}。",
                f"【案例】很多用户不是缺兴趣，而是缺少第一步路径。本次活动会把路径拆清楚，适合 {op.audience} 先体验再决定。",
                f"【截止提醒】本轮活动还剩 24 小时。感兴趣的同学建议先完成报名，后续再决定是否深入参与。",
            ],
            "email": {
                "subject": f"{op.audience}专属：一次低门槛体验 {op.brand} 的机会",
                "body": textwrap.dedent(
                    f"""
                    你好：

                    我们正在开放一轮 {op.brand} 体验活动，主要面向 {op.audience}。

                    这次活动适合以下情况：
                    - 对主题感兴趣，但还没有明确行动路径；
                    - 希望先低成本体验，再决定是否深入投入；
                    - 希望在 {op.duration_days} 天内获得一个清晰起点。

                    活动目标：{op.goal}

                    参与方式：{cta}

                    如暂时不需要，可忽略本邮件。
                    """
                ).strip(),
            },
            "ad_copy_variants": [
                {
                    "angle": "痛点唤醒",
                    "copy": f"想开始却不知道第一步？{op.brand} 为 {op.audience} 准备了一次低门槛体验。",
                },
                {
                    "angle": "收益明确",
                    "copy": f"用 {op.duration_days} 天看清路径，再决定是否继续投入。",
                },
                {
                    "angle": "稀缺提醒",
                    "copy": f"本轮体验活动限时开放，适合正在观望的 {op.audience}。",
                },
            ],
        }

        return AgentResult(
            agent=self.name,
            success=True,
            summary="已生成落地页、公众号、社群、邮件和广告文案。",
            artifacts={"content_assets": content_assets},
            messages=[self.message("QAAgent", "内容资产已完成，请检查夸大承诺、敏感表达和行动路径。")],
        )


class DataAgent(BaseAgent):
    name = "DataAgent"
    role = "预算分配、漏斗估算与指标体系"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        ad_plan = self.tools.call("create_ad_plan", budget=op.budget, channels=op.channels, duration_days=op.duration_days)
        mock_metrics = self.tools.call("fetch_mock_metrics", channels=op.channels)

        funnel = []
        total_impressions = 0
        total_clicks = 0
        total_conversions = 0
        for ch, m in mock_metrics.output.get("metrics", {}).items():
            total_impressions += m["impressions"]
            total_clicks += m["clicks"]
            total_conversions += m["conversions"]
            funnel.append({"channel": ch, **m})

        cpa = round(op.budget / total_conversions, 2) if total_conversions and op.budget > 0 else None
        metrics_plan = {
            "north_star_metric": "有效报名数/有效线索数",
            "primary_metrics": ["曝光", "点击", "报名", "有效线索率", "单线索成本"],
            "secondary_metrics": ["内容阅读完成率", "社群互动数", "邮件打开率", "转介绍占比"],
            "funnel_estimate": funnel,
            "total_estimate": {
                "impressions": total_impressions,
                "clicks": total_clicks,
                "conversions": total_conversions,
                "estimated_cpa": cpa,
            },
            "ad_plan": ad_plan.output,
            "review_rules": [
                "每日记录各渠道曝光、点击、报名、有效线索。",
                "若某渠道点击率低于 2%，优先替换标题与首屏卖点。",
                "若点击率正常但转化率低，优先检查报名页表单和 CTA。",
                "若单线索成本高于可接受阈值，减少该渠道预算并转向高转化渠道。",
            ],
        }

        risks = []
        if total_conversions < 50:
            risks.append("模拟转化量偏低，目标可能需要增加预算、延长周期或强化私域触达。")
        if op.budget > 0 and cpa and cpa > 200:
            risks.append("模拟单线索成本偏高，需要重点测试文案和人群定向。")

        return AgentResult(
            agent=self.name,
            success=True,
            summary="已生成预算分配、漏斗估算和复盘指标。",
            artifacts={"metrics_plan": metrics_plan},
            risks=risks,
            messages=[self.message("ExecutionAgent", "指标和预算方案已完成，请按渠道执行模拟动作。")],
        )


class ExecutionAgent(BaseAgent):
    name = "ExecutionAgent"
    role = "工具调用、任务创建与发布执行"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        content = context.artifacts.get("content_assets", {})
        results: List[Dict[str, Any]] = []

        landing = content.get("landing_page", {})
        if landing:
            crm = self.tools.call(
                "create_crm_task",
                title="检查落地页与报名表单",
                owner="运营负责人",
                due_in_days=1,
                notes=f"落地页标题：{landing.get('title', '')}；CTA：{landing.get('cta', '')}",
            )
            results.append(asdict(crm))

        wechat = content.get("wechat_post", {})
        if wechat:
            publish = self.tools.call(
                "publish_post",
                channel="公众号",
                title=wechat.get("title", "运营活动"),
                body=wechat.get("body", ""),
                schedule_time="D1 10:00",
            )
            results.append(asdict(publish))

        for idx, msg in enumerate(content.get("community_messages", []), start=1):
            publish = self.tools.call(
                "publish_post",
                channel="社群",
                title=f"社群触达 #{idx}",
                body=msg,
                schedule_time=f"D{min(idx, op.duration_days)} 20:00",
            )
            results.append(asdict(publish))

        email = content.get("email", {})
        if email:
            mail = self.tools.call(
                "send_email",
                segment="高意向线索",
                subject=email.get("subject", "活动通知"),
                body=email.get("body", ""),
            )
            results.append(asdict(mail))

        for variant in content.get("ad_copy_variants", []):
            crm = self.tools.call(
                "create_crm_task",
                title=f"投放素材测试：{variant.get('angle', '未命名角度')}",
                owner="增长运营",
                due_in_days=2,
                notes=variant.get("copy", ""),
            )
            results.append(asdict(crm))

        return AgentResult(
            agent=self.name,
            success=True,
            summary=f"已完成 {len(results)} 个模拟执行动作。",
            artifacts={"execution_results": results},
            messages=[self.message("QAAgent", "执行动作已完成，请进行最终质检。")],
        )


class QAAgent(BaseAgent):
    name = "QAAgent"
    role = "内容、流程、指标和风险质检"

    FORBIDDEN_PATTERNS = [
        r"保证",
        r"100%",
        r"稳赚",
        r"包过",
        r"绝对",
        r"唯一",
        r"最强",
        r"国家级认证"  # 示例：若无资质证明，不建议使用
    ]

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        content = context.artifacts.get("content_assets", {})
        metrics_plan = context.artifacts.get("metrics_plan", {})
        execution_results = context.artifacts.get("execution_results", [])

        issues: List[str] = []
        suggestions: List[str] = []

        all_text = json.dumps(content, ensure_ascii=False)
        for pat in self.FORBIDDEN_PATTERNS:
            if re.search(pat, all_text):
                issues.append(f"内容中出现高风险或夸大表达：{pat}")

        landing = content.get("landing_page", {})
        if not landing.get("cta"):
            issues.append("落地页缺少明确 CTA。")
        if len(all_text) < 200:
            issues.append("内容资产过少，可能无法支撑多渠道触达。")

        total = metrics_plan.get("total_estimate", {})
        if total.get("conversions", 0) <= 0:
            issues.append("漏斗估算中转化数为 0，需要检查渠道假设。")
        if not execution_results:
            issues.append("没有执行记录，无法复盘。")

        if not issues:
            suggestions.append("当前方案未发现明显硬伤，可进入小流量测试。")
        suggestions.extend(
            [
                "先进行小样本 A/B 测试，再放大预算。",
                "每 24 小时复盘一次点击率、报名率和单线索成本。",
                "所有对外内容发布前，仍应由人工确认品牌口径、价格、权益和报名链接。",
            ]
        )

        qa_report = {
            "passed": len(issues) == 0,
            "issues": issues,
            "suggestions": suggestions,
            "manual_review_required": True,
        }

        risks = issues.copy()
        return AgentResult(
            agent=self.name,
            success=True,
            summary="已完成质量检查。" + ("未发现明显问题。" if not issues else f"发现 {len(issues)} 个问题。"),
            artifacts={"qa_report": qa_report},
            risks=risks,
            messages=[self.message("ReportAgent", "质检完成，请生成最终报告。")],
        )


class ReportAgent(BaseAgent):
    name = "ReportAgent"
    role = "生成运营报告与复盘文档"

    async def _run(self, context: OperationContext, task: Task) -> AgentResult:
        op = context.op_input
        plan = context.artifacts.get("plan", {})
        analysis = context.artifacts.get("market_analysis", {})
        content = context.artifacts.get("content_assets", {})
        metrics_plan = context.artifacts.get("metrics_plan", {})
        execution_results = context.artifacts.get("execution_results", [])
        qa_report = context.artifacts.get("qa_report", {})

        report = self._build_markdown_report(
            context=context,
            plan=plan,
            analysis=analysis,
            content=content,
            metrics_plan=metrics_plan,
            execution_results=execution_results,
            qa_report=qa_report,
        )
        report_path = context.run_dir / "report.md"
        report_path.write_text(report, encoding="utf-8")

        return AgentResult(
            agent=self.name,
            success=True,
            summary=f"已生成最终报告：{report_path}",
            artifacts={"report_path": str(report_path), "report_markdown": report},
        )

    def _build_markdown_report(
        self,
        context: OperationContext,
        plan: Dict[str, Any],
        analysis: Dict[str, Any],
        content: Dict[str, Any],
        metrics_plan: Dict[str, Any],
        execution_results: List[Dict[str, Any]],
        qa_report: Dict[str, Any],
    ) -> str:
        op = context.op_input
        total = metrics_plan.get("total_estimate", {})
        ad_plan = metrics_plan.get("ad_plan", {})

        def md_json_block(obj: Any) -> str:
            return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"

        lines = []
        lines.append(f"# 多 Agent 协同运营自动化报告\n")
        lines.append(f"- 运行 ID：`{context.run_id}`")
        lines.append(f"- 生成时间：{now_iso()}")
        lines.append(f"- 目标：{op.goal}")
        lines.append(f"- 品牌：{op.brand}")
        lines.append(f"- 目标人群：{op.audience}")
        lines.append(f"- 周期：{op.duration_days} 天")
        lines.append(f"- 预算：{op.budget}")
        lines.append(f"- Dry-run：{op.dry_run}\n")

        lines.append("## 1. 任务拆解")
        lines.append(f"- 场景判断：{plan.get('scenario', '未知')}")
        for stage in plan.get("stages", []):
            lines.append(f"- {stage.get('name')}：{stage.get('owner')}")
        lines.append("")

        lines.append("## 2. 用户与渠道分析")
        lines.append(f"定位语：{analysis.get('positioning_sentence', '')}\n")
        lines.append("### 用户分层")
        for seg in analysis.get("audience_segments", []):
            lines.append(f"- **{seg.get('segment')}**：{seg.get('profile')}；沟通角度：{seg.get('message_angle')}")
        lines.append("\n### 渠道策略")
        for ch in analysis.get("channel_strategy", []):
            lines.append(f"- **{ch.get('channel')}**：{ch.get('purpose')}")
        lines.append("")

        lines.append("## 3. 内容资产")
        landing = content.get("landing_page", {})
        if landing:
            lines.append(f"### 落地页\n- 标题：{landing.get('title')}\n- 主视觉文案：{landing.get('hero')}\n- CTA：{landing.get('cta')}\n")
        wechat = content.get("wechat_post", {})
        if wechat:
            lines.append(f"### 公众号文案\n**{wechat.get('title')}**\n\n{wechat.get('body')}\n")
        email = content.get("email", {})
        if email:
            lines.append(f"### 邮件文案\n主题：{email.get('subject')}\n\n{email.get('body')}\n")
        if content.get("community_messages"):
            lines.append("### 社群触达")
            for i, msg in enumerate(content.get("community_messages", []), start=1):
                lines.append(f"{i}. {msg}")
            lines.append("")
        if content.get("ad_copy_variants"):
            lines.append("### 广告文案测试")
            for item in content.get("ad_copy_variants", []):
                lines.append(f"- {item.get('angle')}：{item.get('copy')}")
            lines.append("")

        lines.append("## 4. 预算与指标")
        lines.append(f"- 北极星指标：{metrics_plan.get('north_star_metric')}")
        lines.append(f"- 预计曝光：{total.get('impressions')}")
        lines.append(f"- 预计点击：{total.get('clicks')}")
        lines.append(f"- 预计转化：{total.get('conversions')}")
        lines.append(f"- 预计 CPA：{total.get('estimated_cpa')}\n")
        lines.append("### 预算分配")
        lines.append(md_json_block(ad_plan.get("allocation", {})))
        lines.append("")

        lines.append("## 5. 执行动作记录")
        for item in execution_results:
            tool = item.get("tool")
            success = item.get("success")
            output = item.get("output", {})
            lines.append(f"- 工具：`{tool}`；成功：{success}；状态：{output.get('status', 'n/a')}；ID：{output.get('post_id') or output.get('mail_id') or output.get('task_id') or 'n/a'}")
        lines.append("")

        lines.append("## 6. 质检结果")
        lines.append(f"- 是否通过：{qa_report.get('passed')}")
        lines.append(f"- 需要人工复核：{qa_report.get('manual_review_required')}")
        issues = qa_report.get("issues", [])
        if issues:
            lines.append("\n### 问题")
            for issue in issues:
                lines.append(f"- {issue}")
        suggestions = qa_report.get("suggestions", [])
        if suggestions:
            lines.append("\n### 建议")
            for s in suggestions:
                lines.append(f"- {s}")
        lines.append("")

        lines.append("## 7. 下一步")
        lines.append("1. 人工确认对外文案、价格权益、报名链接和品牌口径。")
        lines.append("2. 先小流量测试 24—48 小时，根据点击率和转化率调整。")
        lines.append("3. 保留所有渠道 UTM 或来源标记，确保复盘可归因。")
        lines.append("4. 若目标未达成，优先判断是曝光不足、点击不足还是转化不足。")
        lines.append("")

        return "\n".join(lines)


# =========================
# 编排器：依赖图 + 重试 + 状态落盘
# =========================


class Orchestrator:
    def __init__(self, context: OperationContext, tools: ToolRegistry, logger: EventLogger, store: StateStore) -> None:
        self.context = context
        self.tools = tools
        self.logger = logger
        self.store = store
        self.agents: Dict[str, BaseAgent] = {
            "PlannerAgent": PlannerAgent(tools, logger),
            "MarketAnalystAgent": MarketAnalystAgent(tools, logger),
            "ContentAgent": ContentAgent(tools, logger),
            "DataAgent": DataAgent(tools, logger),
            "ExecutionAgent": ExecutionAgent(tools, logger),
            "QAAgent": QAAgent(tools, logger),
            "ReportAgent": ReportAgent(tools, logger),
        }

    def build_default_tasks(self) -> None:
        tasks = [
            Task(
                id="t_plan",
                title="拆解运营目标",
                description="识别运营场景，生成协作任务和阶段规划。",
                owner_agent="PlannerAgent",
                priority=Priority.CRITICAL,
                result_key="plan",
            ),
            Task(
                id="t_market",
                title="用户与渠道分析",
                description="输出用户分层、痛点、卖点和渠道策略。",
                owner_agent="MarketAnalystAgent",
                priority=Priority.HIGH,
                dependencies=["t_plan"],
                result_key="market_analysis",
            ),
            Task(
                id="t_content",
                title="生成内容资产",
                description="生成落地页、公众号、社群、邮件和广告文案。",
                owner_agent="ContentAgent",
                priority=Priority.HIGH,
                dependencies=["t_market"],
                result_key="content_assets",
            ),
            Task(
                id="t_data",
                title="预算与指标估算",
                description="生成预算分配、漏斗估算和复盘指标。",
                owner_agent="DataAgent",
                priority=Priority.HIGH,
                dependencies=["t_market"],
                result_key="metrics_plan",
            ),
            Task(
                id="t_execute",
                title="模拟执行运营动作",
                description="调用工具模拟发布、邮件发送和 CRM 任务创建。",
                owner_agent="ExecutionAgent",
                priority=Priority.HIGH,
                dependencies=["t_content", "t_data"],
                result_key="execution_results",
            ),
            Task(
                id="t_qa",
                title="质量检查",
                description="检查内容风险、指标风险和执行完整性。",
                owner_agent="QAAgent",
                priority=Priority.CRITICAL,
                dependencies=["t_execute"],
                result_key="qa_report",
            ),
            Task(
                id="t_report",
                title="生成最终报告",
                description="汇总运营方案、执行记录和复盘建议。",
                owner_agent="ReportAgent",
                priority=Priority.CRITICAL,
                dependencies=["t_qa"],
                result_key="report_path",
            ),
        ]
        self.context.tasks = {t.id: t for t in tasks}
        self.store.save(self.context)

    async def run(self) -> OperationContext:
        self.logger.log("run_started", {"run_id": self.context.run_id, "input": asdict(self.context.op_input)})
        if not self.context.tasks:
            self.build_default_tasks()

        while True:
            ready = self._ready_tasks()
            if not ready:
                break

            # 可并行任务并发执行，例如 t_content 与 t_data 的前置依赖都满足后可并发。
            await asyncio.gather(*(self._run_task(t) for t in ready))
            self.store.save(self.context)

        unfinished = [t for t in self.context.tasks.values() if t.status not in {TaskStatus.DONE, TaskStatus.SKIPPED}]
        if unfinished:
            self.logger.log("run_finished_with_unfinished", {"unfinished": [asdict(t) for t in unfinished]})
        else:
            self.logger.log("run_finished", {"run_id": self.context.run_id})
        self.store.save(self.context)
        return self.context

    def _ready_tasks(self) -> List[Task]:
        ready = []
        for task in self.context.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            deps_done = all(self.context.tasks[dep].status == TaskStatus.DONE for dep in task.dependencies)
            deps_failed = any(self.context.tasks[dep].status == TaskStatus.FAILED for dep in task.dependencies)
            if deps_failed:
                task.status = TaskStatus.SKIPPED
                task.updated_at = now_iso()
                task.error = "依赖任务失败，已跳过。"
                self.logger.log("task_skipped", {"task_id": task.id, "reason": task.error})
                continue
            if deps_done:
                ready.append(task)
        priority_order = {Priority.CRITICAL: 0, Priority.HIGH: 1, Priority.MEDIUM: 2, Priority.LOW: 3}
        ready.sort(key=lambda t: priority_order[t.priority])
        return ready

    async def _run_task(self, task: Task) -> None:
        agent = self.agents.get(task.owner_agent)
        if not agent:
            task.status = TaskStatus.FAILED
            task.error = f"找不到 Agent：{task.owner_agent}"
            task.updated_at = now_iso()
            self.logger.log("task_failed", {"task_id": task.id, "error": task.error})
            return

        task.status = TaskStatus.RUNNING
        task.attempts += 1
        task.updated_at = now_iso()
        self.logger.log("task_started", {"task_id": task.id, "owner_agent": task.owner_agent, "attempts": task.attempts})
        self.store.save(self.context)

        result = await agent.run(self.context, task)
        self._merge_result(result)

        if result.success:
            task.status = TaskStatus.DONE
            task.error = None
            self.logger.log("task_done", {"task_id": task.id, "summary": result.summary})
        else:
            task.error = result.error or result.summary
            if task.attempts < task.max_attempts:
                task.status = TaskStatus.PENDING
                self.logger.log("task_retry_scheduled", {"task_id": task.id, "error": task.error})
                await asyncio.sleep(0.1)
            else:
                task.status = TaskStatus.FAILED
                self.logger.log("task_failed", {"task_id": task.id, "error": task.error})
        task.updated_at = now_iso()
        self.store.save(self.context)

    def _merge_result(self, result: AgentResult) -> None:
        for k, v in result.artifacts.items():
            self.context.artifacts[k] = v
        for m in result.messages:
            self.context.messages.append(m)
        for r in result.risks:
            if r not in self.context.risks:
                self.context.risks.append(r)
        self.context.metrics[f"{result.agent}_last_success"] = result.success
        self.context.metrics[f"{result.agent}_last_summary"] = result.summary
        self.context.updated_at = now_iso()


# =========================
# 可选：简单规则调度器
# =========================


class SimpleScheduler:
    """
    简单调度器：用于本地定时跑运营任务。

    说明：
    - 这不是生产级调度器。
    - 生产环境建议替换为 Airflow、Prefect、Celery Beat、APScheduler 或云厂商定时任务。
    """

    def __init__(self) -> None:
        self.jobs: List[Tuple[int, Callable[[], Any]]] = []

    def every_seconds(self, seconds: int, func: Callable[[], Any]) -> None:
        self.jobs.append((seconds, func))

    async def start(self, max_rounds: int = 1) -> None:
        counters = [0 for _ in self.jobs]
        for _ in range(max_rounds):
            for idx, (seconds, func) in enumerate(self.jobs):
                await asyncio.sleep(seconds)
                result = func()
                if asyncio.iscoroutine(result):
                    await result
                counters[idx] += 1


# =========================
# CLI
# =========================


def parse_channels(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"[,，/、;；]", text) if p.strip()]
    return parts or ["公众号", "社群", "邮件"]


def create_context(args: argparse.Namespace) -> OperationContext:
    run_id = args.run_id or short_id("ops")
    run_dir = Path(args.output_dir).expanduser().resolve() / run_id
    ensure_dir(run_dir)
    op_input = OperationInput(
        goal=args.goal,
        brand=args.brand,
        audience=args.audience,
        budget=float(args.budget),
        channels=parse_channels(args.channels),
        duration_days=int(args.duration_days),
        dry_run=not args.live,
    )
    return OperationContext(run_id=run_id, op_input=op_input, run_dir=run_dir)


async def run_once(args: argparse.Namespace) -> OperationContext:
    context = create_context(args)
    logger = EventLogger(context.run_dir)
    store = StateStore(context.run_dir)
    tools = ToolRegistry(dry_run=context.op_input.dry_run, seed=args.seed)
    orchestrator = Orchestrator(context=context, tools=tools, logger=logger, store=store)
    await orchestrator.run()
    return context


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="多 Agent 协同运营自动化系统")
    parser.add_argument("--goal", required=True, help="运营目标，例如：7 天内获取 200 个试听报名")
    parser.add_argument("--brand", default="默认品牌", help="品牌/产品名称")
    parser.add_argument("--audience", default="泛用户", help="目标人群")
    parser.add_argument("--budget", type=float, default=0.0, help="预算，单位自定，例如 RMB")
    parser.add_argument("--channels", default="公众号,社群,邮件", help="渠道列表，用逗号分隔")
    parser.add_argument("--duration-days", type=int, default=7, help="活动周期")
    parser.add_argument("--output-dir", default="runs", help="输出目录")
    parser.add_argument("--run-id", default=None, help="自定义运行 ID")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，便于复现实验")
    parser.add_argument("--live", action="store_true", help="真实执行开关。当前内置工具仍为模拟；接入真实 API 后再启用。")
    return parser


def print_summary(context: OperationContext) -> None:
    report_path = context.artifacts.get("report_path")
    print("\n=== 多 Agent 协同运营自动化系统执行完成 ===")
    print(f"Run ID: {context.run_id}")
    print(f"输出目录: {context.run_dir}")
    if report_path:
        print(f"报告文件: {report_path}")
    print("\n任务状态:")
    for task in context.tasks.values():
        print(f"- {task.id} | {task.title} | {task.owner_agent} | {task.status.value}")
    if context.risks:
        print("\n风险提示:")
        for r in context.risks:
            print(f"- {r}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    context = asyncio.run(run_once(args))
    print_summary(context)


if __name__ == "__main__":
    main()
