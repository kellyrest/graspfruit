from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass

import cv2
import numpy as np
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from .config import VLMConfig
from .models import BinName, GroundingDecision, PipelineError, PipelineState
from .relations import nearest_relation, resolve_nearest, resolve_task_on_scene_graph
from .scene_graph import SceneGraph, SceneNode
from .task import TaskSpec

SYSTEM_PROMPT = """你是机器人抓取系统的视觉定位模块。根据单张图像和中文指令，选择唯一的水果和目标果篮。
图像坐标原点在左上角。只输出一个 JSON 对象，不要使用 Markdown：
{
  "target_name": "apple|banana|pear",
  "attributes": ["small", "rightmost"],
  "relation": "用于消歧的空间关系",
  "reasoning": "简短且可审计的选择依据",
  "bbox_norm": [x1, y1, x2, y2],
  "destination": "blue_bin|green_bin",
  "confidence": 0.0
}
bbox_norm 必须是 0 到 1 的归一化 xyxy。场景中只有红苹果、黄香蕉和青绿色鸭梨。
固定分类规则是苹果进入蓝框、香蕉和鸭梨进入绿框，不得改变映射。
只选择桌面待分拣区域内的水果，不要选择已经放在任一框内的水果。
先逐一比较同类实例的大小和空间关系，再给出紧贴目标且不包含相邻水果的框。
如果指令无法唯一消歧，将 confidence 设为 0 并解释歧义；不得猜测不存在的物体或果篮。"""

NEAREST_PROMPT = """
本次指令包含“离某类水果最近的另一类水果”。必须在同一个 JSON 对象中额外输出 instances 数组：
"instances": [{"target_name": "apple|banana|pear", "bbox_norm": [x1,y1,x2,y2], "confidence": 0.0}]
本项目场景总共只有3个苹果、3根香蕉和3只青绿色鸭梨；每类桌面待分拣实例不能超过3个。
仔细区分黄香蕉与青绿色鸭梨，不要把鸭梨额外算成香蕉。
逐个列出桌面待分拣区中所有目标类别与参照类别的可见实例，不得只列你选中的水果，
不要遗漏较小的水果，不要重复列同一水果，不包含已入篮的实例。每个框要紧贴对应实例。
有多个参照实例时，对每个目标计算它到任意参照实例的最小中心距离，再选最小者；
不要自行挑一根香蕉作唯一参照。程序会依据实际图像宽高重新计算像素距离并决定目标。
当最近距离相近、遮挡或实例清单不确定时，说明歧义并降低 confidence。"""

SOM_SYSTEM_PROMPT = """你是机器人抓取系统的多模态视觉语义分类与选择模块（Set-of-Mark 模式）。
图像中每个桌面候选物体都已通过 RGB-D 3D 点云聚类和分割标上了唯一的数字编号（1, 2, ...），文本中同时提供了各编号的 3D 质心与 3D 体积信息。
请只输出一个 JSON 对象，不要使用 Markdown：
{
  "node_classes": {"1": "apple", "2": "banana", "3": "pear"},
  "selected_id": 1,
  "destination": "blue_bin|green_bin",
  "reasoning": "简短且可审计的识别与选择依据",
  "confidence": 0.9
}
要求：
1. node_classes 必须为图中出现的每一个编号标注类别，仅允许 "apple"（红苹果）、"banana"（黄香蕉）、"pear"（青绿色鸭梨）或 "other"（非水果噪声/机械臂/背景）。
2. 仔细区分黄香蕉与青绿色鸭梨，不得把鸭梨标成香蕉或把香蕉标成鸭梨。
3. 固定分类规则是苹果进入 blue_bin、香蕉和鸭梨进入 green_bin，不得改变映射。
4. selected_id 必须是一个整数编号，指向满足用户指令的唯一桌面水果；后续程序会结合你的类别标注与 3D 场景图严格核验左右、大小和最近距离关系。
5. 如果图像模糊或无法确定类别，请降低 confidence 并说明原因。"""


class SoMGroundingResponse(BaseModel):
    node_classes: dict[str, str] = Field(min_length=1)
    selected_id: int = Field(ge=1)
    destination: BinName
    reasoning: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


def _encode_jpeg(rgb: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("failed to encode RGB image")
    return base64.b64encode(data).decode("ascii")


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(text[start : end + 1])


@dataclass
class OpenAICompatibleVLM:
    config: VLMConfig
    minimum_confidence: float = 0.35
    expected_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if not self.config.api_key:
            raise RuntimeError("GRASPFRUIT_VLM_API_KEY is not configured")
        kwargs = {"api_key": self.config.api_key, "timeout": self.config.timeout_seconds}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        self.client = OpenAI(**kwargs)
        self.last_raw_response = ""
        self.last_relation_evidence = None

    def _request(self, command: str, rgb: np.ndarray, repair: str | None = None) -> str:
        prompt = f"用户指令：{command}"
        system_prompt = SYSTEM_PROMPT + (NEAREST_PROMPT if nearest_relation(command) else "")
        if repair:
            prompt += f"\n上一次输出未通过校验：{repair}\n请重新查看原图并只输出合法 JSON。"
        completion = self.client.chat.completions.create(
            model=self.config.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg(rgb)}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        )
        return completion.choices[0].message.content or ""

    def ground(self, command: str, rgb: np.ndarray) -> GroundingDecision:
        self.last_relation_evidence = None
        try:
            relation = nearest_relation(command)
        except ValueError as exc:
            raise PipelineError(PipelineState.GROUND, str(exc), retryable=False) from exc
        error = None
        for attempt in range(self.config.repair_attempts + 1):
            try:
                raw = self._request(command, rgb, repair=error if attempt else None)
                self.last_raw_response = raw
                payload = extract_json(raw)
                decision = GroundingDecision.model_validate(payload)
                if decision.confidence < self.minimum_confidence:
                    raise ValueError(f"ambiguous target: {decision.reasoning}")
                if relation is not None:
                    decision, self.last_relation_evidence = resolve_nearest(
                        relation, decision, payload.get("instances"),
                        rgb.shape[1], rgb.shape[0], self.minimum_confidence, self.expected_counts,
                    )
                return decision
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                error = str(exc)
            except Exception as exc:
                raise PipelineError(PipelineState.GROUND, f"VLM request failed: {exc}") from exc
        raise PipelineError(PipelineState.GROUND, f"VLM output invalid after repair: {error}")

    def _request_som(
        self,
        command: str,
        som_rgb: np.ndarray,
        scene_graph: SceneGraph,
        repair: str | None = None,
        raw_rgb: np.ndarray | None = None,
    ) -> str:
        prompt = f"用户指令：{command}\n\n{scene_graph.prompt_summary()}"
        if raw_rgb is not None:
            prompt = (
                "图1为无标注原图（用于看清每个水果的真实颜色和形状），图2为带外置引线数字编号的 SoM 标注图。\n"
                + prompt
            )
        if repair:
            prompt += f"\n\n上一次输出未通过校验：{repair}\n请重新核对原图与编号图并只输出合法 JSON。"
        content: list[dict] = []
        if raw_rgb is not None:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg(raw_rgb)}"},
                }
            )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg(som_rgb)}"},
            }
        )
        content.append({"type": "text", "text": prompt})
        completion = self.client.chat.completions.create(
            model=self.config.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SOM_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        )
        return completion.choices[0].message.content or ""

    def ground_with_scene_graph(
        self,
        command: str,
        som_rgb: np.ndarray,
        scene_graph: SceneGraph,
        task: TaskSpec,
        raw_rgb: np.ndarray | None = None,
    ) -> tuple[GroundingDecision, SceneNode]:
        self.last_relation_evidence = None
        if not scene_graph.nodes:
            raise PipelineError(PipelineState.GROUND, "3D scene graph found no tabletop instances")
        error = None
        for attempt in range(self.config.repair_attempts + 1):
            try:
                raw = self._request_som(
                    command, som_rgb, scene_graph, repair=error if attempt else None, raw_rgb=raw_rgb
                )
                self.last_raw_response = raw
                payload = extract_json(raw)
                parsed = SoMGroundingResponse.model_validate(payload)
                if parsed.confidence < self.minimum_confidence:
                    raise ValueError(f"ambiguous target: {parsed.reasoning}")
                if parsed.destination != task.destination:
                    raise ValueError(
                        f"destination {parsed.destination.value} conflicts with task {task.destination.value}"
                    )
                node_classes = {int(k): v for k, v in parsed.node_classes.items()}
                decision, selected_node, evidence = resolve_task_on_scene_graph(
                    task=task,
                    scene_graph=scene_graph,
                    node_classes=node_classes,
                    vlm_selected_id=parsed.selected_id,
                    vlm_confidence=parsed.confidence,
                    reasoning=parsed.reasoning,
                    expected_counts=self.expected_counts,
                )
                self.last_relation_evidence = evidence
                return decision, selected_node
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                error = str(exc)
            except Exception as exc:
                raise PipelineError(PipelineState.GROUND, f"VLM SoM request failed: {exc}") from exc
        raise PipelineError(PipelineState.GROUND, f"VLM SoM output invalid after repair: {error}")


class HeuristicVLM:
    """Development-only color/shape grounder; enabled only by --mock-perception."""

    def ground(self, command: str, rgb: np.ndarray) -> GroundingDecision:
        destination = BinName.GREEN if "绿" in command else BinName.BLUE
        if "香蕉" in command:
            name, color = "banana", (200, 170, 20)
        elif "梨" in command:
            name, color = "pear", (145, 170, 25)
        else:
            name, color = "apple", (190, 25, 25)
        delta = np.linalg.norm(rgb.astype(float) - np.asarray(color), axis=2)
        mask = (delta < 125).astype(np.uint8)
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        parts = [tuple(stats[i]) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 50]
        if not parts:
            raise PipelineError(PipelineState.GROUND, f"mock grounder found no {name}")
        if "最右" in command or "右边" in command:
            chosen = max(parts, key=lambda item: item[0] + item[2] / 2)
        elif "最左" in command or "左边" in command:
            chosen = min(parts, key=lambda item: item[0] + item[2] / 2)
        elif "较小" in command or "最小" in command:
            chosen = min(parts, key=lambda item: item[4])
        else:
            chosen = max(parts, key=lambda item: item[4])
        x, y, width_px, height_px, _ = chosen
        image_height, image_width = rgb.shape[:2]
        return GroundingDecision(
            target_name=name,
            attributes=["development_heuristic"],
            relation="color connected component",
            reasoning="explicit --mock-perception development mode",
            bbox_norm=(
                x / image_width,
                y / image_height,
                (x + width_px) / image_width,
                (y + height_px) / image_height,
            ),
            destination=destination,
            confidence=0.5,
        )

    def ground_with_scene_graph(
        self,
        command: str,
        som_rgb: np.ndarray,
        scene_graph: SceneGraph,
        task: TaskSpec,
        raw_rgb: np.ndarray | None = None,
    ) -> tuple[GroundingDecision, SceneNode]:
        """Development-only SoM classifier over 3D scene graph nodes."""
        if not scene_graph.nodes:
            raise PipelineError(PipelineState.GROUND, "mock SoM grounder found no scene nodes")
        # Classify each node by median HSV hue inside its mask (development fallback only).
        source_rgb = raw_rgb if raw_rgb is not None else som_rgb
        hsv = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2HSV)
        node_classes: dict[int, str] = {}
        for node in scene_graph.nodes:
            mask = node.segmentation.mask
            sat = hsv[..., 1][mask]
            val = hsv[..., 2][mask]
            hue = hsv[..., 0][mask]
            chromatic = (sat >= 50) & (val >= 40)
            if int(np.count_nonzero(chromatic)) < 20:
                node_classes[node.node_id] = "other"
                continue
            ch = hue[chromatic]
            red_ratio = float(np.mean((ch <= 12) | (ch >= 168)))
            yellow_ratio = float(np.mean((ch >= 16) & (ch <= 31)))
            green_ratio = float(np.mean((ch >= 32) & (ch <= 60)))
            scores = {"apple": red_ratio, "banana": yellow_ratio, "pear": green_ratio}
            best_cls, best_score = max(scores.items(), key=lambda kv: kv[1])
            node_classes[node.node_id] = best_cls if best_score >= 0.35 else "other"
        decision, node, evidence = resolve_task_on_scene_graph(
            task=task,
            scene_graph=scene_graph,
            node_classes=node_classes,
            vlm_selected_id=None,
            vlm_confidence=0.6,
            reasoning="explicit --mock-perception SoM 3D scene graph mode",
            expected_counts=None,
        )
        self.last_relation_evidence = evidence
        self.last_raw_response = json.dumps(evidence, ensure_ascii=False)
        return decision, node
