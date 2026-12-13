"""CCTV 영상 기반 Rule-Based 교통위반 탐지.

YOLO(검출) → ByteTrack(추적) → Homography(영상→MGeo ENU) → Rule Engine(위반 판단) → JSON + 주석 영상.

원칙: 위반 판단 입력은 *영상에서 관측한 것*(검출·추적·좌표 변환)과 *실제로 읽은 신호 상태*뿐이다.
시나리오 계획(위반 유형/계획 신호)이나 MORAI NPC 의 실제 위치·속도(scenario_generation.violation_labels 의 입력)는
쓰지 않는다 — 그것은 별도 Ground Truth 평가용이다.
"""

__version__ = "0.1.0"
