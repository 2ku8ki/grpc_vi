"""K-City 교차로 랜덤 시나리오 생성기 (AIMDrive 코드 재사용, 원본 비수정).

단계 1~5(교차로 식별, Link 추출, 시각화, Spawn 검증)까지 구현되어 있다.
MORAI gRPC 실행(6단계)은 `IntersectionScenario.run_live` / `morai_runner.LiveRunner` 가 담당한다.
7단계(batch): 반복 실행·초기화 자동화.
"""

__version__ = "0.1.0"
