"""교차로 교통안전 진단 리포트 생성기.

CCTV 가 자동으로 판정한 위반 이벤트를 접근로(구역)별로 누적해서
"어느 구역에서 어떤 위반이 반복되는지"와 검토해 볼 만한 대책을 한 화면에 정리한다.
대책을 결정하지는 않는다. 판단 근거(건수·비중·검출 신뢰도)만 제공한다.

데이터는 build_dashboard.py 와 같다.
  --source observed (기본): outputs/eval/**/score.json 의 rule_based 판정
  --source gt            : outputs/ 아래 live_*.json 의 시뮬레이터 정답
outputs/eval 이 없는 PC 에서는 outputs/dashboard/index.html 에 들어 있는 데이터를 대신 쓴다.

사용: python evaluation/build_report.py [--outputs outputs] [--source observed|gt] [--open]
결과: outputs/report/index.html
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dashboard import CAM_ARM, ROOT, build_recording, collect, collect_observed, find_recording  # noqa: E402

TEMPLATE = os.path.join(ROOT, "evaluation", "report_template.html")


def _dashboard_data(outputs: str):
    path = os.path.join(outputs, "dashboard", "index.html")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        html = f.read()
    i = html.find('{"generated_at"')
    if i < 0:
        return None
    d, _ = json.JSONDecoder().raw_decode(html[i:])
    return d


def from_dashboard_html(outputs: str):
    """outputs/dashboard/index.html 에 박혀 있는 집계 데이터를 꺼낸다 (outputs/eval 이 없을 때)."""
    d = _dashboard_data(outputs)
    if not d:
        return None
    return d.get("episodes") or [], d.get("events") or [], d.get("source", "observed"), d.get("generated_at")


def recording_for_report(outputs: str):
    """CCTV 타일에 재생할 녹화. 대시보드가 묶어 둔 media/ 를 우선 쓰고, 없으면 outputs/eval 원본을 참조한다.

    리포트(outputs/report/)에서 본 상대 경로로 바꾸고, 크기를 줄이려고 정답 박스(boxes)는 뺀다.
    """
    d = _dashboard_data(outputs) or {}
    rec = d.get("recording")
    if rec and os.path.isdir(os.path.join(outputs, "dashboard", rec.get("dir", ""))):
        rec = dict(rec, dir="../dashboard/" + rec["dir"])
    else:
        rec = find_recording(outputs)
        if rec:
            rec["dir"] = os.path.relpath(os.path.join(outputs, rec["source"]),
                                         os.path.join(outputs, "report")).replace(os.sep, "/")
    if rec:
        rec.pop("boxes", None)
    return rec


MEDIA_LQ = ((320, 240), 45)      # 보통 영상: 용량을 줄인 크기·JPEG 품질
MEDIA_HQ = ((640, 480), 60)      # 위반 장면이 많은 상위 영상: 원본 크기


def _shrink(job):
    from PIL import Image
    src, dst, (size, quality) = job
    if os.path.isfile(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        with Image.open(dst) as im:                      # 이미 같은 크기로 만든 이미지는 다시 만들지 않는다
            if im.size == size:
                return 0
    im = Image.open(src).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    im.save(dst, quality=quality, optimize=True)
    return 1


def video_rank(episodes, events):
    """영상 목록 순서: 위반 유형 수 → 위반 건수가 많은 순 (report_template 의 VIDS 정렬과 같다)."""
    by_ep = {}
    for e in events:
        by_ep.setdefault(e.get("ep"), []).append(e.get("type"))
    def key(i):
        t = by_ep.get(i, [])
        return (-len(set(t)), -len(t), episodes[i].get("seed") or 0)
    return sorted(range(len(episodes)), key=key)


def bundle_report_media(rec: dict, outputs: str, sub: str, spec=MEDIA_LQ) -> list:
    """녹화 프레임을 report/media/<sub>/cam<k>/ 로 줄여 복사할 작업 목록을 만들고 rec["dir"] 를 거기로 바꾼다.

    outputs/eval 은 .gitignore 라서 원본을 참조하면 pull 받은 다른 PC 에서 CCTV 화면이 비어 보인다.
    박스 좌표는 640x480 기준 viewBox 로 그리므로 같은 4:3 비율로 줄이면 그대로 맞는다.
    """
    src = os.path.join(outputs, rec["source"])
    dst = os.path.join(outputs, "report", "media", sub)
    jobs = []
    for c in rec["cams"]:
        os.makedirs(os.path.join(dst, f"cam{c}"), exist_ok=True)
        for k in range(rec["n_frames"]):
            f = os.path.join(src, f"cam{c}", f"{k:06d}.jpg")
            if os.path.isfile(f):
                jobs.append((f, os.path.join(dst, f"cam{c}", f"{k:06d}.jpg"), spec))
    rec["dir"] = f"media/{sub}"
    return jobs


def write_report_recordings(episodes, events, outputs: str, bundle: bool = True, hq_top: int = 15):
    """영상 선택용: 녹화가 있는 회차마다 재생 데이터를 report/rec/ep<번호>.js 로 쓰고 rec_id 를 붙인다.

    한 영상에 그 회차에서 판정된 모든 위반(여러 유형)이 박스로 보인다.
    bundle: 프레임 이미지를 report/media 로 줄여 복사한다 (다른 PC 에서도 보임). 끄면 outputs/eval 원본을 참조한다.
    hq_top: 목록 상위(위반 장면이 많은) 영상 몇 개를 원본 크기(640x480)로 넣을지. 나머지는 320x240.
    정답 박스(boxes)는 리포트에서 쓰지 않으므로 뺀다.
    """
    rec_out = os.path.join(outputs, "report", "rec")
    if os.path.isdir(rec_out):
        shutil.rmtree(rec_out)
    os.makedirs(rec_out)
    media = os.path.join(outputs, "report", "media")
    if bundle and os.path.isdir(media):                  # 목록에서 빠진 회차의 이미지는 지운다
        keep = {f"ep{i}" for i in range(len(episodes))}
        for d in os.listdir(media):
            if d not in keep:
                shutil.rmtree(os.path.join(media, d))
    has_rec = [i for i in video_rank(episodes, events)
               if os.path.isfile(os.path.join(outputs, episodes[i].get("file") or "", "rec", "meta.json"))]
    hq = set(has_rec[:max(0, hq_top)])
    jobs, n = [], 0
    for i, ep in enumerate(episodes):
        ep["hq"] = bundle and i in hq
        ep["rec_id"] = None
        ep_dir = os.path.join(outputs, ep.get("file") or "")
        if not os.path.isfile(os.path.join(ep_dir, "rec", "meta.json")):
            continue
        r = build_recording(ep_dir, outputs)
        if not r:
            continue
        r.pop("boxes", None)
        if bundle:
            jobs += bundle_report_media(r, outputs, f"ep{i}", MEDIA_HQ if ep["hq"] else MEDIA_LQ)
        else:                                            # build_recording 은 dashboard/ 기준 경로 → report/ 기준으로
            r["dir"] = os.path.relpath(os.path.join(outputs, r["source"]), os.path.join(outputs, "report")).replace(os.sep, "/")
        with open(os.path.join(rec_out, f"ep{i}.js"), "w", encoding="utf-8") as f:
            f.write(f"REC_LOADED({i},{json.dumps(r, ensure_ascii=False, separators=(',', ':'))});\n")
        ep["rec_id"] = i
        n += 1
    print(f"recordings: {n}/{len(episodes)} -> {rec_out}")
    if jobs:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
            made = sum(ex.map(_shrink, jobs, chunksize=64))
        print(f"media: {len(jobs)} frames ({made} new, 원본 크기 영상 {len(hq)}개) -> {media}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--source", choices=("observed", "gt"), default="observed")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--start", default="2026-12-01", help="데이터 통계용 가상 날짜의 시작일 (YYYY-MM-DD)")
    ap.add_argument("--days", type=int, default=7, help="분석 회차를 며칠에 나눠 배정할지")
    ap.add_argument("--no-media", action="store_true",
                    help="CCTV 프레임을 report/media 로 복사하지 않고 outputs/eval 원본을 참조 (이 PC 에서만 보임)")
    ap.add_argument("--hq-top", type=int, default=15, help="위반 장면이 많은 상위 몇 개 영상을 원본 크기(640x480)로 넣을지")
    a = ap.parse_args()

    origin = "outputs/eval (rule_based 판정)" if a.source == "observed" else "live_*.json (시뮬레이터 정답)"
    episodes, events = (collect_observed if a.source == "observed" else collect)(a.outputs)
    source, data_time = a.source, None
    if not episodes and a.source == "observed":
        fb = from_dashboard_html(a.outputs)
        if fb:
            episodes, events, source, data_time = fb
            origin = "outputs/dashboard/index.html 에 저장된 집계"
            print("[info] outputs/eval 이 없어 대시보드에 저장된 데이터를 사용합니다.")

    # 시뮬레이션 회차에는 실제 날짜·시각이 없으므로, 기록 순서대로 --days 일에 고르게 나눠 가상 날짜를 붙인다.
    order = sorted(range(len(episodes)), key=lambda i: episodes[i].get("ts", 0))
    start = dt.date.fromisoformat(a.start)
    days = max(1, a.days)
    for rank, i in enumerate(order):
        episodes[i]["date"] = (start + dt.timedelta(days=rank * days // max(1, len(order)))).isoformat()
    # 같은 날짜 안에서는 회차 순서대로 06시~23시에 고르게 나눠 가상 시작 시각을 붙인다.
    by_date = {}
    for i in order:
        by_date.setdefault(episodes[i]["date"], []).append(i)
    for idxs in by_date.values():
        n = len(idxs)
        for k, i in enumerate(idxs):
            hour = 6 + (round(k * 17 / (n - 1)) if n > 1 else 12)
            minute = int(episodes[i].get("ts", 0) // 60) % 60
            episodes[i]["start_s"] = hour * 3600 + minute * 60
    for e in events:
        if 0 <= e.get("ep", -1) < len(episodes):
            ep = episodes[e["ep"]]
            e["date"] = ep["date"]
            sec = int(ep["start_s"] + float(e.get("t_s") or 0)) % 86400
            e["hour"] = sec // 3600
            e["time"] = f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"

    write_report_recordings(episodes, events, a.outputs, bundle=not a.no_media, hq_top=a.hq_top)

    data = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_time": data_time,
        "source": source,
        "origin": origin,
        "episodes": episodes,
        "events": events,
        "cam_arm": {str(k): v for k, v in CAM_ARM.items()},
        "recording": recording_for_report(a.outputs),
        "dates": {"start": a.start, "days": days},
    }
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    out_dir = os.path.join(a.outputs, "report")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"episodes={len(episodes)} events={len(events)} -> {out}")
    if a.open:
        webbrowser.open("file:///" + os.path.abspath(out).replace(os.sep, "/"))


if __name__ == "__main__":
    main()
