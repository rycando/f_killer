import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from jinja2 import Environment, select_autoescape


def load_jsonl(path: Path) -> List[Dict]:
    entries: List[Dict] = []
    if not path.exists():
        return entries
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def render_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    results = load_jsonl(run_dir / "results.jsonl")
    errors = load_jsonl(run_dir / "errors.jsonl")

    env = Environment(autoescape=select_autoescape())
    template = env.from_string(
        """
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <title>얼굴 스캔 결과</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 2rem; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 2rem; }
    th, td { border: 1px solid #ccc; padding: 8px; text-align: left; }
    th { background: #f0f0f0; }
    details { margin-bottom: 1rem; }
    .high { color: #1b5e20; font-weight: bold; }
    .medium { color: #ef6c00; font-weight: bold; }
    .low { color: #b71c1c; font-weight: bold; }
  </style>
</head>
<body>
  <h1>얼굴 스캔 리포트</h1>
  <p>생성 시간: {{ created_at }}</p>
  <table>
    <thead>
      <tr><th>입력</th><th>상태</th><th>최고 점수</th><th>결정</th><th>트랙 수</th></tr>
    </thead>
    <tbody>
      {% for item in results %}
      <tr>
        <td>{{ item.input }}</td>
        <td>{{ item.status }}</td>
        <td>{{ item.best_score | default('N/A') }}</td>
        <td class="{{ item.best_decision | lower }}">{{ item.best_decision }}</td>
        <td>{{ item.num_tracks }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  {% for item in results %}
  <details>
    <summary>{{ item.input }} - 세부 정보</summary>
    <ul>
      <li>프레임 처리: {{ item.num_frames_processed }}</li>
      <li>예상 길이(초): {{ item.duration_estimate | default('') }}</li>
      <li>트랙 수: {{ item.num_tracks }}</li>
    </ul>
    <ul>
    {% for track in item.matches %}
      <li>
        트랙 {{ track.track_id }} - 점수 {{ track.score }} ({{ track.decision }}) 샘플 {{ track.num_samples }}
        {% if track.timestamps %}
          <br>타임스탬프: {{ track.timestamps }}
        {% endif %}
        {% if track.crops %}
          <div>
            {% for crop in track.crops %}
              <img src="{{ crop }}" alt="crop" style="max-width:160px; margin-right:8px;" />
            {% endfor %}
          </div>
        {% endif %}
      </li>
    {% endfor %}
    </ul>
  </details>
  {% endfor %}

  {% if errors %}
  <h2>에러</h2>
  <ul>
  {% for err in errors %}
    <li>{{ err.input }} - {{ err.error }}</li>
  {% endfor %}
  </ul>
  {% endif %}
</body>
</html>
        """
    )

    rendered = template.render(
        created_at=datetime.utcnow().isoformat() + "Z",
        results=results,
        errors=errors,
    )
    out_path = run_dir / "report.html"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(rendered)
    return out_path
