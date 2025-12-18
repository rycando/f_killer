# Face Scan Bot

사용자 제공 이미지와 비디오(로컬 파일, HTTP(S) mp4, m3u8)를 이용해 얼굴을 추적·매칭하는 로컬 Python CLI입니다. ffmpeg 스트리밍으로 프레임을 디코딩하며, 개인 정보 보호를 위해 기본적으로 영상/프레임을 저장하지 않습니다.

## 설치
1. Python 3.11+ 가상환경 생성 후 활성화
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. 필수 라이브러리 설치
   ```bash
   pip install -r requirements.txt
   ```
3. ffmpeg/ffprobe가 PATH에 있어야 합니다. (macOS `brew install ffmpeg`, Ubuntu `sudo apt-get install ffmpeg` 등)

## 폴더 구조
```
face_scan_bot/
  bot.py
  modules/
  data/
    users/
    runs/
  tests/
```

## 워크플로우
1. **등록(Enroll)**: 사용자 얼굴 템플릿 생성
   ```bash
   python bot.py enroll --user alice --images /path/to/images --out data/users
   ```
2. **스캔(Scan)**: 비디오/URL 목록 처리 (urls.txt 한 줄에 하나)
   ```bash
   python bot.py scan --user alice --url-file urls.txt --out data/runs/alice_run \
     --fps 2 --topk 10 --min-track-frames 5 --save-crops false --crop-max 3
   ```
   - 지원 입력: 로컬 경로, `file:///...`, `https://...mp4`, `https://...m3u8`
   - DRM/보호 콘텐츠 등 ffmpeg가 디코딩하지 못하는 경우 오류를 보고합니다.
   - `--save-crops true` 설정 시 HIGH/MEDIUM 트랙에 대해 일부 얼굴 크롭을 `evidence/`에 저장합니다(트랙별 최대 `--crop-max`).
3. **리포트(Report)**: 결과 HTML 생성
   ```bash
   python bot.py report --run data/runs/alice_run
   ```

## 출력
- `results.jsonl`: 입력별 처리 결과 및 트랙 매칭 정보
- `errors.jsonl`: 디코딩/프로브 실패 등 오류 목록
- `report.html`: 결과 요약 테이블과 트랙별 상세(증거 크롭 링크 포함)

## 매칭/프라이버시 정책
- InsightFace 기반 얼굴 임베딩 사용(가능 시), 기본 임계값 `low=0.35`, `high=0.45`.
- ffmpeg 파이프를 통해 프레임을 직접 처리하며, 기본 설정에서 영상이나 전체 프레임을 저장하지 않습니다.
- 저장 옵션을 켜도 필요한 최소 얼굴 크롭만 남기며, 트랙별 최대 개수를 제한합니다.

## 테스트
```
pytest
```

## 예시 urls.txt 생성
```
/Users/me/video1.mp4
file:///Users/me/video2.mp4
https://example.com/video.mp4
https://example.com/playlist.m3u8
```

## 제한 사항
- 웹 크롤링/탐색 기능은 없습니다. 사용자가 제공한 경로와 URL만 처리합니다.
- DRM 또는 로그인/암호화로 보호된 스트림은 지원하지 않습니다(ffmpeg 디코딩 실패 시 오류로 기록).
